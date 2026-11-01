"""Étape 3c : diagnostic des traces Normal sur le train seulement. Le test n'est jamais ouvert."""
import argparse
import hashlib
import os
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

# Voir 03_assignment_classifiers.py : BLAS multithread ralentit fortement ces modèles.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy.sparse import load_npz  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, roc_auc_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hids.baselines import attack_score, cv_groups, cv_splits, group_splits, make_models  # noqa: E402
from hids.data import NORMAL_CLASS, list_traces  # noqa: E402
from hids.diagnostics import (  # noqa: E402
    jaccard_matrix,
    nearest_neighbour_similarity,
    similarity_components,
    subsample_normals,
)
from hids.evaluate import binary_rates  # noqa: E402
from hids.report import upsert_section, write_run_info  # noqa: E402

MODELS = ("LogisticRegression", "RandomForest")
TAUS = (0.9, 0.7)
MAX_COMPONENT_SHARE = 0.30
FRACTIONS = (0.25, 0.5, 0.75, 1.0)
QUANTILES = (50, 90, 99)


def duplicate_summary(data_root, train):
    normal_paths = train.loc[train["class"] == NORMAL_CLASS, "path"]
    hashes = Counter(hashlib.sha256((data_root / p).read_bytes()).hexdigest() for p in normal_paths)
    repeated = [count for count in hashes.values() if count > 1]
    return {
        "traces_normal": len(normal_paths),
        "contenus_distincts": len(hashes),
        "groupes_de_doublons": len(repeated),
        "traces_dans_un_doublon": sum(repeated),
        "plus_grand_groupe": max(hashes.values()),
    }


def neighbour_rows(n, similarity, meta):
    is_normal = (meta["classe"] == NORMAL_CLASS).to_numpy()
    classes = meta["classe"].to_numpy()
    folders = meta["dossier"].to_numpy()
    size = len(meta)
    others = ~np.eye(size, dtype=bool)
    same_family_other_folder = (classes[:, None] == classes[None, :]) & (folders[:, None] != folders[None, :])
    comparisons = (
        ("normal_vs_normal", is_normal, others & is_normal[None, :]),
        ("attaque_vs_autre_dossier_famille", ~is_normal, same_family_other_folder),
        ("attaque_vs_normal", ~is_normal, np.broadcast_to(is_normal[None, :], (size, size))),
    )
    rows = []
    for name, sources, mask in comparisons:
        nearest = nearest_neighbour_similarity(similarity[sources], mask[sources])
        values = np.percentile(nearest, QUANTILES)
        rows.append({"n": n, "comparaison": name, "traces": int(sources.sum()),
                     **{f"q{q}": float(v) for q, v in zip(QUANTILES, values)}})
    return rows


def fold_metrics(model, X, y, val_index):
    pred = model.predict(X[val_index])
    rates = binary_rates(y[val_index], pred)
    return {
        "fpr": rates["fpr"],
        "auc": roc_auc_score(y[val_index] != NORMAL_CLASS, attack_score(model, X[val_index])),
        "balanced_accuracy": balanced_accuracy_score(y[val_index], pred),
    }


def fit_and_score(name, seed, X, y, train_index, val_index):
    model = make_models(seed)[name]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X[train_index], y[train_index])
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return {**fold_metrics(model, X, y, val_index), "convergence_warning": not converged}


def similarity_cv(n, X, meta, similarity, seed):
    is_normal = (meta["classe"] == NORMAL_CLASS).to_numpy()
    y = meta["classe"].to_numpy()
    normal_similarity = similarity[np.ix_(is_normal, is_normal)]
    group_rows, fold_rows = [], []
    groupings = [("trace", cv_groups(meta))]
    group_rows.append({"n": n, "groupes": "trace", "groupes_normal": int(is_normal.sum()),
                       "plus_grande_composante": 1, "part_normal": 1 / is_normal.sum(), "cv_faite": True})
    for tau in TAUS:
        labels = similarity_components(normal_similarity, tau)
        sizes = np.bincount(labels)
        share = sizes.max() / is_normal.sum()
        done = bool(share <= MAX_COMPONENT_SHARE)
        group_rows.append({"n": n, "groupes": f"tau={tau}", "groupes_normal": len(sizes),
                           "plus_grande_composante": int(sizes.max()), "part_normal": float(share), "cv_faite": done})
        if done:
            groups = meta["dossier"].to_numpy(dtype=object).copy()
            groups[is_normal] = [f"composante_{label}" for label in labels]
            groupings.append((f"tau={tau}", groups))
    for grouping, groups in groupings:
        for name in MODELS:
            for fold, (train_index, val_index) in enumerate(group_splits(meta, groups, seed)):
                metrics = fit_and_score(name, seed, X, y, train_index, val_index)
                fold_rows.append({"n": n, "groupes": grouping, "model": name, "fold": fold, **metrics})
            print(f"B n={n} {grouping} {name}", flush=True)
    return group_rows, fold_rows


def learning_curve(n, X, meta, seed):
    is_normal = (meta["classe"] == NORMAL_CLASS).to_numpy()
    y = meta["classe"].to_numpy()
    rows = []
    for fold, (train_index, val_index) in enumerate(cv_splits(meta, seed)):
        for frac in FRACTIONS:
            # Même graine pour chaque fraction : les sous-échantillons sont emboîtés.
            rng = np.random.default_rng([seed, n, fold])
            subset = subsample_normals(train_index, is_normal, frac, rng)
            for name in MODELS:
                metrics = fit_and_score(name, seed, X, y, subset, val_index)
                rows.append({"n": n, "fraction": frac, "model": name, "fold": fold,
                             "normales_entrainement": int(is_normal[subset].sum()), **metrics})
        print(f"C n={n} pli {fold}", flush=True)
    return rows


def summarise(folds, keys):
    grouped = folds.groupby(keys, sort=False)
    summary = grouped[["fpr", "auc", "balanced_accuracy"]].agg(["mean", lambda s: s.std(ddof=0)])
    summary.columns = [f"{metric}_{'std' if stat != 'mean' else 'mean'}" for metric, stat in summary.columns]
    summary["plis_non_convergents"] = grouped["convergence_warning"].sum().astype(int)
    return summary.reset_index()


def pm(row, metric):
    return f"{row[metric + '_mean']:.3f} ± {row[metric + '_std']:.3f}"


def write_report(path, duplicates, neighbours, groups, similarity, curve, known_test):
    d = duplicates
    body = [
        "Train seulement : `seal.load_test` n'est pas appelé. Les FPR de test ci-dessous sont recopiés de `outputs/baselines/results_test.csv`, pour référence seulement. Aucun choix n'en découle.",
        "",
        "Biais connu : les features ont été sélectionnées sur tout le train avant le découpage, ce qui rend ces scores optimistes (corrigé à l'étape 7).",
        "",
        "La similarité porte sur la présence ou l'absence des features retenues, pas sur la trace complète.",
        "",
        "### A. Doublons et plus proches voisins",
        "",
        f"{d['traces_normal']} traces Normal, {d['contenus_distincts']} contenus distincts, "
        f"{d['groupes_de_doublons']} groupe(s) de doublons exacts, {d['traces_dans_un_doublon']} trace(s) concernée(s).",
        "",
        "| n | Comparaison | Traces | q50 | q90 | q99 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for _, r in neighbours.iterrows():
        body.append(f"| {r['n']} | {r['comparaison']} | {r['traces']} | {r['q50']:.3f} | {r['q90']:.3f} | {r['q99']:.3f} |")
    body += [
        "",
        "### B. CV groupée par similarité",
        "",
        "| n | Groupes | Groupes Normal | Plus grande composante | CV faite | Modèle | FPR | AUC | Bal-acc |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for _, g in groups.iterrows():
        prefix = f"| {g['n']} | {g['groupes']} | {g['groupes_normal']} | {g['plus_grande_composante']} ({g['part_normal']:.1%}) "
        if not g["cv_faite"]:
            body.append(prefix + "| non (composante > 30 %) | | | | |")
            continue
        matching = similarity[(similarity["n"] == g["n"]) & (similarity["groupes"] == g["groupes"])]
        for _, r in matching.iterrows():
            body.append(prefix + f"| oui | {r['model']} | {pm(r, 'fpr')} | {pm(r, 'auc')} | {pm(r, 'balanced_accuracy')} |")
    if known_test is not None:
        for _, r in known_test.iterrows():
            body.append(f"| {r['n']} | test connu (référence) | | | | {r['model']} | {r['fpr']:.3f} | non disponible | {r['balanced_accuracy']:.3f} |")
    body += [
        "",
        "### C. Courbe d'apprentissage des Normal (groupes = trace)",
        "",
        "| n | Modèle | Fraction | Normales d'entraînement (moy.) | FPR | AUC |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for _, r in curve.iterrows():
        body.append(f"| {r['n']} | {r['model']} | {r['fraction']} | {r['normales_entrainement']:.0f} | {pm(r, 'fpr')} | {pm(r, 'auc')} |")
    body += [
        "",
        "Ces tables décrivent ce qui est observé. Elles ne testent aucune cause de l'écart entre le FPR de CV et le FPR de test.",
    ]
    upsert_section(path, "Diagnostic des normales (train seulement)", "\n".join(body))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--report", type=Path, default=ROOT / "docs" / "assignment_report.md")
    args = parser.parse_args()

    start = time.perf_counter()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed = config["seed"]
    n_values = sorted(config["n_values"])
    data_root = config_path.parent / config["data_root"]
    df = list_traces(data_root, split=config["split"])
    train = df[df["split"] == "train"]
    meta = pd.read_csv(args.outputs / "datasets" / "train_meta.csv")
    if meta["trace_id"].tolist() != train["trace_id"].tolist():
        raise AssertionError("train_meta.csv n'est pas aligné avec l'inventaire des traces")

    out = args.outputs / "normal_diag"
    out.mkdir(parents=True, exist_ok=True)
    duplicates = duplicate_summary(data_root, train)
    pd.DataFrame([duplicates]).to_csv(out / "duplicates.csv", index=False, lineterminator="\n")

    neighbour, group_rows, fold_rows, curve_rows = [], [], [], []
    for n in n_values:
        X = load_npz(args.outputs / "datasets" / f"train_n{n}.npz")
        similarity = jaccard_matrix(X)
        neighbour += neighbour_rows(n, similarity, meta)
        new_groups, new_folds = similarity_cv(n, X, meta, similarity, seed)
        group_rows += new_groups
        fold_rows += new_folds
        curve_rows += learning_curve(n, X, meta, seed)

    neighbours = pd.DataFrame(neighbour)
    groups = pd.DataFrame(group_rows)
    folds = pd.DataFrame(fold_rows)
    curve_folds = pd.DataFrame(curve_rows)
    neighbours.to_csv(out / "nearest_neighbours.csv", index=False, lineterminator="\n")
    groups.to_csv(out / "similarity_groups.csv", index=False, lineterminator="\n")
    folds.to_csv(out / "cv_similarity_folds.csv", index=False, lineterminator="\n")
    curve_folds.to_csv(out / "learning_curve_folds.csv", index=False, lineterminator="\n")
    similarity_summary = summarise(folds, ["n", "groupes", "model"])
    similarity_summary.to_csv(out / "cv_similarity.csv", index=False, lineterminator="\n")
    curve = summarise(curve_folds, ["n", "model", "fraction"])
    curve["normales_entrainement"] = curve_folds.groupby(["n", "model", "fraction"], sort=False)["normales_entrainement"].mean().to_numpy()
    curve = curve.sort_values(["n", "model", "fraction"]).reset_index(drop=True)
    curve.to_csv(out / "learning_curve.csv", index=False, lineterminator="\n")

    # Contrôles : la référence et f = 1 doivent reproduire la CV de l'étape 3.
    reference_path = args.outputs / "baselines" / "results_cv.csv"
    if reference_path.is_file():
        reference = pd.read_csv(reference_path)
        reference = reference[reference["tie_break"] == "lex"].set_index(["n", "model"])["cv_balanced_accuracy"]
        trace = similarity_summary[similarity_summary["groupes"] == "trace"].set_index(["n", "model"])["balanced_accuracy_mean"]
        full = curve[curve["fraction"] == 1.0].set_index(["n", "model"])["balanced_accuracy_mean"]
        for name, values in (("groupes=trace", trace), ("fraction=1", full)):
            gap = float((values - reference.loc[values.index]).abs().max())
            if gap > 1e-9:
                raise AssertionError(f"{name} ne reproduit pas l'étape 3 : écart {gap}")

    # Lecture d'un résultat déjà publié, pas du test.
    known_path = args.outputs / "baselines" / "results_test.csv"
    known_test = None
    if known_path.is_file():
        known_test = pd.read_csv(known_path)
        known_test = known_test[known_test["model"].isin(MODELS)][["n", "model", "fpr", "balanced_accuracy"]]

    write_report(args.report, duplicates, neighbours, groups, similarity_summary, curve, known_test)
    write_run_info(
        out / "run_info.json", seed, time.perf_counter() - start, ("numpy", "pandas", "pyyaml", "scikit-learn", "scipy")
    )
    print(f"Doublons exacts : {duplicates['traces_dans_un_doublon']} trace(s) -> {out}")


if __name__ == "__main__":
    main()
