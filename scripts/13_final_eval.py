"""Étape 13 : expérience décisive, ouverture unique du test scellé. Exige --final et le verrou, ou --dry-run synthétique."""
import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy.sparse import load_npz, save_npz  # noqa: E402
from scipy.stats import beta, binom  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hids import seal  # noqa: E402
from hids.baselines import stide_score  # noqa: E402
from hids.counts_tests import holm  # noqa: E402
from hids.evaluate import clopper_pearson, cluster_bootstrap_rate, hoeffding_eps, rademacher_gap  # noqa: E402
from hids.montecarlo import key_rng  # noqa: E402
from hids.ngrams import read_tokens  # noqa: E402
from hids.report import markdown_table, write_run_info  # noqa: E402
from hids.training import load_frozen  # noqa: E402

CACHE_DIR = "final_cache"
CACHE_FILES = ("X.npz", "meta.csv", "tokens.json")
DELTA = 0.03
MARGIN = 0.05
RARE_FREQUENCY = 200
N_BOOT = 2000
P = 0.9
INK = "#333333"


def one_sided_lower(k, n, alpha=0.05):
    return float(beta.ppf(alpha, k, n - k + 1)) if k > 0 else 0.0


def s_test(k, n, level):
    """H0 : S < level. Rejet si la borne de Clopper-Pearson unilatérale dépasse level. Renvoie la p-valeur exacte."""
    return float(binom.sf(k - 1, n, level))


def model_outputs(frozen, X, meta, tokens, row):
    """Scores et satisfaction d'un modèle gelé. Renvoie None si le modèle s'abstient."""
    if row["statut"] == "ABSTENTION":
        return None
    if "database" in frozen:
        return np.array([stide_score(trace, frozen["database"]) for trace in tokens]), None, None
    Z = frozen["preprocessor"].transform(X, meta["longueur"].to_numpy())
    model = frozen["model"]
    if isinstance(model, RandomForestClassifier):
        return model.predict_proba(Z)[:, list(model.classes_).index(1)], None, Z
    slack = model.xi_ if model.mode in ("class", "hybrid") else {1: 0.0, -1: 0.0}
    values = model.decision_function(Z)
    y = np.where(meta["classe"] == "Normal", -1, 1)
    return values, np.array([label * value >= 1 - slack[int(label)] for label, value in zip(y, values)]), Z


def cache_hash(cache):
    """SHA-256 du cache : hachage des hash de ses fichiers, triés par nom."""
    digest = hashlib.sha256()
    for name in CACHE_FILES:
        digest.update(f"{name}:{seal.sha256_file(cache / name)}\n".encode("utf-8"))
    return digest.hexdigest()


def write_cache(outputs, X, meta, data_root):
    """Sauvegarde avant tout calcul. Groupes de bootstrap : aucun fichier de groupes ne couvre le test (groups.csv est
    limité au train), on reprend donc les unités de prereg.md, dossier d'attaque et trace normale, sans rien recalculer.
    """
    cache = outputs / CACHE_DIR
    cache.mkdir(parents=True, exist_ok=True)
    tokens = [read_tokens(Path(data_root) / path) for path in meta["path"]]
    table = meta.assign(y=np.where(meta["classe"] == "Normal", -1, 1), famille=meta["classe"],
                        groupe=np.where(meta["classe"] == "Normal", meta["trace_id"], meta["dossier"]))
    save_npz(cache / "X.npz", X)
    table.to_csv(cache / "meta.csv", index=False, lineterminator="\n")
    (cache / "tokens.json").write_text(json.dumps(tokens), encoding="utf-8")
    seal.log_cache(outputs, 1, cache_hash(cache))


def read_cache(outputs):
    """Relit le cache, après contrôle de son SHA-256 contre le journal. N'appelle jamais load_test."""
    cache = outputs / CACHE_DIR
    if not all((cache / name).is_file() for name in CACHE_FILES):
        raise SystemExit("--from-cache refusé : cache absent ou incomplet.")
    expected = seal.logged_cache_hash(outputs)
    if expected is None or cache_hash(cache) != expected:
        raise SystemExit("--from-cache refusé : le SHA-256 du cache diffère du journal.")
    return load_npz(cache / "X.npz").tocsr(), pd.read_csv(cache / "meta.csv"), json.loads((cache / "tokens.json").read_text(encoding="utf-8"))


def evaluate(outputs, data_root, report_path, seed, train_counts, oof_summary, from_cache=False):
    """Ouvre le test une seule fois et sauvegarde tout avant calcul. Le calcul lit toujours le cache, en reprise ou non."""
    models_dir = outputs / "models"
    manifest = json.loads((models_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    alphabet = json.loads((outputs / "representation_cv" / "alphabet.json").read_text(encoding="utf-8"))
    frozen = {row["modele"]: load_frozen(models_dir, row) for row in manifest}
    if not from_cache:
        if seal.previous_accesses(1, "final", outputs=outputs):
            raise SystemExit("Le test scellé a déjà été ouvert : pas de seconde ouverture. Après un plantage, utiliser --from-cache.")
        X, meta = seal.load_test(1, "final", outputs=outputs, data_root=data_root, columns=alphabet)
        write_cache(outputs, X, meta, data_root)
    X, meta, tokens = read_cache(outputs)
    return compute_results(outputs, manifest, frozen, alphabet, X, meta, tokens, report_path, seed, train_counts, oof_summary)


def compute_results(outputs, manifest, frozen, alphabet, X, meta, tokens, report_path, seed, train_counts, oof_summary):
    y = np.where(meta["classe"] == "Normal", -1, 1)
    is_normal, is_attack = y == -1, y == 1
    folders = meta["groupe"].to_numpy()
    rare_calls = np.array(alphabet)[train_counts < RARE_FREQUENCY]
    rare_index = np.isin(alphabet, rare_calls)
    has_rare = np.asarray((X[:, rare_index] != 0).sum(axis=1)).ravel() > 0 if rare_index.any() else np.zeros(len(meta), dtype=bool)

    rows, family_rows, stratum_rows, outputs_by_model = [], [], [], {}
    for entry in manifest:
        name = entry["modele"]
        result = model_outputs(frozen[name], X, meta, tokens, entry)
        row = {"modele": name, "statut": entry["statut"], "etiquette": entry.get("etiquette", "")}
        if result is None:
            rows.append(row)
            continue
        scores, satisfied, Z = result
        outputs_by_model[name] = (scores, satisfied, Z)
        # Descriptif seulement, aucune hypothèse ne l'utilise. Échelle propre à chaque modèle : RF et STIDE ne sont pas comparables.
        margins = y * scores
        row.update(S_xi0_normal=float(np.mean(margins[is_normal] >= 1)), S_xi0_attack=float(np.mean(margins[is_attack] >= 1)))
        threshold = frozen[name].get("threshold")
        if satisfied is not None:
            k_n, n_n = int(satisfied[is_normal].sum()), int(is_normal.sum())
            k_a, n_a = int(satisfied[is_attack].sum()), int(is_attack.sum())
            row.update(S_normal=k_n / n_n, S_normal_ic_trace=clopper_pearson(k_n, n_n), S_attack=k_a / n_a,
                       S_attack_ic_trace_optimiste=clopper_pearson(k_a, n_a),
                       S_attack_ic_grappes_approx=cluster_bootstrap_rate(satisfied[is_attack], folders[is_attack], np.zeros(n_a), N_BOOT, seed))
            for strate, mask in (("avec_rares", has_rare & is_normal), ("sans_rares", ~has_rare & is_normal)):
                if mask.any():
                    stratum_rows.append({"modele": name, "strate": strate, "traces_normales": int(mask.sum()), "S_normal": float(satisfied[mask].mean())})
        if threshold is not None:
            detected = scores > threshold
            k_r, k_f = int(detected[is_attack].sum()), int(detected[is_normal].sum())
            row.update(rappel_fpr1=k_r / int(is_attack.sum()), rappel_ic=clopper_pearson(k_r, int(is_attack.sum())),
                       fpr_seuil=k_f / int(is_normal.sum()), fpr_ic=clopper_pearson(k_f, int(is_normal.sum())))
            for family in sorted(set(meta.loc[is_attack, "classe"])):
                mask = (meta["classe"] == family).to_numpy()
                count = int(detected[mask].sum())
                entry_family = {"modele": name, "famille": family, "traces": int(mask.sum()), "rappel_fpr1": count / int(mask.sum()),
                                "ic_trace_optimiste": clopper_pearson(count, int(mask.sum()))}
                if satisfied is not None:
                    entry_family["S"] = float(satisfied[mask].mean())
                family_rows.append(entry_family)
        if Z is not None and hasattr(frozen[name]["model"], "w_"):
            n_total = len(meta)
            row.update(hoeffding_eps=hoeffding_eps(n_total, 0.05),
                       borne_rademacher=rademacher_gap(float(np.linalg.norm(frozen[name]["model"].w_)), float(np.linalg.norm(Z, axis=1).max()), n_total, 0.05))
        rows.append(row)
    table = pd.DataFrame(rows)

    def s_hypothesis(label, model_name, description):
        if model_name not in outputs_by_model or outputs_by_model[model_name][1] is None:
            return {"H": label, "description": description, "statut": "non évaluable (abstention)", "p": float("nan")}
        satisfied = outputs_by_model[model_name][1][is_normal]
        k, n = int(satisfied.sum()), len(satisfied)
        return {"H": label, "description": description, "S": k / n, "borne_inf_unilaterale": one_sided_lower(k, n), "p": s_test(k, n, P - DELTA)}

    h1 = s_hypothesis("H1", "class_cal|p=0.9|gaussian", "S_Normal >= p - delta, gaussian")
    h2 = s_hypothesis("H2", "class_cal|p=0.9|cantelli", "S_Normal >= p - delta, Cantelli")
    h5 = s_hypothesis("H5", "class_cal_tampon|p=0.9|gaussian", "S_Normal >= p - delta, tampon")
    h3 = {"H": "H3", "description": "S_Normal scellé < S_Normal hors échantillon - delta", "statut": "non évaluable (abstention)", "p": float("nan")}
    name = "class_cal|p=0.9|gaussian"
    if name in outputs_by_model and name in set(oof_summary["modele"]):
        reference = float(oof_summary.set_index("modele").loc[name, "S_normal"])
        satisfied = outputs_by_model[name][1][is_normal]
        k, n = int(satisfied.sum()), len(satisfied)
        h3 = {"H": "H3", "description": h3["description"], "S": k / n, "reference_train": reference, "p": float(binom.cdf(k, n, reference - DELTA))}
    h4 = {"H": "H4", "description": "non-infériorité du rappel à FPR 1 %, class_cal contre svc", "statut": "non évaluable (abstention)", "p": float("nan")}
    if name in outputs_by_model and "svc" in outputs_by_model and frozen[name].get("threshold") is not None and frozen["svc"].get("threshold") is not None:
        cal = outputs_by_model[name][0][is_attack] > frozen[name]["threshold"]
        svc = outputs_by_model["svc"][0][is_attack] > frozen["svc"]["threshold"]
        grouped = pd.DataFrame({"f": folders[is_attack], "cal": cal, "svc": svc}).groupby("f", sort=True).agg(n=("cal", "size"), cal=("cal", "sum"), svc=("svc", "sum"))
        families = np.array([f.rsplit("_", 1)[0] for f in grouped.index])
        rng = key_rng(seed, "H4")
        differences = []
        for _ in range(N_BOOT):
            chosen = np.concatenate([rng.choice(np.flatnonzero(families == family), size=int((families == family).sum())) for family in np.unique(families)])
            part = grouped.iloc[chosen]
            differences.append((part["cal"].sum() - part["svc"].sum()) / part["n"].sum())
        differences = np.array(differences)
        low, high = np.percentile(differences, [2.5, 97.5])
        h4 = {"H": "H4", "description": h4["description"], "difference": float(cal.mean() - svc.mean()), "ic_grappes": (float(low), float(high)),
              "p": float(np.mean(differences <= -MARGIN)), "lecture": "non-inférieur" if low > -MARGIN else "non concluant"}
    hypotheses = pd.DataFrame([h1, h2, h3, h4, h5])
    hypotheses["p_holm"] = holm(hypotheses["p"].to_numpy(dtype=float))
    hypotheses["decision"] = np.where(hypotheses["p"].isna(), "critère d'abandon", np.where(hypotheses["p_holm"] < 0.05, "H0 rejetée", "H0 non rejetée"))

    final_dir = outputs / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(final_dir / "par_modele.csv", index=False, lineterminator="\n")
    pd.DataFrame(family_rows).to_csv(final_dir / "par_famille.csv", index=False, lineterminator="\n")
    pd.DataFrame(stratum_rows).to_csv(final_dir / "strates_rares.csv", index=False, lineterminator="\n")
    hypotheses.to_csv(final_dir / "hypotheses.csv", index=False, lineterminator="\n")
    _figures(table, outputs_by_model, is_normal, is_attack, final_dir)

    lines = ["# Résultats de l'expérience décisive", "", "Toutes les lignes, favorables ou non. Les IC exacts par trace pour Attack sont optimistes.", "",
             "## Hypothèses (Holm)", "", markdown_table(hypotheses), "",
             "## Par modèle", "", markdown_table(table), "",
             "## Par famille (descriptif)", "", markdown_table(pd.DataFrame(family_rows)) if family_rows else "Aucune ligne.", "",
             "## Strates d'appels rares", "", markdown_table(pd.DataFrame(stratum_rows)) if stratum_rows else "Aucune ligne.", ""]
    Path(report_path).write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return hypotheses, table


def _figures(table, outputs_by_model, is_normal, is_attack, folder):
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    part = table.dropna(subset=["S_normal"]) if "S_normal" in table else table.iloc[0:0]
    axes[0].barh(part["modele"], part["S_normal"], color="#2a78d6", height=0.6)
    axes[0].axvline(P, color="#aaaaaa", linewidth=1)
    axes[0].set_xlabel("S Normal (repère : p = 0,90)", fontsize=9, color=INK)
    recall = table.dropna(subset=["rappel_fpr1"]) if "rappel_fpr1" in table else table.iloc[0:0]
    axes[1].barh(recall["modele"], recall["rappel_fpr1"], color="#eb6834", height=0.6)
    axes[1].set_xlabel("Rappel à FPR 1 %", fontsize=9, color=INK)
    for axis in axes:
        axis.tick_params(labelsize=7, colors=INK)
        axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(folder / "resultats.png", dpi=160)
    plt.close(figure)


def build_dry_run(root):
    """Mini jeu synthétique complet et faux modèles gelés, dans un dossier temporaire. Rien de réel n'est touché."""
    import pickle

    from hids.data import ATTACK_CLASSES
    from hids.models import ChanceConstrainedClassifier as Model
    from hids.pipeline import fit_preprocessor
    from hids.training import sha256_file

    rng = np.random.default_rng(0)
    data = root / "data"

    def write(folder, name, low, high):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(" ".join(map(str, rng.integers(low, high, size=80))))

    for i in range(60):
        write(data / "Training_Data_Master", f"t{i}.txt", 1, 6)
    ids = []
    for i in range(30):
        write(data / "Validation_Data_Master", f"v{i}.txt", 1, 6)
        ids.append(f"Validation_Data_Master/v{i}")
    for attack in ATTACK_CLASSES:
        for number in (1, 8, 9, 10):
            for trace in range(3):
                write(data / "Attack_Data_Master" / f"{attack}_{number}", f"a{trace}.txt", 5, 10)
    outputs = root / "outputs"
    (outputs / "splits").mkdir(parents=True)
    (outputs / seal.SPLIT_FILE).write_text(json.dumps(seal.split_validation_normals(ids, 1, 10, 20)))
    alphabet = list(range(1, 10))
    (outputs / "representation_cv").mkdir()
    (outputs / "representation_cv" / "alphabet.json").write_text(json.dumps(alphabet))
    models = outputs / "models"
    models.mkdir()
    X = np.vstack([rng.poisson([8, 8, 8, 8, 8, 0.2, 0.2, 0.2, 0.2], size=(60, 9)), rng.poisson([0.2, 0.2, 0.2, 0.2, 8, 8, 8, 8, 8], size=(60, 9))]).astype(float)
    y = np.array([-1] * 60 + [1] * 60)
    from scipy.sparse import csr_matrix

    totals = np.full(120, 80)
    pre = fit_preprocessor(csr_matrix(X), (y == 1).astype(int), totals, None, "log1p", False, 1, 0)
    Z = pre.transform(csr_matrix(X), totals)
    manifest = []
    specs = [("class_cal|p=0.9|gaussian", Model("class_cal", C=100.0, p=0.9, seed=1), 0.0), ("class_cal|p=0.9|cantelli", Model("class_cal", C=100.0, p=0.9, kappa_rule="cantelli", seed=1), 0.0),
             ("class_cal_tampon|p=0.9|gaussian", Model("class_cal", C=100.0, kappa=1.5, seed=1), 0.0), ("svc", Model("svc", C=1.0), 0.0)]
    for name, model, threshold in specs:
        model.fit(Z, y)
        path = models / (name.replace("|", "_").replace("=", "") + ".pkl")
        path.write_bytes(pickle.dumps({"key": name, "preprocessor": pre, "model": model, "threshold": threshold, "config": {}}))
        manifest.append({"modele": name, "fichier": path.name, "sha256": sha256_file(path), "statut": "ABSTENTION" if getattr(model, "degenere_", False) else "OK"})
    (models / "MANIFEST.json").write_text(json.dumps(manifest))
    (root / "config.yaml").write_text("seed: 0\n")
    lock = root / "prereg.lock.json"
    lock.write_text(json.dumps({"fichiers": {"config.yaml": seal.sha256_file(root / "config.yaml")}}))
    seal.PREREG_LOCK = lock
    seal.PREREG_ROOT = root
    oof = pd.DataFrame({"modele": ["class_cal|p=0.9|gaussian"], "S_normal": [0.9]})
    return outputs, data, oof, np.full(9, 1000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--final", action="store_true", help="ouvre le vrai test scellé, une seule fois")
    parser.add_argument("--dry-run", action="store_true", help="mini jeu synthétique, sans toucher aux vraies données")
    parser.add_argument("--from-cache", action="store_true", help="reprise après plantage : relit outputs/final_cache, sans rouvrir le test")
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--dry-run-dir", type=Path, default=None, help="garde les sorties du dry-run dans ce dossier neuf")
    args = parser.parse_args()
    if args.final and args.dry_run_dir is not None:
        raise SystemExit("--final et --dry-run-dir sont incompatibles : le mode réel n'écrit jamais dans un dossier de dry-run.")
    if args.dry_run and args.from_cache:
        raise SystemExit("--dry-run et --from-cache sont incompatibles.")
    if args.dry_run_dir is not None and not args.dry_run:
        raise SystemExit("--dry-run-dir demande --dry-run.")
    if args.dry_run == (args.final or args.from_cache):
        raise SystemExit("Choisir exactement un mode : --final, --from-cache ou --dry-run.")
    if args.dry_run:
        with tempfile.TemporaryDirectory() as folder:
            root = args.dry_run_dir or Path(folder)
            root.mkdir(parents=True, exist_ok=True)
            outputs, data, oof, counts = build_dry_run(root)
            report = args.report or root / "results_final.md"
            hypotheses, table = evaluate(outputs, data, report, 0, counts, oof)
            print(hypotheses[["H", "decision"]].to_string(index=False))
            print(f"dry-run terminé, {len(table)} modèles")
        return
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    counts = np.asarray(load_npz(args.outputs / "representation_cv" / "unigram.npz").sum(axis=0)).ravel()
    oof = pd.read_csv(args.outputs / "results" / "oof_summary.csv")
    start = time.perf_counter()
    hypotheses, _ = evaluate(args.outputs, config_path.parent / config["data_root"], args.report or ROOT / "docs" / "results_final.md", config["seed"], counts, oof, from_cache=args.from_cache)
    write_run_info(args.outputs / "final" / "run_info.json", config["seed"], time.perf_counter() - start,
                   ("clarabel", "cvxpy", "numpy", "pandas", "pyyaml", "scikit-learn", "scipy"))
    print(hypotheses[["H", "decision"]].to_string(index=False))


if __name__ == "__main__":
    main()
