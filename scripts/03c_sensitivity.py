"""Étape 3b : sensibilité en CV, sur le train uniquement. Ce script n'ouvre jamais le test."""
import argparse
import os
import sys
import time
import warnings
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
from sklearn.preprocessing import normalize  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hids.baselines import attack_score, cv_splits, make_diag_model  # noqa: E402
from hids.data import NORMAL_CLASS  # noqa: E402
from hids.evaluate import binary_rates, dr_at_fpr  # noqa: E402
from hids.report import upsert_section, write_run_info  # noqa: E402

MODELS = ("LinearSVC", "LogisticRegression", "RandomForest")
HIGH_ITER = {"LinearSVC": 100000, "LogisticRegression": 20000}
METRICS = ("balanced_accuracy", "dr", "fpr", "auc", "dr_at_fpr5", "dr_at_fpr1")


def variants():
    """Plan 2×2 (class_weight, normalisation), puis max_iter élevé sur la configuration de l'étape 3."""
    for model in MODELS:
        for class_weight in ("balanced", None):
            for scaling in ("raw", "l1"):
                yield model, class_weight, scaling, None
        if model in HIGH_ITER:
            yield model, "balanced", "raw", HIGH_ITER[model]


def run_variant(X, meta, seed, model_name, class_weight, max_iter):
    y = meta["classe"].to_numpy()
    rows = []
    for fold, (train_index, val_index) in enumerate(cv_splits(meta, seed)):
        model = make_diag_model(model_name, seed, class_weight, max_iter)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(X[train_index], y[train_index])
        pred = model.predict(X[val_index])
        rates = binary_rates(y[val_index], pred)
        is_attack = y[val_index] != NORMAL_CLASS
        score = attack_score(model, X[val_index])
        rows.append(
            {
                "fold": fold,
                "balanced_accuracy": balanced_accuracy_score(y[val_index], pred),
                "dr": rates["dr"],
                "fpr": rates["fpr"],
                "auc": roc_auc_score(is_attack, score),
                "dr_at_fpr5": dr_at_fpr(is_attack, score, 0.05),
                "dr_at_fpr1": dr_at_fpr(is_attack, score, 0.01),
                "convergence_warnings": sum(issubclass(w.category, ConvergenceWarning) for w in caught),
            }
        )
    return rows


def write_report(path, summary, reference_gap):
    body = [
        "Validation croisée sur le train seulement, `StratifiedGroupKFold(5)` : le test n'est pas consulté. Valeurs : moyenne ± écart-type par pli.",
        "",
        "Biais connu : les features ont été sélectionnées sur tout le train avant le découpage, ce qui rend ces scores optimistes (corrigé à l'étape 7).",
        "",
        "DR@FPR : seuil lu sur le pli de validation lui-même, donc description de la courbe ROC et non performance à seuil fixé. Avec environ 167 normales par pli, FPR = 1 % correspond à une ou deux fausses alarmes.",
        "",
        f"Contrôle : la configuration de l'étape 3 reproduit `results_cv.csv` (écart maximal de balanced accuracy : {reference_gap:.2e}).",
        "",
        "| n | Modèle | class_weight | Échelle | max_iter | Bal-acc | DR | FPR | AUC | DR@FPR5 % | DR@FPR1 % | ConvergenceWarning |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for _, r in summary.iterrows():
        cells = " | ".join(f"{r[m + '_mean']:.3f} ± {r[m + '_std']:.3f}" for m in METRICS)
        body.append(
            f"| {r['n']} | {r['model']} | {r['class_weight']} | {r['scaling']} | {r['max_iter']} | {cells} "
            f"| {int(r['convergence_warnings'])}/5 |"
        )
    upsert_section(path, "Analyse de sensibilité (CV, train seulement)", "\n".join(body))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--report", type=Path, default=ROOT / "docs" / "assignment_report.md")
    args = parser.parse_args()

    start = time.perf_counter()
    config = yaml.safe_load(args.config.resolve().read_text(encoding="utf-8"))
    seed = config["seed"]
    out = args.outputs / "baselines_diag"
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(args.outputs / "datasets" / "train_meta.csv")

    fold_rows = []
    for n in sorted(config["n_values"]):
        raw = load_npz(args.outputs / "datasets" / f"train_n{n}.npz").astype(np.float64)
        scaled = {"raw": raw, "l1": normalize(raw, norm="l1")}
        for model, class_weight, scaling, max_iter in variants():
            config_row = {
                "n": n, "model": model, "class_weight": str(class_weight), "scaling": scaling,
                "max_iter": "defaut_etape3" if max_iter is None else max_iter,
            }
            rows = run_variant(scaled[scaling], meta, seed, model, class_weight, max_iter)
            fold_rows += [{**config_row, **row} for row in rows]
            print(f"n={n} {model} {class_weight} {scaling} {max_iter} : "
                  f"bal-acc {np.mean([r['balanced_accuracy'] for r in rows]):.4f}", flush=True)

    folds = pd.DataFrame(fold_rows)
    folds.to_csv(out / "sensitivity_folds.csv", index=False, lineterminator="\n")
    keys = ["n", "model", "class_weight", "scaling", "max_iter"]
    grouped = folds.groupby(keys, sort=False)
    summary = grouped[list(METRICS)].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    # Écart-type de population, comme results_cv.csv.
    for metric in METRICS:
        summary[f"{metric}_std"] = grouped[metric].std(ddof=0)
    summary["convergence_warnings"] = grouped["convergence_warnings"].apply(lambda s: int((s > 0).sum()))
    summary = summary.reset_index()
    summary.to_csv(out / "sensitivity.csv", index=False, lineterminator="\n")

    reference = pd.read_csv(args.outputs / "baselines" / "results_cv.csv")
    reference = reference[reference["tie_break"] == "lex"].set_index(["n", "model"])["cv_balanced_accuracy"]
    base = summary[
        (summary["class_weight"] == "balanced") & (summary["scaling"] == "raw") & (summary["max_iter"] == "defaut_etape3")
    ].set_index(["n", "model"])["balanced_accuracy_mean"]
    gap = float((base - reference.loc[base.index]).abs().max())
    write_report(args.report, summary, gap)
    write_run_info(
        out / "run_info.json", seed, time.perf_counter() - start, ("numpy", "pandas", "pyyaml", "scikit-learn", "scipy")
    )
    print(f"{len(summary)} variantes, écart à l'étape 3 : {gap:.2e} -> {out}")


if __name__ == "__main__":
    main()
