"""Partie C : diagnostics des scores out-of-fold sur le train. Le test n'est jamais lu."""
import argparse
import json
import os
import sys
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
from scipy.stats import norm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hids.diagnostics import ellipse_row, normality_summary  # noqa: E402
from hids.models import ChanceConstrainedClassifier as Model  # noqa: E402
from hids.montecarlo import key_rng  # noqa: E402
from hids.pipeline import fit_preprocessor  # noqa: E402
from hids.report import write_run_info  # noqa: E402
from hids.representation_cv import _load, outer_folds  # noqa: E402

P = 0.90
COLORS = {"svc": "#2a78d6", "class+gaussian": "#eb6834", "class+cantelli": "#1baf7a", "class_cal": "#eda100"}
INK = "#333333"
CLASS_NAMES = {1: "Attack", -1: "Normal"}


def make_models(choice, seed, fold):
    common = {"C": choice["C"], "ridge_c": choice["ridge_c"]}
    split_seed = int(key_rng(seed, "oof", fold).integers(2**31))
    return {
        "svc": Model("svc", C=choice["C"]),
        "class+gaussian": Model("class", p=P, kappa_rule="gaussian", **common),
        "class+cantelli": Model("class", p=P, kappa_rule="cantelli", **common),
        "class_cal": Model("class_cal", p=P, kappa_rule="gaussian", fit_fraction=choice["fit_fraction"], seed=split_seed, **common),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    start = time.perf_counter()
    config = yaml.safe_load(args.config.resolve().read_text(encoding="utf-8"))
    seed = config["seed"]
    name = "shortlist_smoke.json" if args.smoke else "shortlist.json"
    choice = json.loads((args.outputs / "representation_cv" / name).read_text(encoding="utf-8"))
    meta, y, groups, X, totals = _load(str(args.outputs), choice["n"])
    ids = meta["trace_id"].to_numpy()

    scores, margin_rows, degenerate = [], [], []
    for fold, (train, val) in enumerate(outer_folds(meta, groups, seed)):
        pre = fit_preprocessor(X[train], (y[train] == 1).astype(int), totals[train], choice["K"], choice["transformation"],
                               choice["standardisation"], choice["support_min"], seed)
        Z_t, Z_v = pre.transform(X[train], totals[train]), pre.transform(X[val], totals[val])
        if set(ids[train]) & set(ids[val]):
            raise AssertionError("Une trace notée a servi à l'ajustement")
        for name, model in make_models(choice, seed, fold).items():
            kwargs = {"groups": groups[train]} if model.mode == "class_cal" else {}
            try:
                model.fit(Z_t, y[train], **kwargs)
            except RuntimeError:
                degenerate.append({"modele": name, "pli": fold, "degenere": True})
                continue
            is_degenerate = bool(model.degenere_) if model.mode == "class_cal" else bool(np.linalg.norm(model.w_) < 1e-6)
            degenerate.append({"modele": name, "pli": fold, "degenere": is_degenerate})
            if is_degenerate:
                continue
            values = y[val] * model.decision_function(Z_v)
            scores.append(pd.DataFrame({"modele": name, "pli": fold, "trace_id": ids[val], "y": y[val], "famille": meta["classe"].to_numpy()[val], "Z": values}))
            for label in (1, -1):
                part = values[y[val] == label]
                margin_rows.append({"modele": name, "pli": fold, "classe": CLASS_NAMES[label], "M": float(part.mean() / part.std(ddof=1))})
    out = args.outputs / "scores"
    out.mkdir(parents=True, exist_ok=True)
    degenerate = pd.DataFrame(degenerate)
    degenerate.to_csv(out / "degeneres.csv", index=False, lineterminator="\n")
    table = pd.concat(scores) if scores else pd.DataFrame(columns=["modele", "pli", "trace_id", "y", "famille", "Z"])
    if table.duplicated(["modele", "trace_id"]).any():
        raise AssertionError("Une trace a reçu deux scores out-of-fold")
    table.to_csv(out / "oof_scores.csv", index=False, lineterminator="\n")
    margins = pd.DataFrame(margin_rows)
    margins.to_csv(out / "marges_mahalanobis.csv", index=False, lineterminator="\n")

    rows = []
    for (name, label), part in table.groupby(["modele", "y"], sort=True):
        rows.append({"modele": name, "groupe": CLASS_NAMES[label], "niveau": "classe", **normality_summary(part["Z"])})
    for (name, family), part in table[table["y"] == 1].groupby(["modele", "famille"], sort=True):
        rows.append({"modele": name, "groupe": family, "niveau": "famille_descriptif", **normality_summary(part["Z"])})
    normality = pd.DataFrame(rows)
    normality.to_csv(out / "normalite.csv", index=False, lineterminator="\n")

    K_values = sorted({2, 10, 50, int(X.shape[1]) if choice["K"] is None else choice["K"]})
    pd.DataFrame([ellipse_row(d, p) for d in K_values for p in (0.8, 0.9, 0.95)]).to_csv(out / "ellipse.csv", index=False, lineterminator="\n")

    models = sorted(table["modele"].unique())
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharex=True, sharey=True)
    for axis, label in zip(axes, (-1, 1)):
        for name in models:
            part = table[(table["modele"] == name) & (table["y"] == label)]["Z"].to_numpy()
            standardized = np.sort((part - part.mean()) / part.std(ddof=1))
            theoretical = norm.ppf((np.arange(len(part)) + 0.5) / len(part))
            axis.plot(theoretical, standardized, color=COLORS[name], linewidth=2, label=name)
        axis.plot([-3.5, 3.5], [-3.5, 3.5], color="#aaaaaa", linewidth=1)
        axis.set_title(f"Classe {CLASS_NAMES[label]}", fontsize=10, color=INK)
        axis.set_xlabel("Quantile gaussien", fontsize=9, color=INK)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(color="#eeeeee", linewidth=0.8)
    axes[0].set_ylabel("Score Z standardisé", fontsize=9, color=INK)
    axes[1].legend(fontsize=8, frameon=False)
    figure.tight_layout()
    figure.savefig(out / "qqplot.png", dpi=160)
    plt.close(figure)
    write_run_info(out / "run_info.json", seed, time.perf_counter() - start, ("clarabel", "cvxpy", "matplotlib", "numpy", "pandas", "pyyaml", "scipy", "statsmodels"))
    print(normality[normality["niveau"] == "classe"].round(4).to_string(index=False))
    print(degenerate.groupby("modele")["degenere"].sum().to_string())
    print(margins.groupby(["modele", "classe"])["M"].mean().round(3).to_string())


if __name__ == "__main__":
    main()
