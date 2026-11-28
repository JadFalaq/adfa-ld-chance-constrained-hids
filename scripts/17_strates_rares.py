"""Piste 4, EXPLORATOIRE et postérieure : S selon la présence d'appels rares et la longueur, sur le train et l'exploration.

Ni le test scellé ni son cache ne sont lus. La moitié d'exploration est relue depuis sa sauvegarde, sans nouvel accès.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
import yaml  # noqa: E402
from scipy.sparse import load_npz  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hids.diagnostics import strata_table  # noqa: E402
from hids.models import ChanceConstrainedClassifier as Model  # noqa: E402
from hids.montecarlo import key_rng  # noqa: E402
from hids.pipeline import fit_preprocessor  # noqa: E402
from hids.report import write_run_info  # noqa: E402
from hids.representation_cv import _load, outer_folds  # noqa: E402
from hids.training import load_frozen  # noqa: E402

LABEL = "exploratoire, postérieur"
RARE_FREQUENCY = 200
TARGET = "class_cal|p=0.9|gaussian"


def oof_normals(outputs, seed, choice, config):
    """Normales du train notées hors pli, avec la configuration gelée. Renvoie (indices, satisfaction, scores)."""
    meta, y, groups, X, totals = _load(str(outputs), choice["n"])
    indices, satisfied, scores = [], [], []
    for fold, (train, val) in enumerate(outer_folds(meta, groups, seed)):
        pre = fit_preprocessor(X[train], (y[train] == 1).astype(int), totals[train], choice["K"], choice["transformation"],
                               choice["standardisation"], choice["support_min"], seed)
        model = Model("class_cal", C=config["C"], p=0.9, kappa_rule="gaussian", ridge_c=config["ridge_c"], fit_fraction=0.5,
                      seed=int(key_rng(seed, "exploration_oof", fold).integers(2**31)))
        model.fit(pre.transform(X[train], totals[train]), y[train], groups=groups[train])
        if model.degenere_:
            continue
        normals = val[y[val] == -1]
        values = model.decision_function(pre.transform(X[normals], totals[normals]))
        indices.append(normals)
        scores.append(values)
        satisfied.append(-values >= 1)
    return np.concatenate(indices), np.concatenate(satisfied), np.concatenate(scores)


def logistic(satisfied, has_rare, lengths):
    """Régression logistique descriptive de la satisfaction sur log(longueur) et la présence d'un appel rare."""
    design = sm.add_constant(np.column_stack([np.log(lengths), has_rare.astype(float)]))
    result = sm.Logit(satisfied.astype(float), design).fit(disp=False)
    names = ("constante", "log_longueur", "appel_rare")
    return {name: {"coef": float(c), "ic95": [float(a), float(b)], "p": float(p)}
            for name, c, (a, b), p in zip(names, result.params, result.conf_int(), result.pvalues)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()

    start = time.perf_counter()
    config = yaml.safe_load(args.config.resolve().read_text(encoding="utf-8"))
    seed = config["seed"]
    choice = json.loads((args.outputs / "representation_cv" / "shortlist.json").read_text(encoding="utf-8"))
    manifest = json.loads((args.outputs / "models" / "MANIFEST.json").read_text(encoding="utf-8"))
    frozen = load_frozen(args.outputs / "models", next(r for r in manifest if r["modele"] == TARGET))
    unigram = load_npz(args.outputs / "representation_cv" / "unigram.npz").tocsr()
    lengths_train = np.load(args.outputs / "representation_cv" / "lengths.npy")
    rare = np.asarray(unigram.sum(axis=0)).ravel() < RARE_FREQUENCY

    index, satisfied_train, _ = oof_normals(args.outputs, seed, choice, frozen["config"])
    has_rare_train = np.asarray((unigram[index][:, rare] != 0).sum(axis=1)).ravel() > 0
    rows_train, edges = strata_table(satisfied_train, has_rare_train, lengths_train[index])

    X_exp = load_npz(args.outputs / "exploration" / "exploration_X.npz").tocsr()
    meta_exp = pd.read_csv(args.outputs / "exploration" / "exploration_meta.csv")
    lengths_exp = meta_exp["longueur"].to_numpy()
    satisfied_exp = -frozen["model"].decision_function(frozen["preprocessor"].transform(X_exp, lengths_exp)) >= 1
    has_rare_exp = np.asarray((X_exp[:, rare] != 0).sum(axis=1)).ravel() > 0
    # Mêmes bornes de longueur que le train, pour comparer les tranches.
    rows_exp, _ = strata_table(satisfied_exp, has_rare_exp, lengths_exp, edges=edges)

    out = args.outputs / "strates"
    out.mkdir(parents=True, exist_ok=True)
    table = pd.concat([pd.DataFrame(rows_train).assign(jeu="train_hors_pli"), pd.DataFrame(rows_exp).assign(jeu="exploration")]).assign(statut=LABEL)
    table.to_csv(out / "strates.csv", index=False, lineterminator="\n")
    summary = {
        "statut": LABEL,
        "seuil_appel_rare": RARE_FREQUENCY,
        "appels_rares": int(rare.sum()),
        "bornes_longueur": edges.tolist(),
        "part_avec_appel_rare": {"train": float(has_rare_train.mean()), "exploration": float(has_rare_exp.mean())},
        "longueur_mediane": {
            "train_avec_rare": float(np.median(lengths_train[index][has_rare_train])),
            "train_sans_rare": float(np.median(lengths_train[index][~has_rare_train])),
            "exploration_avec_rare": float(np.median(lengths_exp[has_rare_exp])),
            "exploration_sans_rare": float(np.median(lengths_exp[~has_rare_exp])),
        },
        "logistique_train": logistic(satisfied_train, has_rare_train, lengths_train[index]),
        "logistique_exploration": logistic(satisfied_exp, has_rare_exp, lengths_exp),
    }
    (out / "verdict.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    write_run_info(out / "run_info.json", seed, time.perf_counter() - start, ("clarabel", "cvxpy", "numpy", "pandas", "pyyaml", "scipy", "statsmodels"))
    print(table.drop(columns="statut").round(3).to_string(index=False))
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
