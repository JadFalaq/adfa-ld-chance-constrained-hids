"""Partie A : CV groupée de class_cal sur le train réel."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from hids.evaluate import cluster_bootstrap_rate
from hids.features import permutation_null
from hids.models import ChanceConstrainedClassifier, kappa_cantelli, kappa_gauss
from hids.moments import class_moments, regularize, report
from hids.montecarlo import key_rng
from hids.pipeline import fit_preprocessor

RIDGE = 1e-2
C = 100.0
FIT_FRACTION = 0.5
N_BOOT = 2000
CV_GRID = {
    "representations": [("unigramme", None, None)] + [("ngramme", n, K) for n in (3, 5, 7) for K in (20, 50, 100, 200)],
    "transformations": ("sqrt", "log1p", "relative"),
    "standardize": (False, True),
    "min_support": (1, 5),
    "ps": (0.80, 0.90, 0.95),
    "rules": ("gaussian", "cantelli"),
}
CV_SMOKE = {
    "representations": [("unigramme", None, None), ("ngramme", 3, 20)],
    "transformations": ("sqrt",),
    "standardize": (False,),
    "min_support": (1,),
    "ps": (0.90,),
    "rules": ("gaussian",),
}
TRANSFORM_ORDER = {"sqrt": 0, "log1p": 1, "relative": 2}


def outer_folds(meta, groups, seed):
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(meta)), meta["classe"], groups))


@lru_cache(maxsize=8)
def _load(folder, n):
    meta = pd.read_csv(Path(folder) / "datasets" / "train_meta.csv")
    y = np.where(meta["label_binaire"] == 1, 1, -1)
    groups = pd.read_csv(Path(folder) / "representation" / "groups.csv")
    if groups["trace_id"].tolist() != meta["trace_id"].tolist():
        raise AssertionError("groups.csv n'est pas aligné avec train_meta.csv")
    lengths = np.load(Path(folder) / "representation_cv" / "lengths.npy")
    if n is None:
        X, totals = load_npz(Path(folder) / "representation_cv" / "unigram.npz"), lengths
    else:
        X, totals = load_npz(Path(folder) / "datasets" / f"train_n{n}.npz"), lengths - n + 1
    return meta, y, groups["groupe"].to_numpy(), X.tocsr(), totals


@lru_cache(maxsize=16)
def _fold_null(folder, n, fold, seed):
    meta, y, groups, X, _ = _load(folder, n)
    train, _ = outer_folds(meta, groups, seed)[fold]
    sequence = np.random.SeedSequence(int(key_rng(seed, "null", n, fold).integers(2**31)))
    return permutation_null(X[train], (y[train] == 1).astype(int), sequence)


def regularized_condition(Sigma):
    """Conditionnement après ridge. Une classe sans variance sur les colonnes retenues donne l'infini."""
    if np.trace(Sigma) <= 0:
        return float("inf")
    return report(regularize(Sigma, "ridge", c=RIDGE))["condition"]


def direction_stats(u, y):
    pos, neg = u[y == 1], u[y == -1]
    spread = pos.std(ddof=1) + neg.std(ddof=1)
    return float((pos.mean() - neg.mean()) / spread) if spread > 0 else 0.0


def novelty_rate(X_val, y_val, X_train, y_train):
    """Part des normales de V ayant une colonne non nulle parmi celles nulles dans les normales de T."""
    null_columns = np.asarray((X_train[y_train == -1] != 0).sum(axis=0)).ravel() == 0
    return float((X_val[y_val == -1][:, null_columns] != 0).sum(axis=1).astype(bool).mean())


def run_cv_task(task):
    """Une configuration (représentation, transformation, standardisation, support), 5 plis."""
    folder, seed, grid = task["folder"], task["seed"], task["grid"]
    name, n, K = task["representation"]
    meta, y, groups, X, totals = _load(folder, n)
    trace_ids = meta["trace_id"].to_numpy()
    fold_rows, pooled = [], {}
    for fold, (train, val) in enumerate(outer_folds(meta, groups, seed)):
        ids_t = set(trace_ids[train].tolist())
        y_binary = (y[train] == 1).astype(int)
        null = None if K is None else _fold_null(folder, n, fold, seed)
        pre = fit_preprocessor(X[train], y_binary, totals[train], K, task["transformation"], task["standardize"], task["min_support"], seed, null)
        Z_t, Z_v = pre.transform(X[train], totals[train]), pre.transform(X[val], totals[val])
        if set(trace_ids[train].tolist()) - ids_t or set(trace_ids[train].tolist()) & set(trace_ids[val].tolist()):
            raise AssertionError("Identifiants ajustés hors de T")
        common = {"representation": name, "n": n, "K": K, "transformation": task["transformation"],
                  "standardisation": task["standardize"], "support_min": task["min_support"], "pli": fold, "K_eff": len(pre.columns)}
        if len(pre.columns) == 0:
            fold_rows.append({**common, "statut": "aucune colonne", "degenere": True})
            continue
        conditions = [regularized_condition(Sigma) for _, Sigma in class_moments(Z_t, y[train]).values()]
        novelty = novelty_rate(X[val][:, pre.columns], y[val], X[train][:, pre.columns], y[train])
        svc = ChanceConstrainedClassifier("svc", C=C)
        try:
            auc_svc = float(roc_auc_score(y[val], svc.fit(Z_t, y[train]).decision_function(Z_v)))
        except (RuntimeError, ValueError):
            auc_svc = float("nan")
        for p in grid["ps"]:
            for rule in grid["rules"]:
                kappa = kappa_gauss(p) if rule == "gaussian" else kappa_cantelli(p)
                model = ChanceConstrainedClassifier(
                    "class_cal", C=C, p=p, kappa_rule=rule, ridge_c=RIDGE, fit_fraction=FIT_FRACTION,
                    seed=int(key_rng(seed, "decoupage", name, n, K, task["transformation"], fold).integers(2**31)),
                )
                row = {**common, "p": p, "regle": rule, "kappa": kappa, "conditionnement": float(max(conditions)),
                       "taux_nouveaute": novelty, "auc_svc": auc_svc}
                try:
                    model.fit(Z_t, y[train], groups=groups[train])
                except (RuntimeError, ValueError) as error:
                    fold_rows.append({**row, "statut": f"echec: {error}", "degenere": True})
                    continue
                if set(trace_ids[train][np.concatenate(model.split_)].tolist()) - ids_t:
                    raise AssertionError("Identifiants ajustés hors de T")
                u_v = Z_v @ model.w_a_
                margins = y[val] * model.decision_function(Z_v)
                satisfied = margins >= 1
                good = margins >= 0
                row.update(
                    statut="optimal", degenere=bool(model.degenere_), delta_ho=model.delta_ho_,
                    delta_v=direction_stats(u_v, y[val]),
                    auc_direction=float(roc_auc_score(y[val], u_v)) if np.ptp(u_v) > 0 else float("nan"),
                )
                for label, suffix in ((1, "plus"), (-1, "minus")):
                    mask = y[val] == label
                    row[f"S_{suffix}"] = float(satisfied[mask].mean())
                    row[f"classif_{suffix}"] = float(good[mask].mean()) if not model.degenere_ else float("nan")
                fold_rows.append(row)
                if not model.degenere_:
                    store = pooled.setdefault((p, rule), {"y": [], "sat": [], "good": [], "groups": []})
                    store["y"].append(y[val])
                    store["sat"].append(satisfied)
                    store["good"].append(good)
                    store["groups"].append(groups[val])
    return {"key": task["key"], "rows": fold_rows, "pooled": _pooled_rows(task, pooled, seed)}


def _pooled_rows(task, pooled, seed):
    rows = []
    name, n, K = task["representation"]
    for (p, rule), store in sorted(pooled.items()):
        y, sat, good, groups = (np.concatenate(store[key]) for key in ("y", "sat", "good", "groups"))
        row = {"representation": name, "n": n, "K": K, "transformation": task["transformation"],
               "standardisation": task["standardize"], "support_min": task["min_support"], "p": p, "regle": rule}
        for label, suffix in ((1, "plus"), (-1, "minus")):
            mask = y == label
            row[f"S_pooled_{suffix}"] = float(sat[mask].mean())
            row[f"classif_pooled_{suffix}"] = float(good[mask].mean())
            sequence = key_rng(seed, "bootstrap", name, n, K, task["transformation"], task["standardize"], task["min_support"], p, rule, label)
            low, high = cluster_bootstrap_rate(sat[mask], groups[mask], np.zeros(mask.sum()), N_BOOT, int(sequence.integers(2**31)))
            row[f"S_low_{suffix}"], row[f"S_high_{suffix}"] = low, high
        rows.append(row)
    return rows


def all_cv_tasks(grid, folder, seed):
    keyed = []
    for representation in grid["representations"]:
        for transformation in grid["transformations"]:
            for standardize in grid["standardize"]:
                for min_support in grid["min_support"]:
                    key = [*map(str, representation), transformation, str(standardize), str(min_support)]
                    keyed.append((key, {"folder": str(folder), "seed": seed, "grid": grid, "representation": representation,
                                        "transformation": transformation, "standardize": standardize,
                                        "min_support": min_support, "key": key}))
    return keyed


def summarise_folds(folds):
    keys = ["representation", "n", "K", "transformation", "standardisation", "support_min", "p", "regle"]
    optimal = folds.assign(degenere=folds["degenere"].astype(bool))
    return (
        optimal.groupby(keys, dropna=False, sort=True)
        .agg(abstention=("degenere", "mean"), delta_ho=("delta_ho", "mean"), delta_v=("delta_v", "mean"),
             delta_v_std=("delta_v", "std"), K_eff=("K_eff", "mean"), auc_direction=("auc_direction", "mean"),
             auc_svc=("auc_svc", "mean"), taux_nouveaute=("taux_nouveaute", "mean"),
             conditionnement=("conditionnement", "median"), S_plus_plis=("S_plus", "mean"), S_minus_plis=("S_minus", "mean"))
        .reset_index()
    )


def shortlist(summary):
    """Déclarée d'avance : unigramme et K_eff <= 100, à p = 0,90 gaussian ; score = delta_V moyen / kappa_gauss(0,90).

    Cinq meilleures ; à moins de 0,05 du meilleur score, le plus petit K puis sqrt, log1p, relative.
    Ensuite, sans standardisation et le plus petit support, pour une règle totalement déterminée.
    """
    rows = summary[(summary["p"] == 0.90) & (summary["regle"] == "gaussian")].copy()
    rows = rows[(rows["representation"] == "unigramme") | (rows["K_eff"] <= 100)]
    rows["score"] = rows["delta_v"] / kappa_gauss(0.90)
    rows["K_rang"] = rows["K"].fillna(150)
    rows["transformation_rang"] = rows["transformation"].map(TRANSFORM_ORDER)
    best_score = rows["score"].max()
    ordered = rows.assign(ex_aequo=rows["score"] >= best_score - 0.05).sort_values(
        ["ex_aequo", "K_rang", "transformation_rang", "standardisation", "support_min", "score"],
        ascending=[False, True, True, True, True, False],
    )
    best = ordered.iloc[0]
    top = rows.sort_values("score", ascending=False).head(5)
    return best, top
