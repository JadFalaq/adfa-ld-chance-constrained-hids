"""Monte Carlo en dimension élevée (ridge variable) et tampon de marge à kappa fixé."""
import numpy as np
import pandas as pd

from hids.feasibility import separation_index
from hids.models import ChanceConstrainedClassifier
from hids.moments import class_moments
from hids.montecarlo import (
    C,
    DEGENERATE_NORM,
    DEGENERATE_XI,
    RIDGE_C,
    calibrate_separation,
    class_params,
    evaluate,
    key_rng,
    true_separation,
)
from hids.simulate import perturb_params, sample

HD_GRID = {
    "laws": ("gaussian", "poisson", "negbin_r5"),
    "dims": (20, 50, 100, 200),
    "Ns": (200, 833),
    "ridges": (1e-3, 1e-2, 1e-1),
    "targets": (3.5, 2.0),
    "p": 0.90,
    "repetitions": 30,
    "M": 10_000,
}
HD_SMOKE = {**HD_GRID, "laws": ("gaussian",), "dims": (20,), "Ns": (200,), "ridges": (1e-3, 1e-2), "repetitions": 2, "M": 1000}
BUFFER_GRID = {
    "laws": ("gaussian", "poisson", "negbin_r5", "dirichlet_multinomial"),
    "dims": (5, 20),
    "N": 833,
    "delta": 3.5,
    "kappas": (1.28, 2.0, 3.0),
    "shifts": (0.0, 0.1, 0.2),
    "repetitions": 30,
    "M": 10_000,
}
BUFFER_SMOKE = {**BUFFER_GRID, "laws": ("gaussian",), "dims": (5,), "repetitions": 2, "M": 1000}


def _draw_train(law, params, N, seed, base_key):
    X = np.vstack([sample(law, params[label], N, key_rng(seed, *base_key, "train", label)) for label in (-1, 1)])
    return X, np.concatenate([-np.ones(N, dtype=int), np.ones(N, dtype=int)])


def _safe_fit(model, X, y):
    try:
        model.fit(X, y)
    except RuntimeError as error:
        return None, f"non_optimal: {error}"
    return model, "optimal"


def _is_degenerate(model):
    both_slack = isinstance(model.xi_, dict) and min(model.xi_[-1], model.xi_[1]) >= DEGENERATE_XI
    return bool(np.linalg.norm(model.w_) < DEGENERATE_NORM or both_slack)


def hd_targets(grid):
    """{(loi, d): (cible, effect_size)}. Essaie les cibles dans l'ordre ; cellule absente si aucune n'est atteinte."""
    targets = {}
    for law in grid["laws"]:
        for d in grid["dims"]:
            for target in grid["targets"]:
                effect = calibrate_separation(law, d, target)
                if effect is not None:
                    targets[(law, d)] = (target, effect)
                    break
    return targets


def hd_tasks(grid, seed, targets):
    keyed = []
    for (law, d), (target, effect) in sorted(targets.items()):
        for N in grid["Ns"]:
            for repetition in range(grid["repetitions"]):
                keyed.append(((law, d, N, repetition), {"grid": grid, "seed": seed, "law": law, "d": d, "N": N,
                                                       "repetition": repetition, "target": target, "effect": effect}))
    return keyed


def run_hd_task(task):
    """Même train et même jeu frais pour tous les ridge_c. svc n'en dépend pas : ajusté une fois, recopié."""
    grid, seed, law_name, d, N, repetition = (task[k] for k in ("grid", "seed", "law", "d", "N", "repetition"))
    law, params = class_params(law_name, d, task["effect"])
    base_key = ("hd", law_name, d, N, repetition)
    X, y = _draw_train(law, params, N, seed, base_key)
    moments = class_moments(X, y)
    X_minus = sample(law, params[-1], grid["M"], key_rng(seed, *base_key, "frais", -1))
    X_plus = sample(law, params[1], grid["M"], key_rng(seed, *base_key, "frais", 1))

    svc, svc_status = _safe_fit(ChanceConstrainedClassifier("svc", C=C), X, y)
    rows = []
    for index, ridge in enumerate(grid["ridges"]):
        common = {
            "loi": law_name, "d": d, "N": N, "d_sur_N": d / N, "ridge_c": ridge, "repetition": repetition,
            "delta_cible": task["target"],
            "delta_vrai": true_separation(law_name, d, task["effect"], ridge),
            "delta_hat": separation_index(moments[1][0], moments[1][1], moments[-1][0], moments[-1][1], ridge),
        }
        model = ChanceConstrainedClassifier("class", C=C, p=grid["p"], kappa_rule="gaussian", ridge_c=ridge)
        fitted, status = _safe_fit(model, X, y)
        for name, candidate, candidate_status, copy in (
            ("class+gaussian", fitted, status, False),
            ("svc", svc, svc_status, index > 0),
        ):
            row = {**common, "modele": name, "p": grid["p"], "status": candidate_status, "copie": copy}
            if candidate is not None:
                row.update(evaluate(candidate, X_minus, X_plus), degenere=_is_degenerate(candidate))
            else:
                row.update(dict.fromkeys(("S_minus", "S_plus", "fpr", "recall", "acc_minus", "acc_plus", "degenere")))
            rows.append(row)
    return {"key": [law_name, d, N, repetition], "rows": rows}


def build_hd_table(rows):
    frame = pd.DataFrame(rows)
    keys = ["loi", "d", "N", "d_sur_N", "ridge_c", "modele", "p", "delta_cible"]
    table = []
    for values, group in frame.groupby(keys, sort=True):
        ok = group[group["status"] == "optimal"]
        S_minus, S_plus = ok["S_minus"].astype(float).mean(), ok["S_plus"].astype(float).mean()
        delta_true = float(group["delta_vrai"].mean())
        delta_hat = float(group["delta_hat"].mean())
        table.append(
            {
                **dict(zip(keys, values)),
                "delta_vrai": delta_true,
                "delta_hat": delta_hat,
                "biais_relatif": (delta_hat - delta_true) / delta_true,
                "S_minus": S_minus,
                "S_plus": S_plus,
                "S_moins_p": (S_minus + S_plus) / 2 - values[6],
                "bonne_classif_minus": ok["acc_minus"].astype(float).mean(),
                "bonne_classif_plus": ok["acc_plus"].astype(float).mean(),
                "fpr": ok["fpr"].astype(float).mean(),
                "rappel": ok["recall"].astype(float).mean(),
                "degenere": int(ok["degenere"].astype(bool).sum()),
                "repetitions_optimales": len(ok),
                "ajustements_non_optimaux": int(len(group) - len(ok)),
            }
        )
    return pd.DataFrame(table)


def buffer_tasks(grid, seed, targets):
    keyed = []
    for (law, d), effect in sorted(targets.items()):
        for repetition in range(grid["repetitions"]):
            keyed.append(((law, d, repetition), {"grid": grid, "seed": seed, "law": law, "d": d,
                                                "repetition": repetition, "effect": effect}))
    return keyed


def buffer_targets(grid):
    return {(law, d): calibrate_separation(law, d, grid["delta"]) for law in grid["laws"] for d in grid["dims"]}


def run_buffer_task(task):
    grid, seed, law_name, d, repetition = (task[k] for k in ("grid", "seed", "law", "d", "repetition"))
    law, params = class_params(law_name, d, task["effect"])
    base_key = ("tampon", law_name, d, repetition)
    X, y = _draw_train(law, params, grid["N"], seed, base_key)
    X_plus = sample(law, params[1], grid["M"], key_rng(seed, *base_key, "frais", 1))
    fresh = {}
    for shift in grid["shifts"]:
        shifted = perturb_params(law, params[-1], "mean_shift", shift) if shift else params[-1]
        fresh[shift] = sample(law, shifted, grid["M"], key_rng(seed, *base_key, "frais", -1, shift))
    rows = []
    for kappa in grid["kappas"]:
        model, status = _safe_fit(ChanceConstrainedClassifier("class", C=C, kappa=kappa, ridge_c=RIDGE_C), X, y)
        for shift, X_minus in fresh.items():
            row = {"loi": law_name, "d": d, "kappa": kappa, "decalage": shift, "repetition": repetition, "status": status}
            if model is not None:
                row.update(evaluate(model, X_minus, X_plus), degenere=_is_degenerate(model))
            else:
                row.update(dict.fromkeys(("S_minus", "S_plus", "fpr", "recall", "acc_minus", "acc_plus", "degenere")))
            rows.append(row)
    return {"key": [law_name, d, repetition], "rows": rows}


def build_buffer_table(rows):
    frame = pd.DataFrame(rows)
    keys = ["loi", "d", "kappa", "decalage"]
    table = []
    for values, group in frame.groupby(keys, sort=True):
        ok = group[group["status"] == "optimal"]
        table.append(
            {
                **dict(zip(keys, values)),
                "S_minus": ok["S_minus"].astype(float).mean(),
                "bonne_classif_minus": ok["acc_minus"].astype(float).mean(),
                "rappel": ok["recall"].astype(float).mean(),
                "degenere": int(ok["degenere"].astype(bool).sum()),
                "repetitions_optimales": len(ok),
                "ajustements_non_optimaux": int(len(group) - len(ok)),
            }
        )
    return pd.DataFrame(table)


def smallest_kappa(table, threshold=0.90):
    """Plus petit kappa de la grille tel que S_minus >= threshold, par (loi, d, décalage). Vide si aucun."""
    rows = []
    for (law, d, shift), group in table.groupby(["loi", "d", "decalage"], sort=True):
        passing = group[group["S_minus"] >= threshold]["kappa"]
        rows.append({"loi": law, "d": d, "decalage": shift, "kappa_min": passing.min() if len(passing) else None})
    return pd.DataFrame(rows)


