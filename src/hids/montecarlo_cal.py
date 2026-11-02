"""Monte Carlo du mode class_cal : calibration sur un échantillon indépendant."""
import numpy as np
import pandas as pd

from hids.feasibility import separation_index
from hids.models import ChanceConstrainedClassifier
from hids.moments import class_moments
from hids.montecarlo import C, RIDGE_C, calibrate_separation, class_params, evaluate, key_rng, true_separation
from hids.montecarlo_hd import _draw_train, _is_degenerate, _safe_fit
from hids.simulate import sample, true_moments

CAL_GRID = {
    "laws": ("gaussian", "poisson", "negbin_r5"),
    "dims": (50, 100, 200),
    "Ns": (200, 833),
    "deltas": (2.0, 3.5),
    "ps": (0.90, 0.95),
    "fractions": (0.5, 0.7),
    "repetitions": 30,
    "M": 10_000,
}
CAL_SMOKE = {**CAL_GRID, "laws": ("gaussian",), "dims": (50,), "Ns": (200,), "deltas": (3.5,), "ps": (0.90,),
             "fractions": (0.5,), "repetitions": 2, "M": 1000}
METRICS = ("S_minus", "S_plus", "fpr", "recall", "acc_minus", "acc_plus")


def cal_targets(grid):
    """{(loi, d, cible): effect_size ou None si non atteignable}."""
    return {(law, d, delta): calibrate_separation(law, d, delta)
            for law in grid["laws"] for d in grid["dims"] for delta in grid["deltas"]}


def cal_tasks(grid, seed, targets):
    keyed = []
    for (law, d, delta), effect in sorted(targets.items()):
        if effect is None:
            continue
        for N in grid["Ns"]:
            for repetition in range(grid["repetitions"]):
                keyed.append(((law, d, N, repetition, delta), {
                    "grid": grid, "seed": seed, "law": law, "d": d, "N": N, "repetition": repetition,
                    "delta": delta, "effect": effect}))
    return keyed


def direction_separation(w, mu_pos, Sigma_pos, mu_neg, Sigma_neg):
    """Séparation vraie d'une direction : wᵀ(mu₊ - mu₋) / (sqrt(wᵀΣ₊w) + sqrt(wᵀΣ₋w)). NaN si w est nul."""
    spread = np.sqrt(w @ Sigma_pos @ w) + np.sqrt(w @ Sigma_neg @ w)
    return float(w @ (mu_pos - mu_neg) / spread) if spread > 0 else float("nan")


def run_cal_task(task):
    grid, seed, law_name, d, N, repetition, delta = (task[k] for k in ("grid", "seed", "law", "d", "N", "repetition", "delta"))
    law, params = class_params(law_name, d, task["effect"])
    base_key = ("cal", law_name, d, N, repetition, delta)
    X, y = _draw_train(law, params, N, seed, base_key)
    moments = class_moments(X, y)
    delta_hat = separation_index(moments[1][0], moments[1][1], moments[-1][0], moments[-1][1], RIDGE_C)
    delta_true = true_separation(law_name, d, task["effect"])
    mu_pos, sigma_pos = true_moments(law, params[1])
    mu_neg, sigma_neg = true_moments(law, params[-1])
    X_minus = sample(law, params[-1], grid["M"], key_rng(seed, *base_key, "frais", -1))
    X_plus = sample(law, params[1], grid["M"], key_rng(seed, *base_key, "frais", 1))
    split_seed = int(key_rng(seed, *base_key, "decoupage").integers(2**31))

    def row(model_name, p, fraction, model, status, delta_value, copy):
        result = {"loi": law_name, "d": d, "N": N, "d_sur_N": d / N, "delta_cible": delta, "delta_vrai": delta_true,
                  "repetition": repetition, "modele": model_name, "p": p, "fit_fraction": fraction,
                  "status": status, "copie": copy, "delta_estime": delta_value}
        if model is None:
            result.update(dict.fromkeys((*METRICS, "degenere")))
        else:
            degenerate = model.degenere_ if model.mode == "class_cal" else _is_degenerate(model)
            result.update(evaluate(model, X_minus, X_plus), degenere=bool(degenerate))
            if model.mode != "svc":
                w = model.w_a_ if model.mode == "class_cal" else model.w_
                result["delta_dir"] = direction_separation(w, mu_pos, sigma_pos, mu_neg, sigma_neg)
        return result

    rows = []
    svc, svc_status = _safe_fit(ChanceConstrainedClassifier("svc", C=C), X, y)
    for index, p in enumerate(grid["ps"]):
        rows.append(row("svc", p, None, svc, svc_status, None, index > 0))
        full, status = _safe_fit(ChanceConstrainedClassifier("class", C=C, p=p, ridge_c=RIDGE_C), X, y)
        rows.append(row("class", p, None, full, status, delta_hat, False))
        for fraction in grid["fractions"]:
            model, status = _safe_fit(
                ChanceConstrainedClassifier("class_cal", C=C, p=p, ridge_c=RIDGE_C, fit_fraction=fraction, seed=split_seed), X, y
            )
            rows.append(row(f"class_cal_{fraction}", p, fraction, model, status,
                            model.delta_ho_ if model is not None else None, False))
    return {"key": [law_name, d, N, repetition, delta], "rows": rows}


def _mean(series):
    return float(series.astype(float).mean()) if len(series) else float("nan")


def build_cal_table(rows):
    """S sur toutes les répétitions optimales (lecture littérale) et sur les seules non dégénérées (_nd).

    Un modèle class_cal dégénéré a w = 0, ses scores sont nuls : classification, FPR et rappel n'y ont pas de
    sens, ils sont calculés sur les répétitions non dégénérées pour tous les modèles.
    """
    frame = pd.DataFrame(rows)
    keys = ["loi", "d", "N", "d_sur_N", "delta_cible", "p", "modele"]
    frame["biais_ho_dir"] = (frame["delta_estime"].astype(float) - frame["delta_dir"].astype(float)) / frame["delta_dir"].astype(float)
    table = []
    for values, group in frame.groupby(keys, sort=True):
        ok = group[group["status"] == "optimal"]
        useful = ok[~ok["degenere"].astype(bool)]
        cell = dict(zip(keys, values))
        p, delta_true = cell["p"], float(group["delta_vrai"].iloc[0])
        estimate = _mean(useful["delta_estime"].dropna()) if useful["delta_estime"].notna().any() else float("nan")
        table.append(
            {
                **cell,
                "delta_vrai": delta_true,
                "delta_estime": estimate,
                "biais_relatif": (estimate - delta_true) / delta_true,
                "S_minus_moins_p": _mean(ok["S_minus"]) - p,
                "S_plus_moins_p": _mean(ok["S_plus"]) - p,
                "S_minus_moins_p_nd": _mean(useful["S_minus"]) - p,
                "S_plus_moins_p_nd": _mean(useful["S_plus"]) - p,
                "bonne_classif_minus": _mean(useful["acc_minus"]),
                "bonne_classif_plus": _mean(useful["acc_plus"]),
                "fpr": _mean(useful["fpr"]),
                "rappel": _mean(useful["recall"]),
                "degenere": int(ok["degenere"].astype(bool).sum()),
                "repetitions_optimales": len(ok),
                "part_degeneree": float(ok["degenere"].astype(bool).mean()) if len(ok) else float("nan"),
                "ajustements_non_optimaux": int(len(group) - len(ok)),
                "delta_dir": _mean(ok["delta_dir"]),
                "efficacite_direction": _mean(ok["delta_dir"]) / delta_true,
                "biais_ho_dir": _mean(ok["biais_ho_dir"].dropna()),
            }
        )
    return pd.DataFrame(table)


def expectations(table):
    """E5 à E8, déclarés d'avance. Chaque attendu porte sur toutes les cellules concernées."""
    keys = ["loi", "d", "N", "d_sur_N", "delta_cible", "p"]
    calibrated = table[table["modele"].str.startswith("class_cal")]
    full = table[table["modele"] == "class"].set_index(keys)
    e5_cells = calibrated[calibrated["part_degeneree"] <= 0.2]
    worst = e5_cells[["S_minus_moins_p", "S_plus_moins_p"]].min(axis=1)
    worst_nd = e5_cells[["S_minus_moins_p_nd", "S_plus_moins_p_nd"]].min(axis=1)
    e5 = {"cellules": len(e5_cells), "echecs": int((worst < -0.02).sum()), "pire": float(worst.min()),
          "echecs_non_degenerees": int((worst_nd < -0.02).sum()), "pire_non_degenerees": float(worst_nd.min()),
          "confirme": bool((worst >= -0.02).all())}

    high = calibrated[calibrated["d_sur_N"] >= 0.5].copy()
    index = pd.MultiIndex.from_frame(high[keys])
    reference = (full.loc[index, "S_minus_moins_p"].to_numpy() + full.loc[index, "S_plus_moins_p"].to_numpy()) / 2
    high["gain"] = (high["S_minus_moins_p"] + high["S_plus_moins_p"]) / 2 - reference
    high["gain_nd"] = (high["S_minus_moins_p_nd"] + high["S_plus_moins_p_nd"]) / 2 - reference
    e6 = {"cellules": len(high), "cellules_gain_ge_0_02": int((high["gain"] >= 0.02).sum()),
          "gain_moyen": float(high["gain"].mean()), "gain_min": float(high["gain"].min()),
          "cellules_gain_nd_ge_0_02": int((high["gain_nd"] >= 0.02).sum()),
          "gain_moyen_nd": float(high["gain_nd"].mean()), "confirme": bool((high["gain"] >= 0.02).all())}

    usable = calibrated[calibrated["part_degeneree"] < 1]
    hat = table[(table["modele"] == "class") & (table["d_sur_N"] >= 0.5)]
    e8 = {"cellules": len(usable), "biais_abs_max": float(usable["biais_relatif"].abs().max()),
          "biais_min": float(usable["biais_relatif"].min()), "biais_max": float(usable["biais_relatif"].max()),
          "cellules_abs_lt_5_pct": int((usable["biais_relatif"].abs() < 0.05).sum()),
          "delta_hat_min_d_sur_N_0_5": float(hat["biais_relatif"].min()),
          "delta_hat_max_d_sur_N_0_5": float(hat["biais_relatif"].max()),
          "confirme": bool((usable["biais_relatif"].abs() < 0.05).all())}
    e7 = (
        table[table["modele"] != "svc"]
        .assign(famille=lambda t: t["modele"], classif=lambda t: (t["bonne_classif_minus"] + t["bonne_classif_plus"]) / 2)
        .groupby(["delta_cible", "d_sur_N", "famille"], sort=True)[["part_degeneree", "classif"]]
        .mean()
        .reset_index()
    )
    return {"E5": e5, "E6": e6, "E8": e8}, e7


def expectation_e8_prime(table):
    """E8' : biais moyen de delta_ho par rapport à delta_dir, toutes répétitions, partie B >= 100 traces."""
    calibrated = table[table["modele"].str.startswith("class_cal")].copy()
    calibrated["fraction"] = calibrated["modele"].str.rsplit("_", n=1).str[1].astype(float)
    calibrated["effectif_B"] = calibrated["N"] - np.floor(calibrated["fraction"] * calibrated["N"])
    cells = calibrated[calibrated["effectif_B"] >= 100]
    bias = cells["biais_ho_dir"]
    summary = {
        "cellules": len(cells),
        "dans_5_pct": int((bias.abs() <= 0.05).sum()),
        "biais_min": float(bias.min()),
        "biais_max": float(bias.max()),
        "biais_moyen": float(bias.mean()),
        "confirme": bool((bias.abs() <= 0.05).all()),
    }
    by_ratio = cells.groupby(["d_sur_N", "modele"], sort=True)[["biais_ho_dir", "efficacite_direction"]].mean().reset_index()
    return summary, by_ratio
