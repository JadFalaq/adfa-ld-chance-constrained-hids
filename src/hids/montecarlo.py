"""Monte Carlo séparé : fréquence de satisfaction sur jeux frais de lois connues."""
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cvxpy as cp
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from hids.feasibility import separation_index
from hids.models import ChanceConstrainedClassifier, kappa_cantelli, kappa_gauss
from hids.moments import class_moments
from hids.simulate import base_params, perturb_params, sample, true_moments, two_class_params

C = 100.0
GAMMA = 1.0
RIDGE_C = 1e-3
TARGET_DISTANCE = 2.5
DEGENERATE_NORM = 1e-6
DEGENERATE_XI = 0.99
FEASIBLE_RATIO = 1.1
TARGET_TOLERANCE = 1e-5
MAX_EFFECT = 1e6
NO_SHIFT = "aucun"
SHIFT_MODELS = ("svc", "class+gaussian", "class+cantelli")
SHIFT_MEAN = (("mean_shift", 0.1), ("mean_shift", 0.2))
SHIFT_DISPERSION = (("overdispersion", 1.0),)
LAW_SPECS = {
    "gaussian": ("gaussian", {}),
    "poisson": ("poisson", {}),
    "negbin_r2": ("negbin", {"r": 2.0}),
    "negbin_r5": ("negbin", {"r": 5.0}),
    "negbin_r20": ("negbin", {"r": 20.0}),
    "dirichlet_multinomial": ("dirichlet_multinomial", {}),
    "zinb": ("zinb", {}),
}
FULL_GRID = {
    "laws": tuple(LAW_SPECS),
    "dims": (5, 20),
    "ps": (0.80, 0.90, 0.95),
    "Ns": (200, 833),
    "repetitions": 30,
    "M": 10_000,
    "deltas": (2.0, 3.5, 5.5),
    "shift_N": 833,
    "shift_p": 0.90,
    "shift_delta": 3.5,
}
SMOKE_GRID = {
    "laws": ("gaussian", "negbin_r2"),
    "dims": (5,),
    "ps": (0.80, 0.90),
    "Ns": (200, 833),
    "repetitions": 2,
    "M": 1000,
    "deltas": (2.0,),
    "shift_N": 833,
    "shift_p": 0.90,
    "shift_delta": 2.0,
}


def key_sequence(seed, *key):
    """SeedSequence dérivée de la seule clé : indépendante de l'ordre et du nombre de processus."""
    digest = hashlib.sha256(json.dumps([str(part) for part in key]).encode("utf-8")).digest()
    return np.random.SeedSequence([seed, int.from_bytes(digest[:16], "big")])


def key_rng(seed, *key):
    return np.random.default_rng(key_sequence(seed, *key))


def class_params(law_name, d, effect_size):
    law, overrides = LAW_SPECS[law_name]
    negative = {**base_params(law, d), **overrides}
    return law, {-1: negative, 1: two_class_params(law, negative, effect_size)}


def mahalanobis_distance(law_name, d, effect_size):
    """Distance entre moyennes théoriques, covariance commune moyenne. Pseudo-inverse : à T fixé,
    la covariance Dirichlet-multinomiale est singulière et la différence des moyennes orthogonale à son noyau.
    """
    law, params = class_params(law_name, d, effect_size)
    mu_minus, sigma_minus = true_moments(law, params[-1])
    mu_plus, sigma_plus = true_moments(law, params[1])
    delta = mu_plus - mu_minus
    return float(np.sqrt(delta @ np.linalg.pinv((sigma_minus + sigma_plus) / 2) @ delta))


def true_separation(law_name, d, effect_size, ridge_c=RIDGE_C):
    """Indice de séparation sur les moments théoriques."""
    law, params = class_params(law_name, d, effect_size)
    mu_neg, sigma_neg = true_moments(law, params[-1])
    mu_pos, sigma_pos = true_moments(law, params[1])
    return separation_index(mu_pos, sigma_pos, mu_neg, sigma_neg, ridge_c)


def calibrate_separation(law_name, d, target, iterations=60):
    """Dichotomie sur effect_size pour atteindre delta* = target. Renvoie None si non atteignable."""
    low, high = 0.0, 1.0
    while true_separation(law_name, d, high) < target:
        low, high = high, high * 4
        if high > MAX_EFFECT:
            return None
    for _ in range(iterations):
        middle = (low + high) / 2
        reached = true_separation(law_name, d, middle)
        if abs(reached - target) <= TARGET_TOLERANCE / 10:
            return middle
        if reached < target:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def calibrate_effect(law_name, d, target=TARGET_DISTANCE, iterations=200):
    """Dichotomie sur effect_size >= 0. Lève une erreur si la cible n'est pas atteignable."""
    low, high = 0.0, 1.0
    while mahalanobis_distance(law_name, d, high) < target:
        high *= 2
        if high > 1e6:
            raise ValueError(f"Distance {target} inatteignable pour {law_name}, d={d}")
    for _ in range(iterations):
        middle = (low + high) / 2
        if mahalanobis_distance(law_name, d, middle) < target:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def effect_table(grid):
    """Une ligne par (loi, d, cible). effect_size vide : cible non atteignable, cellule sautée."""
    rows = []
    for law_name in grid["laws"]:
        for d in grid["dims"]:
            for target in grid["deltas"]:
                effect = calibrate_separation(law_name, d, target)
                reached = None if effect is None else true_separation(law_name, d, effect)
                if reached is not None and abs(reached - target) > TARGET_TOLERANCE:
                    effect, reached = None, reached
                rows.append({"loi": law_name, "d": d, "cible": target, "atteint": reached, "effect_size": effect,
                             "statut": "atteinte" if effect is not None else "non atteignable"})
    return pd.DataFrame(rows)


def shift_scenarios(law_name):
    law = LAW_SPECS[law_name][0]
    scenarios = list(SHIFT_MEAN)
    if law in ("negbin", "zinb", "dirichlet_multinomial"):
        scenarios += SHIFT_DISPERSION
    return scenarios


def rule_kappa(model_name, p):
    if model_name == "class+gaussian":
        return kappa_gauss(p)
    if model_name == "class+cantelli":
        return kappa_cantelli(p)
    return None


def model_factories(ps):
    """Renvoie (nom, p ou None, fabrique). p None : le modèle ne dépend pas de p."""
    factories = [
        ("svc", None, lambda: ChanceConstrainedClassifier("svc", C=C)),
        ("ls", None, lambda: ChanceConstrainedClassifier("ls", gamma=GAMMA, ridge_c=RIDGE_C)),
    ]
    for p in ps:
        for rule in ("gaussian", "cantelli"):
            factories.append(
                (f"class+{rule}", p,
                 lambda p=p, rule=rule: ChanceConstrainedClassifier("class", C=C, p=p, kappa_rule=rule, ridge_c=RIDGE_C))
            )
    return factories


def evaluate(model, X_minus, X_plus):
    n_minus, n_plus = len(X_minus), len(X_plus)
    X = np.vstack([X_minus, X_plus])
    y = np.concatenate([-np.ones(n_minus, dtype=int), np.ones(n_plus, dtype=int)])
    satisfaction = model.margin_satisfaction(X, y)
    pred = model.predict(X)
    return {
        "S_minus": satisfaction[-1],
        "S_plus": satisfaction[1],
        "fpr": float(np.mean(pred[:n_minus] == 1)),
        "recall": float(np.mean(pred[n_minus:] == 1)),
        "acc_minus": float(np.mean(-model.decision_function(X_minus) >= 0)),
        "acc_plus": float(np.mean(model.decision_function(X_plus) >= 0)),
    }


def run_task(task):
    """Une répétition (loi, d, N, r) : un seul ajustement par modèle et par p."""
    grid, seed, effect = task["grid"], task["seed"], task["effect"]
    law_name, d, N, repetition = task["law"], task["d"], task["N"], task["repetition"]
    delta_target, delta_true = task["delta_target"], task["delta_true"]
    law, params = class_params(law_name, d, effect)
    base_key = (law_name, d, N, repetition, delta_target)
    X = np.vstack(
        [sample(law, params[label], N, key_rng(seed, *base_key, "train", label)) for label in (-1, 1)]
    )
    y = np.concatenate([-np.ones(N, dtype=int), np.ones(N, dtype=int)])
    moments = class_moments(X, y)
    delta_hat = separation_index(moments[1][0], moments[1][1], moments[-1][0], moments[-1][1], RIDGE_C)
    M = grid["M"]
    X_plus = sample(law, params[1], M, key_rng(seed, *base_key, "frais", 1))
    X_minus = sample(law, params[-1], M, key_rng(seed, *base_key, "frais", -1, NO_SHIFT))
    shifted = {}
    if N == grid["shift_N"] and delta_target == grid["shift_delta"]:
        for kind, size in shift_scenarios(law_name):
            name = f"{kind}_{size}"
            perturbed = perturb_params(law, params[-1], kind, size)
            shifted[name] = sample(law, perturbed, M, key_rng(seed, *base_key, "frais", -1, name))

    rows = []
    for model_name, p, factory in model_factories(grid["ps"]):
        model = factory()
        model.allow_inaccurate = task.get("allow_inaccurate", False)
        common = {"loi": law_name, "d": d, "N": N, "modele": model_name, "repetition": repetition,
                  "delta_cible": delta_target, "delta_vrai": delta_true, "delta_hat": delta_hat}
        try:
            model.fit(X, y)
            fit = {"status": "optimal", "w_norm": float(np.linalg.norm(model.w_))}
            both_slack = False
            if isinstance(model.xi_, dict):
                fit.update(xi_minus=model.xi_[-1], xi_plus=model.xi_[1])
                both_slack = min(model.xi_[-1], model.xi_[1]) >= DEGENERATE_XI
            else:
                fit.update(xi_minus=None, xi_plus=None)
            fit["degenere"] = bool(fit["w_norm"] < DEGENERATE_NORM or both_slack)
        except (RuntimeError, cp.error.SolverError) as error:
            model = None
            fit = {"status": f"non_optimal: {error}", "w_norm": None, "xi_minus": None, "xi_plus": None, "degenere": None}
        metrics = evaluate(model, X_minus, X_plus) if model else dict.fromkeys(("S_minus", "S_plus", "fpr", "recall", "acc_minus", "acc_plus"))
        # Les modèles sans p sont recopiés pour chaque p ; "copie" évite de les recompter.
        for index, target_p in enumerate(grid["ps"] if p is None else (p,)):
            rows.append({**common, "p": target_p, "scenario": NO_SHIFT, "copie": index > 0, **fit, **metrics})
        if model_name in SHIFT_MODELS:
            shift_p = grid["shift_p"]
            if (p is None or p == shift_p):
                for name, X_shift in shifted.items():
                    values = evaluate(model, X_shift, X_plus) if model else metrics
                    rows.append({**common, "p": shift_p, "scenario": name, "copie": True, **fit, **values})
    return {"key": list(base_key), "rows": rows}


def all_tasks(grid, seed, effects):
    """`effects` : {(loi, d, cible): (effect_size, delta_vrai)}. Les cellules non atteignables sont absentes."""
    tasks = []
    for law_name in grid["laws"]:
        for d in grid["dims"]:
            for target in grid["deltas"]:
                if (law_name, d, target) not in effects:
                    continue
                effect, delta_true = effects[(law_name, d, target)]
                for N in grid["Ns"]:
                    for repetition in range(grid["repetitions"]):
                        tasks.append({"grid": grid, "seed": seed, "law": law_name, "d": d, "N": N,
                                      "repetition": repetition, "effect": effect,
                                      "delta_target": target, "delta_true": delta_true})
    return tasks


def read_finished(path, fingerprint):
    """Lit le journal de reprise. Une dernière ligne tronquée par une interruption est ignorée."""
    finished = {}
    if not path.is_file():
        return finished
    lines = path.read_text(encoding="utf-8").split("\n")
    if json.loads(lines[0])["fingerprint"] != fingerprint:
        raise ValueError(f"{path} vient d'une autre grille : le supprimer pour repartir de zéro")
    for line in lines[1:]:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        finished[tuple(record["key"])] = record
    return finished


def run_tasks(keyed_tasks, worker, raw_path, fingerprint, processes=1, max_tasks=None):
    """Exécute les tâches absentes du journal et ajoute chacune dès sa fin. Renvoie toutes les lignes, triées.

    `keyed_tasks` : liste de (clé, tâche). `worker(tâche)` renvoie {"key": clé, "rows": lignes}.
    """
    raw_path = Path(raw_path)
    finished = read_finished(raw_path, fingerprint)
    # Réécrit le journal sans l'éventuelle ligne tronquée.
    lines = [json.dumps({"fingerprint": fingerprint})] + [json.dumps(r) for r in finished.values()]
    raw_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    pending = [task for key, task in keyed_tasks if tuple(key) not in finished]
    if max_tasks is not None:
        pending = pending[:max_tasks]

    with raw_path.open("a", encoding="utf-8") as handle:
        def record(result):
            handle.write(json.dumps(result) + "\n")
            handle.flush()
            finished[tuple(result["key"])] = result

        if processes == 1:
            for task in pending:
                record(worker(task))
        else:
            with ProcessPoolExecutor(max_workers=processes) as pool:
                for future in as_completed([pool.submit(worker, task) for task in pending]):
                    record(future.result())
    return [row for key in sorted(finished, key=str) for row in finished[key].get("rows", [])]


def grid_fingerprint(*payload):
    return hashlib.sha256(json.dumps(list(payload), sort_keys=True).encode("utf-8")).hexdigest()


def run_grid(grid, seed, effects, raw_path, processes=1, max_tasks=None):
    keyed = [
        ((t["law"], t["d"], t["N"], t["repetition"], t["delta_target"]), t) for t in all_tasks(grid, seed, effects)
    ]
    return run_tasks(keyed, run_task, raw_path, grid_fingerprint(grid, seed), processes, max_tasks)


def _interval(values):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return (float("nan"), float("nan"))
    half = student_t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return (float(values.mean() - half), float(values.mean() + half))


def build_table(rows):
    frame = pd.DataFrame(rows)
    keys = ["delta_cible", "loi", "d", "N", "p", "modele", "scenario"]
    table = []
    for values, group in frame.groupby(keys, sort=True):
        ok = group[group["status"] == "optimal"]
        low_minus, high_minus = _interval(ok["S_minus"])
        low_plus, high_plus = _interval(ok["S_plus"])
        cell = dict(zip(keys, values))
        kappa = rule_kappa(cell["modele"], cell["p"])
        delta_true = float(group["delta_vrai"].iloc[0])
        ratio = delta_true / kappa if kappa is not None else float("nan")
        table.append(
            {
                **cell,
                "statut_modele": "provisoire" if cell["modele"] == "ls" else "",
                "delta_vrai": delta_true,
                "delta_hat": float(group["delta_hat"].mean()),
                "kappa": kappa,
                "ratio": ratio,
                "marque": "non faisable ou limite" if ratio < FEASIBLE_RATIO else "",
                "repetitions_optimales": len(ok),
                "ajustements_non_optimaux": int(len(group) - len(ok)),
                "degenere": int(ok["degenere"].astype(bool).sum()),
                "S_minus": float(ok["S_minus"].astype(float).mean()),
                "S_minus_low": low_minus,
                "S_minus_high": high_minus,
                "S_plus": float(ok["S_plus"].astype(float).mean()),
                "S_plus_low": low_plus,
                "S_plus_high": high_plus,
                "bonne_classif_minus": float(ok["acc_minus"].astype(float).mean()),
                "bonne_classif_plus": float(ok["acc_plus"].astype(float).mean()),
                "fpr": float(ok["fpr"].astype(float).mean()),
                "rappel": float(ok["recall"].astype(float).mean()),
                "xi_minus": float(ok["xi_minus"].astype(float).mean()),
                "xi_plus": float(ok["xi_plus"].astype(float).mean()),
                "w_norm": float(ok["w_norm"].astype(float).mean()),
            }
        )
    return pd.DataFrame(table)


def count_fits(rows):
    """Ajustements réels : les copies sont exclues."""
    counts = defaultdict(int)
    for row in rows:
        if not row["copie"]:
            counts["total"] += 1
            counts["non_optimaux"] += row["status"] != "optimal"
    return dict(counts)


def ratio_band(ratio):
    if ratio < 0.9:
        return "< 0,9"
    return "0,9 à 1,1" if ratio < FEASIBLE_RATIO else ">= 1,1"


def verdicts(table):
    """Critères F et V1 à V6, déclarés d'avance. Renvoie un dictionnaire de DataFrames."""
    base = table[table["scenario"] == NO_SHIFT]
    cell = ["delta_cible", "loi", "d", "N", "p"]
    classed = base[base["modele"].isin(("class+gaussian", "class+cantelli"))].copy()
    classed["tranche"] = classed["ratio"].map(ratio_band)
    f_cells = classed[[*cell, "modele", "ratio", "tranche", "degenere", "repetitions_optimales"]]
    f = classed.groupby(["modele", "tranche"], sort=True)[["degenere", "repetitions_optimales"]].sum().reset_index()
    f["part_degeneree"] = f["degenere"] / f["repetitions_optimales"]
    f["critere"] = f["tranche"].map({">= 1,1": "<= 10 %", "< 0,9": ">= 90 %", "0,9 à 1,1": "sans seuil"})
    f["respecte"] = [
        share <= 0.10 if band == ">= 1,1" else share >= 0.90 if band == "< 0,9" else None
        for share, band in zip(f["part_degeneree"], f["tranche"])
    ]

    feasible = classed[classed["ratio"] >= FEASIBLE_RATIO]
    long = []
    for classe in ("S_minus", "S_plus"):
        part = feasible[[*cell, "modele", "ratio", "degenere", classe, f"{classe}_low"]].copy()
        part.columns = [*cell, "modele", "ratio", "degenere", "S", "S_low"]
        part["classe"] = classe
        long.append(part)
    long = pd.concat(long)
    gaussian = long[long["modele"] == "class+gaussian"]
    v1 = gaussian[gaussian["loi"] == "gaussian"].copy()
    v1["seuil"] = v1["p"] - v1["N"].map(lambda N: 0.02 if N == 833 else 0.05)
    v1["respecte"] = v1["S"] >= v1["seuil"]
    v2 = long[(long["modele"] == "class+cantelli") & (long["N"] == 833)].copy()
    v2["respecte"] = (v2["S"] >= v2["p"] - 0.01) & (v2["S_low"] >= v2["p"] - 0.01)
    v3 = gaussian[(gaussian["N"] == 833) & (gaussian["S"] < gaussian["p"] - 0.02)].copy()

    v4 = base[[*cell, "modele", "statut_modele", "ratio", "marque", "bonne_classif_minus", "bonne_classif_plus"]].copy()

    shifted = table[table["scenario"] != NO_SHIFT]
    keys = [*cell, "modele"]
    reference = base.set_index(keys)
    v5 = shifted[[*keys, "scenario", "ratio", "degenere", "S_minus", "bonne_classif_minus", "fpr"]].copy()
    index = pd.MultiIndex.from_frame(v5[keys])
    v5["perte_S_minus"] = reference.loc[index, "S_minus"].to_numpy() - v5["S_minus"]
    v5["perte_bonne_classif_minus"] = reference.loc[index, "bonne_classif_minus"].to_numpy() - v5["bonne_classif_minus"]

    wide = base.pivot_table(index=cell, columns="modele", values=["rappel", "fpr", "ratio"])
    rows = []
    for left, right in (("class+cantelli", "class+gaussian"), ("class+cantelli", "svc"), ("class+gaussian", "svc")):
        if left not in wide["rappel"] or right not in wide["rappel"]:
            continue
        mask = wide["ratio"][left] >= FEASIBLE_RATIO
        if right != "svc":
            mask &= wide["ratio"][right] >= FEASIBLE_RATIO
        rows.append(
            {
                "comparaison": f"{left} moins {right}",
                "cellules": int(mask.sum()),
                "ecart_rappel": float((wide["rappel"][left] - wide["rappel"][right])[mask].mean()),
                "ecart_fpr": float((wide["fpr"][left] - wide["fpr"][right])[mask].mean()),
            }
        )
    v6 = pd.DataFrame(rows)
    return {"f": f, "f_cellules": f_cells, "v1": v1, "v2": v2, "v3": v3, "v4": v4, "v5": v5, "v6": v6}
