"""Partie E : CV imbriquée groupée à budgets égaux, vues hors échantillon, gel des modèles."""
import hashlib
import pickle
import time
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold

from hids.baselines import stide_database, stide_score
from hids.data import list_traces
from hids.models import ChanceConstrainedClassifier as Model
from hids.montecarlo import key_rng
from hids.ngrams import read_tokens
from hids.pipeline import fit_preprocessor
from hids.representation_cv import _load, outer_folds

GRID_SIZE = 9
TARGET_FPR = 0.01
INNER_FOLDS = 3
CHANCE_GRID = [{"C": C, "ridge_c": ridge} for C, ridge in product((1.0, 10.0, 100.0), (1e-3, 1e-2, 1e-1))]
LS_GRID = [{"gamma": gamma, "ridge_c": ridge} for gamma, ridge in product((0.01, 0.1, 1.0), (1e-3, 1e-2, 1e-1))]
SVC_GRID = [{"C": 10.0**power} for power in range(-3, 6)]
RF_GRID = [{"max_depth": depth, "max_features": features} for depth, features in product((None, 10, 20), ("sqrt", "log2", 0.3))]
STIDE_GRID = [{"seuil": "fpr_1_pct"}]


def model_keys():
    keys = [("class_cal", p, rule) for p in (0.8, 0.9, 0.95) for rule in ("gaussian", "cantelli")]
    keys += [("class", p, rule) for p in (0.8, 0.9, 0.95) for rule in ("gaussian", "cantelli")]
    keys += [("hybrid", 0.9, "gaussian"), ("ls", 0.9, "gaussian"), ("svc", None, None), ("rf", None, None), ("stide", None, None)]
    return keys


def grid_for(name):
    if name in ("class_cal", "class", "hybrid"):
        return CHANCE_GRID
    return {"ls": LS_GRID, "svc": SVC_GRID, "rf": RF_GRID, "stide": STIDE_GRID}[name]


def model_label(key):
    name, p, rule = key
    return name if p is None else f"{name}|p={p}|{rule}"


def make_estimator(key, config, seed):
    name, p, rule = key
    if name == "svc":
        return Model("svc", C=config["C"])
    if name == "ls":
        return Model("ls", gamma=config["gamma"], ridge_c=config["ridge_c"])
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=1, **config)
    kwargs = {"C": config["C"], "ridge_c": config["ridge_c"], "p": p, "kappa_rule": rule}
    if name == "class_cal":
        kwargs.update(fit_fraction=0.5, seed=seed)
    return Model(name, **kwargs)


def fit_candidate(key, config, X, y, groups, totals, choice, seed):
    """Prétraitement et modèle ajustés sur ces seules données. Renvoie (prétraitement, modèle) ; modèle None si échec."""
    preprocessor = fit_preprocessor(X, (y == 1).astype(int), totals, choice["K"], choice["transformation"],
                                    choice["standardisation"], choice["support_min"], seed)
    model = make_estimator(key, config, seed)
    Z = preprocessor.transform(X, totals)
    try:
        if key[0] == "class_cal":
            model.fit(Z, y, groups=groups)
        else:
            model.fit(Z, y)
    except (RuntimeError, ValueError):
        return preprocessor, None
    return preprocessor, model


def is_abstaining(model):
    """Abstention : modèle de chance dégénéré, ou ajustement échoué."""
    if model is None:
        return True
    if isinstance(model, RandomForestClassifier):
        return False
    if model.mode == "class_cal":
        return bool(model.degenere_)
    return model.mode in ("class", "hybrid") and bool(np.linalg.norm(model.w_) < 1e-6)


def score(preprocessor, model, X, totals):
    Z = preprocessor.transform(X, totals)
    if isinstance(model, RandomForestClassifier):
        return model.predict_proba(Z)[:, list(model.classes_).index(1)]
    return model.decision_function(Z)


def threshold_at_fpr(normal_scores, target=TARGET_FPR):
    """Plus petit seuil tel que la fraction des normales strictement au-dessus ne dépasse pas la cible."""
    return float(np.quantile(np.asarray(normal_scores), 1 - target, method="higher"))


def score_unit(preprocessor, model, X_train, totals_train, y_train):
    """Unité d'échelle d'un modèle : médiane et MAD (× 1,4826) de ses scores sur ses normales d'entraînement.

    Un seuil lu sur d'autres modèles n'est transférable qu'exprimé dans cette unité : class_cal divise w par une marge
    calibrée qui varie d'un ajustement à l'autre. RandomForest renvoie des probabilités, déjà comparables, et ses scores
    d'entraînement sont surajustés : son unité reste (0, 1).
    """
    if isinstance(model, RandomForestClassifier):
        return 0.0, 1.0
    values = score(preprocessor, model, X_train[y_train == -1], totals_train[y_train == -1])
    center = float(np.median(values))
    spread = 1.4826 * float(np.median(np.abs(values - center)))
    if spread <= 0:
        spread = float(values.std())
    return center, spread if spread > 0 else 1.0


def recall_at_threshold(attack_scores, threshold):
    return float(np.mean(np.asarray(attack_scores) > threshold))


def inner_splits(meta_classes, groups, seed):
    splitter = StratifiedGroupKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(meta_classes)), meta_classes, groups))


def nested_splits(meta, groups, seed):
    """Renvoie [(T, V, [(T_i, V_i), ...])], indices des plis internes rapportés à l'ensemble complet."""
    result = []
    classes = meta["classe"].to_numpy()
    for fold, (train, val) in enumerate(outer_folds(meta, groups, seed)):
        inner = [(train[a], train[b]) for a, b in inner_splits(classes[train], groups[train], seed + fold + 1)]
        result.append((train, val, inner))
    return result


def _inner_evaluation(key, config, X, y, groups, totals, inner, choice, seed):
    """Rappel interne et seuil, exprimé dans l'unité de chaque modèle interne (voir score_unit)."""
    normal, attack = [], []
    for fit_rows, held in inner:
        preprocessor, model = fit_candidate(key, config, X[fit_rows], y[fit_rows], groups[fit_rows], totals[fit_rows], choice, seed)
        if is_abstaining(model):
            continue
        center, spread = score_unit(preprocessor, model, X[fit_rows], totals[fit_rows], y[fit_rows])
        values = (score(preprocessor, model, X[held], totals[held]) - center) / spread
        normal.append(values[y[held] == -1])
        attack.append(values[y[held] == 1])
    if not normal:
        return 0.0, None
    normal, attack = np.concatenate(normal), np.concatenate(attack)
    threshold = threshold_at_fpr(normal)
    return recall_at_threshold(attack, threshold), threshold


def select_config(key, X, y, groups, totals, inner, choice, seed):
    """Critère commun : rappel à FPR <= 1 %, seuil lu sur les normales internes hors pli. Égalité : première config."""
    grid = grid_for(key[0])
    if key[0] != "stide" and len(grid) != GRID_SIZE:
        raise AssertionError(f"Grille de {len(grid)} configurations pour {key[0]}, {GRID_SIZE} attendues")
    best = (-1.0, None, None)
    for config in grid:
        recall, threshold = _inner_evaluation(key, config, X, y, groups, totals, inner, choice, seed)
        if recall > best[0]:
            best = (recall, config, threshold)
    return best[1], best[2], best[0], len(grid)


@lru_cache(maxsize=2)
def _traces(folder, config_path):
    import yaml

    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    root = Path(config_path).parent / config["data_root"]
    frame = list_traces(root, split=config["split"])
    train = frame[frame["split"] == "train"]
    return tuple(tuple(read_tokens(root / path)) for path in train["path"])


def run_stide_outer(traces, y, train, val, inner):
    """STIDE : pas d'hyperparamètre appris, base des fenêtres normales de T, seuil sur les normales internes hors pli."""
    held_scores = []
    for fit_rows, held in inner:
        database = stide_database([traces[i] for i in fit_rows if y[i] == -1])
        held_scores += [stide_score(traces[i], database) for i in held if y[i] == -1]
    threshold = threshold_at_fpr(held_scores)
    database = stide_database([traces[i] for i in train if y[i] == -1])
    return np.array([stide_score(traces[i], database) for i in val]), threshold


def run_outer_task(task):
    """Une combinaison (modèle, pli externe). Renvoie les scores hors échantillon par trace."""
    key, fold, seed = tuple(task["model"]), task["fold"], task["seed"]
    choice = task["choice"]
    meta, y, groups, X, totals = _load(task["folder"], choice["n"])
    train, val, inner = nested_splits(meta, groups, seed)[fold]
    ids = meta["trace_id"].to_numpy()
    if set(ids[val]) & set(ids[train]) or any(set(ids[val]) & (set(ids[a]) | set(ids[b])) for a, b in inner):
        raise AssertionError("Fuite : une trace du pli externe sert à l'entraînement ou à la sélection")
    start = time.perf_counter()
    result = {"key": task["key"], "model": model_label(key), "pli": fold, "val": val.tolist(), "n_configs": len(grid_for(key[0]))}
    fit_seed = int(key_rng(seed, "externe", model_label(key), fold).integers(2**31))
    if key[0] == "stide":
        values, threshold = run_stide_outer(_traces(task["folder"], task["config_path"]), y, train, val, inner)
        result.update(config={}, threshold=threshold, abstention=False, scores=values.tolist(), satisfied=None, inner_recall=None)
    else:
        config, unit_threshold, recall, _ = select_config(key, X, y, groups, totals, inner, choice, fit_seed)
        result.update(config=config, inner_recall=recall, seuil_unite=unit_threshold)
        preprocessor, model = fit_candidate(key, config or grid_for(key[0])[0], X[train], y[train], groups[train], totals[train], choice, fit_seed)
        abstaining = is_abstaining(model)
        threshold = None
        if not abstaining and unit_threshold is not None:
            center, spread = score_unit(preprocessor, model, X[train], totals[train], y[train])
            threshold = center + unit_threshold * spread
        result.update(abstention=abstaining, threshold=threshold)
        if abstaining:
            result.update(scores=None, satisfied=None)
        else:
            values = score(preprocessor, model, X[val], totals[val])
            result["scores"] = values.tolist()
            if isinstance(model, RandomForestClassifier):
                result["satisfied"] = None
            else:
                slack = model.xi_ if key[0] in ("class", "hybrid", "class_cal") else {1: 0.0, -1: 0.0}
                result["satisfied"] = [bool(label * value >= 1 - slack[int(label)]) for label, value in zip(y[val], values)]
    result["duree_s"] = time.perf_counter() - start
    return result


def run_lofo_task(task):
    """Entraîne sur 5 familles et les normales hors du pli ; évalue la 6e famille. Hyperparamètres fixes."""
    key, fold, family, seed, choice = tuple(task["model"]), task["fold"], task["family"], task["seed"], task["choice"]
    meta, y, groups, X, totals = _load(task["folder"], choice["n"])
    classes = meta["classe"].to_numpy()
    train, val = outer_folds(meta, groups, seed)[fold]
    held_normals = val[y[val] == -1]
    fit_rows = np.array([i for i in np.concatenate([train, val]) if classes[i] != family and not (y[i] == -1 and i in set(held_normals.tolist()))])
    fit_rows.sort()
    if family in set(classes[fit_rows].tolist()) or set(held_normals.tolist()) & set(fit_rows.tolist()):
        raise AssertionError("LOFO : la famille testée ou une normale hors pli est dans l'entraînement")
    config = {"svc": {"C": choice["C"]}, "rf": RF_GRID[0]}.get(key[0], {"C": choice["C"], "ridge_c": choice["ridge_c"]})
    fit_seed = int(key_rng(seed, "lofo", model_label(key), family, fold).integers(2**31))
    preprocessor, model = fit_candidate(key, config, X[fit_rows], y[fit_rows], groups[fit_rows], totals[fit_rows], choice, fit_seed)
    result = {"key": task["key"], "model": model_label(key), "famille": family, "pli": fold, "abstention": is_abstaining(model)}
    if not result["abstention"]:
        family_rows = np.flatnonzero(classes == family)
        result["scores_normales"] = score(preprocessor, model, X[held_normals], totals[held_normals]).tolist()
        result["scores_famille"] = score(preprocessor, model, X[family_rows], totals[family_rows]).tolist()
    return result


def freeze_model(key, X, y, groups, totals, meta, choice, seed, out, config_path=None, folder=None):
    """Modèle final sur tout le train, configuration choisie par CV interne sur tout le train. Renvoie la ligne du manifeste."""
    label = model_label(key).replace("|", "_").replace("=", "")
    fit_seed = int(key_rng(seed, "final", model_label(key)).integers(2**31))
    inner = [(a, b) for a, b in inner_splits(meta["classe"].to_numpy(), groups, seed)]
    if key[0] == "stide":
        traces = _traces(folder, config_path)
        held = []
        for fit_rows, held_rows in inner:
            database = stide_database([traces[i] for i in fit_rows if y[i] == -1])
            held += [stide_score(traces[i], database) for i in held_rows if y[i] == -1]
        payload = {"key": key, "database": stide_database([traces[i] for i in range(len(y)) if y[i] == -1]), "threshold": threshold_at_fpr(held), "config": {}}
        status = "OK"
    else:
        config, unit_threshold, _, _ = select_config(key, X, y, groups, totals, inner, choice, fit_seed)
        preprocessor, model = fit_candidate(key, config or grid_for(key[0])[0], X, y, groups, totals, choice, fit_seed)
        status = "ABSTENTION" if is_abstaining(model) else "OK"
        threshold = None
        if status == "OK" and unit_threshold is not None:
            center, spread = score_unit(preprocessor, model, X, totals, y)
            threshold = center + unit_threshold * spread
        payload = {"key": key, "preprocessor": preprocessor, "model": model, "threshold": threshold, "config": config}
    path = Path(out) / f"{label}.pkl"
    path.write_bytes(pickle.dumps(payload, protocol=4))
    return {
        "modele": model_label(key), "fichier": path.name, "sha256": sha256_file(path), "configuration": payload["config"],
        "p": key[1], "regle": key[2], "statut": status,
    }


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_frozen(folder, row):
    """Recharge un modèle gelé après contrôle de son SHA-256."""
    path = Path(folder) / row["fichier"]
    if sha256_file(path) != row["sha256"]:
        raise ValueError(f"SHA-256 différent pour {path.name}")
    return pickle.loads(path.read_bytes())
