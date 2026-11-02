"""Partie F : mesure du décalage sur la moitié d'exploration. Un seul accès, sauvegardé pour toute relance."""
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
import yaml  # noqa: E402
from scipy.sparse import load_npz, save_npz  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hids import seal  # noqa: E402
from hids.evaluate import measure_shift  # noqa: E402
from hids.models import ChanceConstrainedClassifier as Model  # noqa: E402
from hids.montecarlo import key_rng  # noqa: E402
from hids.report import write_run_info  # noqa: E402
from hids.representation_cv import _load, outer_folds  # noqa: E402
from hids.pipeline import fit_preprocessor  # noqa: E402
from hids.training import load_frozen, model_label, sha256_file  # noqa: E402

TARGET = ("class_cal", 0.9, "gaussian")


def open_once(outputs, data_root, n, columns):
    """Ouvre la moitié d'exploration une seule fois. Une relance relit la sauvegarde, sans nouvel accès."""
    folder = outputs / "exploration"
    matrix_path, meta_path = folder / "exploration_X.npz", folder / "exploration_meta.csv"
    if matrix_path.is_file() and meta_path.is_file():
        return load_npz(matrix_path), pd.read_csv(meta_path)
    if seal.previous_accesses(n, "exploration", outputs=outputs):
        raise SystemExit("Accès exploration déjà consigné, sauvegarde absente : arrêt, pas de second accès.")
    X, meta = seal.load_test(n, "exploration", outputs=outputs, data_root=data_root, columns=columns)
    folder.mkdir(parents=True, exist_ok=True)
    save_npz(matrix_path, X)
    meta.to_csv(meta_path, index=False, lineterminator="\n")
    return X, meta


def oof_normal_scores(outputs, seed, choice, config):
    meta, y, groups, X, totals = _load(str(outputs), choice["n"])
    scores = []
    for fold, (train, val) in enumerate(outer_folds(meta, groups, seed)):
        pre = fit_preprocessor(X[train], (y[train] == 1).astype(int), totals[train], choice["K"], choice["transformation"],
                               choice["standardisation"], choice["support_min"], seed)
        model = Model("class_cal", C=config["C"], p=0.9, kappa_rule="gaussian", ridge_c=config["ridge_c"], fit_fraction=0.5,
                      seed=int(key_rng(seed, "exploration_oof", fold).integers(2**31)))
        model.fit(pre.transform(X[train], totals[train]), y[train], groups=groups[train])
        if not model.degenere_:
            scores.append(model.decision_function(pre.transform(X[val], totals[val]))[y[val] == -1])
    return np.concatenate(scores) if scores else np.array([]), len(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()

    start = time.perf_counter()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed = config["seed"]
    data_root = config_path.parent / config["data_root"]
    choice = json.loads((args.outputs / "representation_cv" / "shortlist.json").read_text(encoding="utf-8"))
    if choice["n"] is not None:
        raise SystemExit("Cette partie suppose l'unigramme gelé, voir shortlist.json")
    models_dir = args.outputs / "models"
    manifest_path = models_dir / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    row = next(r for r in manifest if r["modele"] == model_label(TARGET))
    frozen = load_frozen(models_dir, row)
    alphabet = json.loads((args.outputs / "representation_cv" / "alphabet.json").read_text(encoding="utf-8"))

    X, meta = open_once(args.outputs, data_root, 1, alphabet)
    if (meta["classe"] != "Normal").any():
        raise AssertionError("La moitié d'exploration ne doit contenir que des normales")
    split = json.loads((args.outputs / seal.SPLIT_FILE).read_text(encoding="utf-8"))
    if set(meta["trace_id"]) != set(split["exploration"]):
        raise AssertionError("Les traces lues ne sont pas exactement la moitié d'exploration")

    if row["statut"] == "ABSTENTION":
        raise SystemExit("Modèle gelé en abstention : pas de projection calibrée à comparer.")
    Z = frozen["preprocessor"].transform(X, meta["longueur"].to_numpy())
    z = frozen["model"].decision_function(Z)
    reference, usable_folds = oof_normal_scores(args.outputs, seed, choice, frozen["config"])
    shift = measure_shift(reference, z)
    kappa = frozen["model"].kappa
    kappa_prime = kappa + max(0.0, shift["decalage_sigma"])
    S_frozen = float(np.mean(-z >= 1))
    S_reference = float(np.mean(-reference >= 1))

    meta_train, y, groups, X_train, totals = _load(str(args.outputs), choice["n"])
    fit_seed = int(key_rng(seed, "final", model_label(TARGET)).integers(2**31))
    buffer_model = Model("class_cal", C=frozen["config"]["C"], kappa=kappa_prime, ridge_c=frozen["config"]["ridge_c"], fit_fraction=0.5, seed=fit_seed)
    buffer_model.fit(frozen["preprocessor"].transform(X_train, totals), y, groups=groups)
    status = "ABSTENTION" if buffer_model.degenere_ else "OK"
    S_buffer = None if buffer_model.degenere_ else float(np.mean(-buffer_model.decision_function(Z) >= 1))

    payload = {"key": ("class_cal_tampon", 0.9, "gaussian"), "preprocessor": frozen["preprocessor"], "model": buffer_model,
               "threshold": None, "config": frozen["config"], "kappa_prime": kappa_prime}
    path = models_dir / "class_cal_tampon_p0.9_gaussian.pkl"
    import pickle

    path.write_bytes(pickle.dumps(payload, protocol=4))
    name = "class_cal_tampon|p=0.9|gaussian"
    manifest = [entry for entry in manifest if entry["modele"] != name]
    manifest.append({"modele": name, "fichier": path.name, "sha256": sha256_file(path), "configuration": {**frozen["config"], "kappa": kappa_prime},
                     "p": 0.9, "regle": "gaussian", "statut": status, "etiquette": "informé par l'exploration"})
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "traces_exploration": len(meta), "appels_hors_alphabet": int(meta["hors_alphabet"].sum()),
        "traces_avec_appel_hors_alphabet": int((meta["hors_alphabet"] > 0).sum()),
        "plis_oof_utilises": usable_folds, **shift, "kappa": kappa, "kappa_prime": kappa_prime, "delta_ho_tampon": buffer_model.delta_ho_,
        "S_normal_oof_train": S_reference, "S_normal_exploration_descriptive": S_frozen,
        "statut_tampon": status, "S_normal_tampon_descriptive_ajustee_sur_ces_donnees": S_buffer,
    }
    out = args.outputs / "exploration"
    (out / "verdict.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    write_run_info(out / "run_info.json", seed, time.perf_counter() - start, ("clarabel", "cvxpy", "numpy", "pandas", "pyyaml", "scipy"))
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
