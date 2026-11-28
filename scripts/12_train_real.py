"""Partie E : CV imbriquée, baselines, leave-one-family-out, gel des modèles. Train seulement."""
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hids.data import ATTACK_CLASSES  # noqa: E402
from hids.evaluate import binary_rates, cluster_bootstrap_rate  # noqa: E402
from hids.montecarlo import grid_fingerprint, key_rng, run_tasks  # noqa: E402
from hids.report import write_run_info  # noqa: E402
from hids.representation_cv import _load  # noqa: E402
from hids.training import (  # noqa: E402
    TARGET_FPR, freeze_model, model_keys, model_label, recall_at_threshold, run_lofo_task, run_outer_task, threshold_at_fpr,
)

N_BOOT = 2000
SMOKE_KEYS = [("class_cal", 0.9, "gaussian"), ("ls", 0.9, "gaussian"), ("svc", None, None), ("stide", None, None)]
LOFO_KEYS = [("class_cal", 0.9, "gaussian"), ("svc", None, None), ("rf", None, None)]


def run_worker(task):
    return run_lofo_task(task) if "family" in task else run_outer_task(task)


def group_interval(values, groups, label, seed):
    return cluster_bootstrap_rate(values, groups, np.zeros(len(values)), N_BOOT, int(key_rng(seed, *label).integers(2**31)))


def summarise(records, y, groups, seed):
    rows = []
    by_model = {}
    for record in records:
        by_model.setdefault(record["model"], []).append(record)
    for name, parts in sorted(by_model.items()):
        parts = sorted(parts, key=lambda part: part["pli"])
        usable = [part for part in parts if not part["abstention"]]
        row = {"modele": name, "abstention": 1 - len(usable) / len(parts), "plis": len(parts),
               "n_configs": parts[0]["n_configs"], "temps_s": sum(part["duree_s"] for part in parts)}
        if usable:
            val = np.concatenate([part["val"] for part in usable])
            scores = np.concatenate([part["scores"] for part in usable])
            labels, grouped = y[val], groups[val]
            attack, normal = labels == 1, labels == -1
            # Vue ROC : seuil lu sur le train de chaque pli.
            detected = np.concatenate([np.asarray(part["scores"]) > part["threshold"] for part in usable])
            row["rappel_fpr1"] = float(detected[attack].mean())
            row["fpr_au_seuil_train"] = float(detected[normal].mean())
            row["rappel_fpr1_low"], row["rappel_fpr1_high"] = group_interval(detected[attack], grouped[attack], (name, "rappel"), seed)
            row["fpr_seuil_train_low"], row["fpr_seuil_train_high"] = group_interval(detected[normal], grouped[normal], (name, "fpr"), seed)
            # Vue seuil par défaut, sauf STIDE, sans seuil par défaut.
            if not name.startswith("stide"):
                cut = 0.5 if name.startswith("rf") else 0.0
                rates = binary_rates(np.where(attack, "A", "Normal"), np.where(scores >= cut, "A", "Normal"))
                row["dr_defaut"], row["fpr_defaut"] = rates["dr"], rates["fpr"]
            # Vue garantie : conditionnelle à la non-abstention, avec l'abstention à côté.
            if usable[0]["satisfied"] is not None:
                satisfied = np.concatenate([part["satisfied"] for part in usable]).astype(bool)
                for mask, suffix in ((attack, "attack"), (normal, "normal")):
                    row[f"S_{suffix}"] = float(satisfied[mask].mean())
                    row[f"S_{suffix}_low"], row[f"S_{suffix}_high"] = group_interval(satisfied[mask], grouped[mask], (name, "S", suffix), seed)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--processes", type=int, default=1)
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--results-dir", type=Path, default=None, help="dossier des résultats, par défaut outputs/results")
    parser.add_argument("--no-freeze", action="store_true", help="n'écrit aucun modèle gelé")
    args = parser.parse_args()

    start = time.perf_counter()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed = config["seed"]
    name = "shortlist_smoke.json" if args.smoke else "shortlist.json"
    choice = json.loads((args.outputs / "representation_cv" / name).read_text(encoding="utf-8"))
    results = args.results_dir or args.outputs / "results"
    models_dir = args.outputs / "models"
    results.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    keys = SMOKE_KEYS if args.smoke else model_keys()
    common = {"folder": str(args.outputs), "config_path": str(config_path), "seed": seed, "choice": choice}
    keyed = []
    for key in keys:
        for fold in range(5):
            label = ["externe", model_label(key), str(fold)]
            keyed.append((label, {**common, "model": list(key), "fold": fold, "key": label}))
    for key in [k for k in LOFO_KEYS if k in keys]:
        for family in ATTACK_CLASSES:
            for fold in range(5):
                label = ["lofo", model_label(key), family, str(fold)]
                keyed.append((label, {**common, "model": list(key), "fold": fold, "family": family, "key": label}))
    raw = results / ("raw_smoke.jsonl" if args.smoke else "raw.jsonl")
    fingerprint = grid_fingerprint([model_label(key) for key in keys], choice, seed)
    run_tasks(keyed, run_worker, raw, fingerprint, args.processes, args.max_tasks)
    records = [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines()[1:]]
    if len(records) < len(keyed):
        print("Interrompu volontairement : relancer pour reprendre.")
        return
    records.sort(key=lambda record: str(record["key"]))
    outer = [record for record in records if record["key"][0] == "externe"]
    lofo = [record for record in records if record["key"][0] == "lofo"]

    meta, y, groups, X, totals = _load(str(args.outputs), choice["n"])
    summary = summarise(outer, y, groups, seed)
    suffix = "_smoke" if args.smoke else ""
    summary.to_csv(results / f"oof_summary{suffix}.csv", index=False, lineterminator="\n")

    lofo_rows = []
    for (model, family), parts in pd.DataFrame(lofo).groupby(["model", "famille"], sort=True) if lofo else []:
        usable = parts[~parts["abstention"].astype(bool)]
        row = {"modele": model, "famille": family, "abstention": 1 - len(usable) / len(parts)}
        if len(usable):
            normal = np.concatenate(usable["scores_normales"].tolist())
            threshold = threshold_at_fpr(normal, TARGET_FPR)
            row["rappel"] = float(np.mean([recall_at_threshold(scores, threshold) for scores in usable["scores_famille"]]))
        lofo_rows.append(row)
    pd.DataFrame(lofo_rows).to_csv(results / f"lofo{suffix}.csv", index=False, lineterminator="\n")

    if args.no_freeze:
        write_run_info(results / "run_info.json", seed, time.perf_counter() - start, ("clarabel", "cvxpy", "numpy", "pandas", "pyyaml", "scikit-learn", "scipy"))
        print(summary.round(3).to_string(index=False))
        print(pd.DataFrame(lofo_rows).round(3).to_string(index=False))
        return
    manifest = [
        freeze_model(key, X, y, groups, totals, meta, choice, seed, models_dir, config_path=str(config_path), folder=str(args.outputs))
        for key in keys
    ]
    (models_dir / f"MANIFEST{suffix}.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    write_run_info(results / "run_info.json", seed, time.perf_counter() - start, ("clarabel", "cvxpy", "numpy", "pandas", "pyyaml", "scikit-learn", "scipy"))
    print(summary.round(3).to_string(index=False))
    print(pd.DataFrame(lofo_rows).round(3).to_string(index=False))
    print(pd.DataFrame(manifest)[["modele", "statut", "configuration"]].to_string(index=False))


if __name__ == "__main__":
    main()
