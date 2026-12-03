"""Métriques complémentaires, sur des sorties DÉJÀ produites. Le test scellé et son cache ne sont jamais lus.

PR-AUC par famille d'attaque, à partir des scores hors pli de la CV imbriquée (train, seuil corrigé,
outputs/results_v2/raw.jsonl). Les scores par trace du test scellé n'ont pas été enregistrés à l'étape 13 :
une PR-AUC scellée exigerait de relire le scellé, ce qui n'est pas fait.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hids.data import ATTACK_CLASSES  # noqa: E402
from hids.evaluate import fold_average_precision  # noqa: E402
from hids.montecarlo import key_rng  # noqa: E402
from hids.report import write_run_info  # noqa: E402

N_BOOT = 2000
STATUS = "train, CV imbriquée hors pli (seuil corrigé)"


def load_outer(path):
    records = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()[1:]]
    return [r for r in records if r["key"][0] == "externe"]


def pr_auc_by_family(records, meta, groups, seed, n_boot=N_BOOT):
    classes = meta["classe"].to_numpy()
    rows = []
    by_model = {}
    for record in records:
        by_model.setdefault(record["model"], []).append(record)
    for model, parts in sorted(by_model.items()):
        usable = [p for p in sorted(parts, key=lambda p: p["pli"]) if not p["abstention"] and p["scores"] is not None]
        for family in ("toutes", *ATTACK_CLASSES):
            folds = []
            for part in usable:
                val = np.asarray(part["val"])
                scores = np.asarray(part["scores"], dtype=float)
                keep = (classes[val] == "Normal") | ((classes[val] == family) if family != "toutes" else (classes[val] != "Normal"))
                positive = classes[val][keep] != "Normal"
                if positive.any() and (~positive).any():
                    folds.append((scores[keep], positive, groups[val][keep]))
            row = {"modele": model, "famille": family, "plis_utilises": len(folds), "plis_total": len(parts), "statut": STATUS}
            if folds:
                rng = key_rng(seed, "pr_auc", model, family)
                row["pr_auc"], (row["ic_low"], row["ic_high"]) = fold_average_precision(folds, rng, n_boot)
                row["prevalence_moyenne"] = float(np.mean([f[1].mean() for f in folds]))
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    args = parser.parse_args()

    start = time.perf_counter()
    config = yaml.safe_load(args.config.resolve().read_text(encoding="utf-8"))
    seed = config["seed"]
    meta = pd.read_csv(args.outputs / "datasets" / "train_meta.csv")
    groups = pd.read_csv(args.outputs / "representation" / "groups.csv")
    if groups["trace_id"].tolist() != meta["trace_id"].tolist():
        raise AssertionError("groups.csv n'est pas aligné avec train_meta.csv")
    records = load_outer(args.outputs / "results_v2" / "raw.jsonl")
    out = args.outputs / "extra_metrics"
    out.mkdir(parents=True, exist_ok=True)
    table = pr_auc_by_family(records, meta, groups["groupe"].to_numpy(), seed, args.n_boot)
    table.to_csv(out / "pr_auc_par_famille.csv", index=False, lineterminator="\n")
    write_run_info(out / "run_info.json", seed, time.perf_counter() - start, ("numpy", "pandas", "pyyaml", "scikit-learn"))
    wide = table.pivot_table(index="modele", columns="famille", values="pr_auc")
    print(wide.round(3).to_string())


if __name__ == "__main__":
    main()
