"""Étape 7a : groupes canoniques des validations croisées, sur le train seulement."""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import yaml
from scipy.sparse import load_npz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hids.data import NORMAL_CLASS  # noqa: E402
from hids.diagnostics import canonical_groups  # noqa: E402
from hids.report import write_run_info  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()

    start = time.perf_counter()
    config = yaml.safe_load(args.config.resolve().read_text(encoding="utf-8"))
    meta = pd.read_csv(args.outputs / "datasets" / "train_meta.csv")
    X = load_npz(args.outputs / "datasets" / "train_n3.npz")
    table = meta[["trace_id", "classe"]].assign(groupe=canonical_groups(meta, X))
    out = args.outputs / "representation"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "groups.csv", index=False, lineterminator="\n")
    write_run_info(out / "run_info_groups.json", config["seed"], time.perf_counter() - start, ("pandas", "pyyaml", "scipy"))
    normal = table[table["classe"] == NORMAL_CLASS]["groupe"]
    attack = table[table["classe"] != NORMAL_CLASS]["groupe"]
    print(f"Groupes Normal : {normal.nunique()} (plus grand : {normal.value_counts().max()}), groupes Attack : {attack.nunique()}")


if __name__ == "__main__":
    main()
