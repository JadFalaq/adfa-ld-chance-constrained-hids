"""Étape 7a : split D11 des normales de validation. Seuls les noms de fichiers sont listés."""
import argparse
import json
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hids.data import NORMAL_CLASS, list_traces  # noqa: E402
from hids.report import write_run_info  # noqa: E402
from hids.seal import SPLIT_FILE, split_validation_normals  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()

    start = time.perf_counter()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    df = list_traces(config_path.parent / config["data_root"], split=config["split"])
    ids = df.loc[(df["split"] == "test") & (df["class"] == NORMAL_CLASS), "trace_id"].tolist()
    split = split_validation_normals(ids, config["d11_split_seed"], config["d11_exploration_size"], config["d11_sealed_size"])
    path = args.outputs / SPLIT_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=1), encoding="utf-8")
    write_run_info(path.parent / "run_info.json", config["seed"], time.perf_counter() - start, ("pyyaml", "numpy"))
    print(f"{len(split['exploration'])} exploration, {len(split['sealed'])} scellées -> {path.relative_to(args.outputs)}")


if __name__ == "__main__":
    main()
