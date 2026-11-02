"""Partie J : assemble les tables et figures, écrit l'index et traceability.json."""
import argparse
import json
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hids.report import assemble_report, traceability, write_run_info  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--index", type=Path, default=ROOT / "docs" / "RESULTATS_INDEX.md")
    args = parser.parse_args()

    start = time.perf_counter()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assemble_report(args.outputs, args.index)
    trace = traceability(config_path.parent, args.outputs, config, config_path.parent / config["data_root"], ROOT / "requirements.txt")
    target = args.outputs / "report"
    (target / "traceability.json").write_text(json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8")
    write_run_info(target / "run_info.json", config["seed"], time.perf_counter() - start, ("pandas", "pyyaml"))
    print(f"Rapport -> {target}")


if __name__ == "__main__":
    main()
