"""Étape 1 : fréquences des n-grammes par classe, sur les traces d'entraînement uniquement."""
import argparse
import csv
import logging
import sys
import time
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hids.data import ATTACK_CLASSES, NORMAL_CLASS, list_traces  # noqa: E402
from hids.ngrams import count_ngrams, format_counts  # noqa: E402
from hids.report import write_run_info  # noqa: E402

ATTACK_GROUP = "Attack"
SUMMARY_COLUMNS = ["classe", "n", "ngrammes_distincts", "total_occurrences"]


def count_all_classes(data_root, train, n):
    counts = {}
    for trace_class in (*ATTACK_CLASSES, NORMAL_CLASS):
        paths = [data_root / p for p in train.loc[train["class"] == trace_class, "path"]]
        counts[trace_class] = count_ngrams(paths, n)
    counts[ATTACK_GROUP] = sum((counts[c] for c in ATTACK_CLASSES), Counter())
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--n", type=int, nargs="+", default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    start = time.perf_counter()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data_root = config_path.parent / config["data_root"]
    df = list_traces(data_root, split=config["split"])
    train = df[df["split"] == "train"]

    out = ROOT / "outputs" / "ngrams"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in sorted(args.n or config["n_values"]):
        counts = count_all_classes(data_root, train, n)
        for trace_class in (*ATTACK_CLASSES, ATTACK_GROUP, NORMAL_CLASS):
            counter = counts[trace_class]
            lines = format_counts(counter)
            (out / f"counts_train_n{n}_{trace_class}.txt").write_text(
                "".join(line + "\n" for line in lines), encoding="utf-8", newline="\n"
            )
            rows.append([trace_class, n, len(counter), sum(counter.values())])

    with (out / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(SUMMARY_COLUMNS)
        writer.writerows(rows)
    write_run_info(
        out / "run_info.json", config["seed"], time.perf_counter() - start, ("pandas", "pyyaml")
    )

    print(f"{len(train)} traces d'entraînement, {len(rows)} fichiers de comptes -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
