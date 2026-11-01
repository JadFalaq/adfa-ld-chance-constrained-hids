"""Étape 2 : features du top 30 % sur le train, matrices creuses de train et de test.

Les traces de test ne servent qu'à remplir les colonnes du train : seules la forme,
la densité et la mémoire de leur matrice sont calculées.
"""
import argparse
import csv
import sys
import time
from collections import Counter
from pathlib import Path

import yaml
from scipy.sparse import save_npz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hids.data import ATTACK_CLASSES, NORMAL_CLASS, list_traces  # noqa: E402
from hids.features import build_matrix  # noqa: E402
from hids.ngrams import count_ngrams, document_frequency, select_features, tie_report  # noqa: E402
from hids.report import write_run_info  # noqa: E402

ATTACK_GROUP = "Attack"
META_COLUMNS = ["trace_id", "classe", "dossier", "split", "label_binaire"]
TIE_FIELDS = [
    "ngrammes_distincts",
    "retenus",
    "frequence_dernier_retenu",
    "ngrammes_meme_frequence",
    "coupes_par_departage",
]


def class_counters(data_root, train, n, grouping):
    counters = {}
    for trace_class in (*ATTACK_CLASSES, NORMAL_CLASS):
        paths = [data_root / p for p in train.loc[train["class"] == trace_class, "path"]]
        counters[trace_class] = count_ngrams(paths, n)
    if grouping == "category":
        return counters, (*ATTACK_CLASSES, NORMAL_CLASS)
    pooled = sum((counters[c] for c in ATTACK_CLASSES), Counter())
    return {ATTACK_GROUP: pooled, NORMAL_CLASS: counters[NORMAL_CLASS]}, (ATTACK_GROUP, NORMAL_CLASS)


def class_supports(data_root, train, n, grouping):
    supports = {}
    for trace_class in (*ATTACK_CLASSES, NORMAL_CLASS):
        paths = [data_root / p for p in train.loc[train["class"] == trace_class, "path"]]
        supports[trace_class] = document_frequency(paths, n)
    if grouping == "category":
        return supports
    # Les traces des familles sont disjointes : les supports s'additionnent.
    pooled = sum((supports[c] for c in ATTACK_CLASSES), Counter())
    return {ATTACK_GROUP: pooled, NORMAL_CLASS: supports[NORMAL_CLASS]}


def write_meta(path, df):
    meta = df.rename(columns={"class": "classe", "folder": "dossier"})
    meta["label_binaire"] = (meta["classe"] != NORMAL_CLASS).astype(int)
    meta[META_COLUMNS].to_csv(path, index=False, lineterminator="\n")


def write_features(path, selected):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["colonne", "ngramme", "classe_origine", "frequence_train"])
        for j, (gram, origin, count) in enumerate(selected, start=1):
            writer.writerow([f"F{j}", " ".join(map(str, gram)), origin, count])


def matrix_stats(matrix):
    return {
        "shape": matrix.shape,
        "density": matrix.nnz / (matrix.shape[0] * matrix.shape[1]),
        "memory_mb": (matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes) / 1024**2,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--n", type=int, nargs="+", default=None)
    parser.add_argument("--grouping", choices=("category", "pooled"), default="category")
    parser.add_argument("--tie-break", choices=("lex", "support"), default="lex")
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()

    start = time.perf_counter()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data_root = config_path.parent / config["data_root"]
    df = list_traces(data_root, split=config["split"])
    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]

    # La variante support n'est évaluée qu'en CV : ses traces de test ne sont pas lues.
    splits = (("train", train), ("test", test)) if args.tie_break == "lex" else (("train", train),)
    out = args.outputs / ("datasets" if args.tie_break == "lex" else "datasets_support")
    if args.grouping != "category":
        out = out / args.grouping
    out.mkdir(parents=True, exist_ok=True)
    for split, traces in splits:
        write_meta(out / f"{split}_meta.csv", traces)

    tie_rows, summary_rows = [], []
    for n in sorted(args.n or config["n_values"]):
        counters, order = class_counters(data_root, train, n, args.grouping)
        supports = class_supports(data_root, train, n, args.grouping) if args.tie_break == "support" else None
        selected = select_features(counters, config["top_frac"], order, supports)
        features = [gram for gram, _, _ in selected]
        write_features(out / f"features_n{n}.tsv", selected)
        for name in order:
            report = tie_report(counters[name], config["top_frac"], supports[name] if supports else None)
            tie_rows.append([n, name, *(report[field] for field in TIE_FIELDS)])
        for split, traces in splits:
            matrix = build_matrix([data_root / p for p in traces["path"]], features, n)
            save_npz(out / f"{split}_n{n}.npz", matrix)
            stats = matrix_stats(matrix)
            summary_rows.append(
                [n, split, len(features), stats["shape"][0], f"{stats['density']:.6f}", f"{stats['memory_mb']:.2f}"]
            )

    with (out / "ties_report.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["n", "classe", *TIE_FIELDS])
        writer.writerows(tie_rows)
    header = ["n", "split", "features", "traces", "densite", "memoire_mo"]
    with (out / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(summary_rows)
    write_run_info(
        out / "run_info.json", config["seed"], time.perf_counter() - start,
        ("numpy", "pandas", "pyyaml", "scipy"),
    )

    print(" | ".join(header))
    for row in summary_rows:
        print(" | ".join(map(str, row)))


if __name__ == "__main__":
    main()
