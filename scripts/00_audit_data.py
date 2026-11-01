"""Étape 0 : audit des données. Le contenu des traces de test n'est jamais lu."""
import argparse
import json
import platform
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hids.data import ATTACK_CLASSES, TEST_DIR, TRAIN_DIR, list_traces  # noqa: E402

EXPECTED_NORMAL_TRAIN = 833
EXPECTED_NORMAL_TEST = 4372
EXPECTED_FOLDERS = 10
MIN_CALLS = 7


def counts(series):
    return {str(key): int(value) for key, value in series.value_counts().sort_index().items()}


def length_stats(lengths):
    return {
        "min": int(np.min(lengths)),
        "median": float(np.median(lengths)),
        "max": int(np.max(lengths)),
    }


def audit_train(root, train):
    lengths = {}
    alphabet = set()
    for trace_id, path in zip(train["trace_id"], train["path"]):
        calls = [int(token) for token in (root / path).read_text().split()]
        lengths[trace_id] = len(calls)
        alphabet.update(calls)

    per_class = {}
    for trace_class, group in train.groupby("class", sort=True):
        per_class[trace_class] = length_stats([lengths[t] for t in group["trace_id"]])

    return {
        "length": length_stats(list(lengths.values())),
        "length_by_class": per_class,
        f"traces_under_{MIN_CALLS}_calls": sum(n < MIN_CALLS for n in lengths.values()),
        "empty_files": sorted(t for t, n in lengths.items() if n == 0),
        "alphabet": {
            "min": min(alphabet),
            "max": max(alphabet),
            "distinct": len(alphabet),
        },
    }


def check_expectations(df):
    warnings = []
    by_folder = df["folder"].value_counts()
    for name, expected in (
        (TRAIN_DIR, EXPECTED_NORMAL_TRAIN),
        (TEST_DIR, EXPECTED_NORMAL_TEST),
    ):
        found = int(by_folder.get(name, 0))
        if found != expected:
            warnings.append(f"{name} : {found} traces, {expected} attendues")
    attacks = df[df["class"].isin(ATTACK_CLASSES)]
    folders = attacks.groupby("class")["folder"].nunique()
    for trace_class in ATTACK_CLASSES:
        found = int(folders.get(trace_class, 0))
        if found != EXPECTED_FOLDERS:
            warnings.append(
                f"{trace_class} : {found} dossiers non vides, {EXPECTED_FOLDERS} attendus"
            )
    return warnings


def table(title, mapping):
    lines = [f"## {title}", "", "| | Traces |", "| --- | --- |"]
    lines += [f"| {key} | {value} |" for key, value in mapping.items()]
    return lines + [""]


def render(audit):
    train = audit["train"]
    lines = ["# Audit des données ADFA-LD", "", "## Avertissements", ""]
    lines += [f"- {w}" for w in audit["warnings"]] or ["Aucun."]
    lines += [""]
    lines += table("Traces par split", audit["counts"]["by_split"])
    lines += table("Traces par classe", audit["counts"]["by_class"])
    lines += table("Traces par dossier", audit["counts"]["by_folder"])
    lines += ["## Train uniquement", "", "| Classe | Min | Médiane | Max |", "| --- | --- | --- | --- |"]
    for name, s in [("Tout le train", train["length"]), *train["length_by_class"].items()]:
        lines.append(f"| {name} | {s['min']} | {s['median']:g} | {s['max']} |")
    alphabet = train["alphabet"]
    empty = train["empty_files"]
    lines += [
        "",
        f"- Traces de moins de {MIN_CALLS} appels : {train[f'traces_under_{MIN_CALLS}_calls']}",
        f"- Fichiers vides : {len(empty)}" + (f" ({', '.join(empty)})" if empty else ""),
        f"- Alphabet des appels : min {alphabet['min']}, max {alphabet['max']}, "
        f"{alphabet['distinct']} valeurs distinctes",
        "",
        "## Test",
        "",
        f"Nombre de fichiers : {audit['test']['n_files']}. Contenu non lu.",
        "",
    ]
    return "\n".join(lines)


def git_hash():
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    args = parser.parse_args()

    start = time.perf_counter()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data_root = config_path.parent / config["data_root"]
    df = list_traces(data_root, split=config["split"])

    audit = {
        "counts": {
            "total": len(df),
            "by_split": counts(df["split"]),
            "by_class": counts(df["class"]),
            "by_folder": counts(df["folder"]),
        },
        "train": audit_train(data_root, df[df["split"] == "train"]),
        "test": {"n_files": int((df["split"] == "test").sum())},
        "warnings": check_expectations(df),
    }

    out = ROOT / "outputs" / "audit"
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "audit.md").write_text(render(audit), encoding="utf-8")
    run_info = {
        "git_hash": git_hash(),
        "python": platform.python_version(),
        "versions": {name: version(name) for name in ("numpy", "pandas", "pyyaml")},
        "seed": config["seed"],
        "duration_s": round(time.perf_counter() - start, 3),
    }
    (out / "run_info.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")

    print(f"{len(df)} traces, {len(audit['warnings'])} avertissement(s) -> {out.relative_to(ROOT)}")
    for warning in audit["warnings"]:
        print(f"AVERTISSEMENT : {warning}")


if __name__ == "__main__":
    main()
