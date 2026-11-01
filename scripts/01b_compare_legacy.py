"""Étape 1 : compare le nouveau comptage aux fonctions de run.py, sans exécuter le corps du script."""
import argparse
import ast
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hids.data import list_traces  # noqa: E402
from hids.ngrams import ngrams_of  # noqa: E402
from hids.report import write_run_info  # noqa: E402

LEGACY_FUNCTIONS = ("calculate_7Grams", "calcualte_Grams", "calculateResidual")
N_TRACES = 200


def load_legacy(path):
    """Exécute seulement les FunctionDef demandées de run.py dans un espace de noms isolé."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    body = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in LEGACY_FUNCTIONS
    ]
    found = {node.name for node in body}
    if found != set(LEGACY_FUNCTIONS):
        raise ValueError(f"Fonctions absentes de run.py : {sorted(set(LEGACY_FUNCTIONS) - found)}")
    namespace = {}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def as_int_counter(legacy_dict):
    return Counter({tuple(map(int, gram)): count for gram, count in legacy_dict.items()})


def legacy_per_trace(legacy, tokens):
    """Enchaînement de run.py pour une trace d'attaque."""
    dict7, dict5, dict3 = {}, {}, {}
    grams7 = legacy["calculate_7Grams"](tokens, dict7)
    legacy["calculateResidual"](grams7, dict5, dict3)
    legacy["calcualte_Grams"](dict7, dict5, dict3)
    return {n: as_int_counter(d) for n, d in ((3, dict3), (5, dict5), (7, dict7))}


def legacy_pooled(legacy, traces):
    """Enchaînement de run.py pour le Normal : calcualte_Grams une seule fois, après tous les fichiers."""
    dict7, dict5, dict3 = Counter(), Counter(), Counter()
    for tokens in traces:
        grams7 = legacy["calculate_7Grams"](tokens, dict7)
        legacy["calculateResidual"](grams7, dict5, dict3)
    legacy["calcualte_Grams"](dict7, dict5, dict3)
    return {n: as_int_counter(d) for n, d in ((3, dict3), (5, dict5), (7, dict7))}


def expected_legacy_3grams(tokens):
    """Comptes corrects, moins le dernier 3-gramme, plus un second 3-gramme de position L-5."""
    grams = ngrams_of(tokens, 3)
    expected = Counter(grams)
    expected[grams[-1]] -= 1
    expected[grams[len(tokens) - 5]] += 1
    return +expected


def compare(legacy, traces):
    per_trace = {3: 0, 5: 0, 7: 0}
    unchanged_3grams = 0
    pooled_expected = {3: Counter(), 5: Counter(), 7: Counter()}
    mismatches = []
    for trace_id, tokens in traces.items():
        ints = [int(token) for token in tokens]
        old = legacy_per_trace(legacy, tokens)
        new5, new7 = Counter(ngrams_of(ints, 5)), Counter(ngrams_of(ints, 7))
        expected3 = expected_legacy_3grams(ints)
        for n, reference in ((3, expected3), (5, new5), (7, new7)):
            pooled_expected[n].update(reference)
            if old[n] == reference:
                per_trace[n] += 1
            else:
                mismatches.append(f"{trace_id} (n={n})")
        unchanged_3grams += old[3] == Counter(ngrams_of(ints, 3))
    old_pooled = legacy_pooled(legacy, list(traces.values()))
    pooled = {n: old_pooled[n] == pooled_expected[n] for n in (3, 5, 7)}
    return per_trace, unchanged_3grams, pooled, mismatches


def render(n_traces, seed, per_trace, unchanged_3grams, pooled, mismatches):
    yes_no = {True: "oui", False: "NON"}
    labels = {
        3: "3-grammes : écart exact (dernier absent, L-5 compté deux fois)",
        5: "5-grammes : identiques",
        7: "7-grammes : identiques",
    }
    lines = [
        "# Comparaison avec run.py",
        "",
        f"{n_traces} traces d'entraînement tirées sans remise (seed {seed}). "
        f"Fonctions de run.py chargées avec `ast` : {', '.join(LEGACY_FUNCTIONS)}.",
        "",
        f"Verdict : **{'CONFORME' if not mismatches and all(pooled.values()) else 'NON CONFORME'}**",
        "",
        "| Vérification | Traces conformes | Enchaînement Normal (cumul) conforme |",
        "| --- | --- | --- |",
    ]
    for n in (3, 5, 7):
        lines.append(f"| {labels[n]} | {per_trace[n]}/{n_traces} | {yes_no[pooled[n]]} |")
    lines += [
        "",
        f"Traces dont les 3-grammes de run.py égalent quand même les comptes corrects : "
        f"{unchanged_3grams}/{n_traces} (le dernier 3-gramme et celui de position L-5 sont alors identiques).",
        "",
        f"Écarts non conformes : {len(mismatches)}" + (f" ({', '.join(mismatches)})" if mismatches else ""),
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    args = parser.parse_args()

    start = time.perf_counter()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data_root = config_path.parent / config["data_root"]
    df = list_traces(data_root, split=config["split"])
    train = df[df["split"] == "train"].sort_values("trace_id").reset_index(drop=True)

    rng = np.random.default_rng(config["seed"])
    chosen = np.sort(rng.choice(len(train), size=N_TRACES, replace=False))
    sample = train.iloc[chosen]
    # Jetons en chaînes, comme getData de run.py.
    traces = {
        trace_id: (data_root / path).read_text().split()
        for trace_id, path in zip(sample["trace_id"], sample["path"])
    }

    legacy = load_legacy(ROOT / "run.py")
    per_trace, unchanged_3grams, pooled, mismatches = compare(legacy, traces)
    report = render(N_TRACES, config["seed"], per_trace, unchanged_3grams, pooled, mismatches)

    out = ROOT / "outputs" / "ngrams"
    out.mkdir(parents=True, exist_ok=True)
    (out / "legacy_comparison.md").write_text(report, encoding="utf-8", newline="\n")
    write_run_info(
        out / "run_info_legacy.json", config["seed"], time.perf_counter() - start, ("numpy", "pandas", "pyyaml")
    )

    conform = not mismatches and all(pooled.values())
    print(f"{'CONFORME' if conform else 'NON CONFORME'} sur {N_TRACES} traces -> {out.relative_to(ROOT)}")
    return 0 if conform else 1


if __name__ == "__main__":
    sys.exit(main())
