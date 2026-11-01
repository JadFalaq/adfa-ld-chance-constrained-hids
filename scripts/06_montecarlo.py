"""Étape 6 : Monte Carlo séparé sur lois simulées. Aucune donnée ADFA-LD."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hids.montecarlo import FULL_GRID, NO_SHIFT, SMOKE_GRID, build_table, count_fits, effect_table, run_grid  # noqa: E402
from hids.report import write_run_info  # noqa: E402

MODEL_COLORS = {"class+gaussian": "#2a78d6", "class+cantelli": "#eb6834", "svc": "#1baf7a", "ls": "#eda100"}
INK = "#333333"


def verdicts(table):
    """Critères V1 à V5, déclarés d'avance. Renvoie un dictionnaire de DataFrames."""
    base = table[table["scenario"] == NO_SHIFT]
    gaussian = base[base["modele"] == "class+gaussian"].copy()
    long = gaussian.melt(id_vars=["loi", "d", "N", "p", "w_degeneres"], value_vars=["S_minus", "S_plus"],
                         var_name="classe", value_name="S")
    v1 = long[long["loi"] == "gaussian"].copy()
    v1["seuil"] = v1["p"] - v1["N"].map(lambda N: 0.02 if N == 833 else 0.05)
    v1["respecte"] = v1["S"] >= v1["seuil"]

    cantelli = base[(base["modele"] == "class+cantelli") & (base["N"] == 833)]
    rows = []
    for classe in ("S_minus", "S_plus"):
        part = cantelli[["loi", "d", "N", "p", "w_degeneres", classe, f"{classe}_low"]].copy()
        part.columns = ["loi", "d", "N", "p", "w_degeneres", "S", "S_low"]
        part["classe"] = classe
        rows.append(part)
    v2 = pd.concat(rows)
    v2["respecte"] = v2["S_low"] >= v2["p"] - 0.01

    v3 = long[(long["N"] == 833) & (long["S"] < long["p"] - 0.02)].copy()
    svc = base[base["modele"] == "svc"].copy()
    v4 = svc[["loi", "d", "N", "p", "S_minus", "S_plus", "fpr", "rappel"]].copy()
    v4["S_minus_moins_p"] = v4["S_minus"] - v4["p"]
    v4["S_plus_moins_p"] = v4["S_plus"] - v4["p"]

    shifted = table[(table["scenario"] != NO_SHIFT)]
    reference = base.set_index(["loi", "d", "N", "p", "modele"])
    v5 = shifted[["loi", "d", "N", "p", "modele", "scenario", "S_minus", "fpr"]].copy()
    index = pd.MultiIndex.from_frame(v5[["loi", "d", "N", "p", "modele"]])
    v5["S_minus_sans_decalage"] = reference.loc[index, "S_minus"].to_numpy()
    v5["fpr_sans_decalage"] = reference.loc[index, "fpr"].to_numpy()
    v5["perte_S_minus"] = v5["S_minus_sans_decalage"] - v5["S_minus"]
    return {"v1": v1, "v2": v2, "v3": v3, "v4": v4, "v5": v5}


def plot(table, path):
    """Une facette par loi, N le plus grand, d moyenné, S de la classe -1 (trait plein) et +1 (tirets)."""
    base = table[(table["scenario"] == NO_SHIFT) & (table["N"] == table["N"].max())]
    laws = sorted(base["loi"].unique())
    columns = min(4, len(laws))
    rows = (len(laws) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(3.1 * columns, 2.9 * rows), sharex=True, sharey=True, squeeze=False)
    flat = axes.ravel()
    ps = sorted(base["p"].unique())
    for axis, law in zip(flat, laws):
        axis.plot([0.75, 1.0], [0.75, 1.0], color="#aaaaaa", linewidth=1, label="S = p")
        for model, color in MODEL_COLORS.items():
            part = base[(base["loi"] == law) & (base["modele"] == model)].groupby("p")[["S_minus", "S_plus"]].mean().reindex(ps)
            axis.plot(ps, part["S_minus"], color=color, linewidth=2, marker="o", markersize=4, label=f"{model}, classe -1")
            axis.plot(ps, part["S_plus"], color=color, linewidth=2, marker="s", markersize=4, linestyle="--", label=f"{model}, classe +1")
        axis.set_title(law, fontsize=10, color=INK)
        axis.grid(color="#eeeeee", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=8, colors=INK)
    for axis in flat[len(laws):]:
        axis.axis("off")
    for axis in axes[-1]:
        axis.set_xlabel("p", fontsize=9, color=INK)
    for axis in axes[:, 0]:
        axis.set_ylabel("S moyen", fontsize=9, color=INK)
    handles, labels = flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower right", fontsize=7.5, frameon=False, ncol=1 if len(laws) % columns else 3)
    figure.suptitle("S contre p, N = 833, moyenne sur d", fontsize=11, color=INK)
    figure.tight_layout(rect=(0, 0.02 if len(laws) % columns else 0.12, 1, 0.97))
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--smoke", action="store_true", help="grille minuscule, 2 répétitions")
    parser.add_argument("--processes", type=int, default=1)
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--max-tasks", type=int, default=None, help="s'arrête après ce nombre de tâches")
    args = parser.parse_args()

    start = time.perf_counter()
    config = yaml.safe_load(args.config.resolve().read_text(encoding="utf-8"))
    seed = config["seed"]
    grid = SMOKE_GRID if args.smoke else FULL_GRID
    out = args.outputs / ("montecarlo_smoke" if args.smoke else "montecarlo")
    out.mkdir(parents=True, exist_ok=True)

    effects = effect_table(grid)
    effects.to_csv(out / "effect_sizes.csv", index=False, lineterminator="\n")
    effect_map = {(r["loi"], r["d"]): r["effect_size"] for _, r in effects.iterrows()}
    rows = run_grid(grid, seed, effect_map, out / "raw.jsonl", args.processes, args.max_tasks)
    expected = len(grid["laws"]) * len(grid["dims"]) * len(grid["Ns"]) * grid["repetitions"]
    if args.max_tasks is not None and len({(r["loi"], r["d"], r["N"], r["repetition"]) for r in rows}) < expected:
        print("Interrompu volontairement : relancer pour reprendre.")
        return

    table = build_table(rows)
    table.to_csv(out / "table.csv", index=False, lineterminator="\n")
    fits = count_fits(rows)
    (out / "fits.json").write_text(json.dumps(fits, indent=2), encoding="utf-8")
    for name, frame in verdicts(table).items():
        frame.to_csv(out / f"verdict_{name}.csv", index=False, lineterminator="\n")
    plot(table, out / "S_vs_p.png")
    write_run_info(
        out / "run_info.json", seed, time.perf_counter() - start,
        ("clarabel", "cvxpy", "matplotlib", "numpy", "pandas", "pyyaml", "scipy"),
    )
    print(f"{fits['total']} ajustements, {fits.get('non_optimaux', 0)} non optimaux -> {out}")


if __name__ == "__main__":
    main()
