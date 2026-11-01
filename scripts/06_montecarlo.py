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

from hids.montecarlo import (  # noqa: E402
    FEASIBLE_RATIO,
    FULL_GRID,
    NO_SHIFT,
    SMOKE_GRID,
    all_tasks,
    verdicts,
    build_table,
    count_fits,
    effect_table,
    run_grid,
)
from hids.report import write_run_info  # noqa: E402

MODEL_COLORS = {"class+gaussian": "#2a78d6", "class+cantelli": "#eb6834", "svc": "#1baf7a"}
INK = "#333333"


def plot(table, path):
    """Lignes : cible delta*. Colonnes : lois. N le plus grand, d moyenné.

    S de la classe -1 en trait plein, +1 en tirets. Cellules à ratio < 1,1 masquées pour les modes class.
    ls est absent : son S à ξ_y = 0 n'entre dans aucun verdict.
    """
    base = table[(table["scenario"] == NO_SHIFT) & (table["N"] == table["N"].max())]
    laws = sorted(base["loi"].unique())
    deltas = sorted(base["delta_cible"].unique())
    ps = sorted(base["p"].unique())
    figure, axes = plt.subplots(
        len(deltas), len(laws), figsize=(2.4 * len(laws) + 1, 2.3 * len(deltas) + 1), sharex=True, sharey=True, squeeze=False
    )
    for row, delta in enumerate(deltas):
        for column, law in enumerate(laws):
            axis = axes[row, column]
            axis.plot([0.78, 0.97], [0.78, 0.97], color="#aaaaaa", linewidth=1, label="S = p")
            cell = base[(base["delta_cible"] == delta) & (base["loi"] == law)]
            for model, color in MODEL_COLORS.items():
                part = cell[(cell["modele"] == model) & ~(cell["ratio"] < FEASIBLE_RATIO)]
                means = part.groupby("p")[["S_minus", "S_plus"]].mean().reindex(ps)
                axis.plot(ps, means["S_minus"], color=color, linewidth=2, marker="o", markersize=4, label=f"{model}, classe -1")
                axis.plot(ps, means["S_plus"], color=color, linewidth=2, marker="s", markersize=4, linestyle="--", label=f"{model}, classe +1")
            axis.set_title(f"{law}, delta* = {delta:g}", fontsize=7.5, color=INK)
            axis.grid(color="#eeeeee", linewidth=0.8)
            axis.spines[["top", "right"]].set_visible(False)
            axis.tick_params(labelsize=7, colors=INK)
    for axis in axes[-1]:
        axis.set_xlabel("p", fontsize=8, color=INK)
    for axis in axes[:, 0]:
        axis.set_ylabel("S moyen", fontsize=8, color=INK)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", fontsize=8, frameon=False, ncol=4)
    figure.suptitle("S contre p, N le plus grand, moyenne sur d (ratio < 1,1 masqué)", fontsize=11, color=INK)
    figure.tight_layout(rect=(0, 0.09, 1, 0.97))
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
    effect_map = {
        (r["loi"], r["d"], r["cible"]): (r["effect_size"], r["atteint"])
        for _, r in effects.iterrows()
        if r["statut"] == "atteinte"
    }
    rows = run_grid(grid, seed, effect_map, out / "raw.jsonl", args.processes, args.max_tasks)
    expected = len(all_tasks(grid, seed, effect_map))
    done = {(r["loi"], r["d"], r["N"], r["repetition"], r["delta_cible"]) for r in rows}
    if args.max_tasks is not None and len(done) < expected:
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
