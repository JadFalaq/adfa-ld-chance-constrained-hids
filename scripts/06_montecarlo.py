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
    build_table,
    count_fits,
    effect_table,
    run_grid,
)
from hids.report import write_run_info  # noqa: E402

MODEL_COLORS = {"class+gaussian": "#2a78d6", "class+cantelli": "#eb6834", "svc": "#1baf7a"}
INK = "#333333"


def ratio_band(ratio):
    if ratio < 0.9:
        return "< 0,9"
    return "0,9 à 1,1" if ratio < FEASIBLE_RATIO else ">= 1,1"


def verdicts(table):
    """Critères F et V1 à V6, déclarés d'avance. Renvoie un dictionnaire de DataFrames."""
    base = table[table["scenario"] == NO_SHIFT]
    cell = ["delta_cible", "loi", "d", "N", "p"]
    classed = base[base["modele"].isin(("class+gaussian", "class+cantelli"))].copy()
    classed["tranche"] = classed["ratio"].map(ratio_band)
    f_cells = classed[[*cell, "modele", "ratio", "tranche", "degenere", "repetitions_optimales"]]
    f = classed.groupby(["modele", "tranche"], sort=True)[["degenere", "repetitions_optimales"]].sum().reset_index()
    f["part_degeneree"] = f["degenere"] / f["repetitions_optimales"]
    f["critere"] = f["tranche"].map({">= 1,1": "<= 10 %", "< 0,9": ">= 90 %", "0,9 à 1,1": "sans seuil"})
    f["respecte"] = [
        share <= 0.10 if band == ">= 1,1" else share >= 0.90 if band == "< 0,9" else None
        for share, band in zip(f["part_degeneree"], f["tranche"])
    ]

    feasible = classed[classed["ratio"] >= FEASIBLE_RATIO]
    long = []
    for classe in ("S_minus", "S_plus"):
        part = feasible[[*cell, "modele", "ratio", "degenere", classe, f"{classe}_low"]].copy()
        part.columns = [*cell, "modele", "ratio", "degenere", "S", "S_low"]
        part["classe"] = classe
        long.append(part)
    long = pd.concat(long)
    gaussian = long[long["modele"] == "class+gaussian"]
    v1 = gaussian[gaussian["loi"] == "gaussian"].copy()
    v1["seuil"] = v1["p"] - v1["N"].map(lambda N: 0.02 if N == 833 else 0.05)
    v1["respecte"] = v1["S"] >= v1["seuil"]
    v2 = long[(long["modele"] == "class+cantelli") & (long["N"] == 833)].copy()
    v2["respecte"] = (v2["S"] >= v2["p"] - 0.01) & (v2["S_low"] >= v2["p"] - 0.01)
    v3 = gaussian[(gaussian["N"] == 833) & (gaussian["S"] < gaussian["p"] - 0.02)].copy()

    v4 = base[[*cell, "modele", "statut_modele", "ratio", "marque", "bonne_classif_minus", "bonne_classif_plus"]].copy()

    shifted = table[table["scenario"] != NO_SHIFT]
    keys = [*cell, "modele"]
    reference = base.set_index(keys)
    v5 = shifted[[*keys, "scenario", "ratio", "degenere", "S_minus", "bonne_classif_minus", "fpr"]].copy()
    index = pd.MultiIndex.from_frame(v5[keys])
    v5["perte_S_minus"] = reference.loc[index, "S_minus"].to_numpy() - v5["S_minus"]
    v5["perte_bonne_classif_minus"] = reference.loc[index, "bonne_classif_minus"].to_numpy() - v5["bonne_classif_minus"]

    wide = base.pivot_table(index=cell, columns="modele", values=["rappel", "fpr", "ratio"])
    rows = []
    for left, right in (("class+cantelli", "class+gaussian"), ("class+cantelli", "svc"), ("class+gaussian", "svc")):
        if left not in wide["rappel"] or right not in wide["rappel"]:
            continue
        mask = wide["ratio"][left] >= FEASIBLE_RATIO
        if right != "svc":
            mask &= wide["ratio"][right] >= FEASIBLE_RATIO
        rows.append(
            {
                "comparaison": f"{left} moins {right}",
                "cellules": int(mask.sum()),
                "ecart_rappel": float((wide["rappel"][left] - wide["rappel"][right])[mask].mean()),
                "ecart_fpr": float((wide["fpr"][left] - wide["fpr"][right])[mask].mean()),
            }
        )
    v6 = pd.DataFrame(rows)
    return {"f": f, "f_cellules": f_cells, "v1": v1, "v2": v2, "v3": v3, "v4": v4, "v5": v5, "v6": v6}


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
