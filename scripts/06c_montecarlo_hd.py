"""Étape 6c : sensibilité aux ajustements imprécis, dimension élevée, tampon de marge. Aucune donnée ADFA-LD."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hids.montecarlo import FULL_GRID, build_table, grid_fingerprint, run_task, run_tasks, verdicts  # noqa: E402
from hids.montecarlo_hd import (  # noqa: E402
    BUFFER_GRID,
    BUFFER_SMOKE,
    HD_GRID,
    HD_SMOKE,
    buffer_targets,
    buffer_tasks,
    build_buffer_table,
    build_hd_table,
    hd_targets,
    hd_tasks,
    run_buffer_task,
    run_hd_task,
    smallest_kappa,
)
from hids.report import write_run_info  # noqa: E402


def sensitivity_inaccurate(outputs, seed):
    """Partie A : rejoue les seules tâches concernées, mêmes graines donc mêmes tirages."""
    folder = outputs / "montecarlo"
    records = [json.loads(line) for line in (folder / "raw.jsonl").read_text(encoding="utf-8").splitlines()[1:]]
    effects = pd.read_csv(folder / "effect_sizes.csv")
    effect_map = {(r.loi, r.d, r.cible): r.effect_size for r in effects.itertuples() if r.statut == "atteinte"}
    fits, replaced, kept = 0, 0, []
    for record in records:
        if all(r["status"] == "optimal" for r in record["rows"]):
            kept += record["rows"]
            continue
        law, d, N, repetition, target = record["key"]
        task = {"grid": FULL_GRID, "seed": seed, "law": law, "d": d, "N": N, "repetition": repetition,
                "effect": effect_map[(law, d, target)], "delta_target": target,
                "delta_true": record["rows"][0]["delta_vrai"], "allow_inaccurate": True}
        new_rows = run_task(task)["rows"]
        for old, new in zip(record["rows"], new_rows):
            if old["status"] == "optimal" and old != new:
                raise AssertionError(f"Rejeu non identique pour {record['key']}")
            if old["status"] != "optimal":
                new["status"] = "optimal"
                replaced += 1
                fits += not old["copie"]
        kept += new_rows
    with_inaccurate = verdicts(build_table(kept))
    original = {name: pd.read_csv(folder / f"verdict_{name}.csv") for name in ("v1", "v2", "v3")}
    keys = ["delta_cible", "loi", "d", "N", "p", "classe"]
    changes = []
    for name in ("v1", "v2"):
        merged = original[name].merge(with_inaccurate[name], on=keys, suffixes=("_avant", "_apres"), how="outer", indicator=True)
        different = merged[(merged["respecte_avant"] != merged["respecte_apres"]) | (merged["_merge"] != "both")]
        changes += [{"verdict": name, **row} for row in different[[*keys, "S_avant", "S_apres", "respecte_avant", "respecte_apres"]].to_dict("records")]
    before = set(map(tuple, original["v3"][keys].to_numpy().tolist())) if len(original["v3"]) else set()
    after = set(map(tuple, with_inaccurate["v3"][keys].to_numpy().tolist())) if len(with_inaccurate["v3"]) else set()
    changes += [{"verdict": "v3", **dict(zip(keys, cell))} for cell in sorted(before ^ after, key=str)]
    summary = {"ajustements_reintegres": fits, "lignes_remplacees": replaced,
               **{name: {"cellules": len(with_inaccurate[name]),
                         "echecs": int((~with_inaccurate[name]["respecte"]).sum()) if name != "v3" else len(with_inaccurate[name])}
                  for name in ("v1", "v2", "v3")},
               "changements": changes}
    return summary


def expectations_hd(table, p):
    classed = table[table["modele"] == "class+gaussian"]
    gaussian = classed[(classed["loi"] == "gaussian")]
    low = gaussian[gaussian["ridge_c"] == 1e-3]
    high_dn, low_dn = low[low["d_sur_N"] >= 0.5], low[low["d_sur_N"] <= 0.1]
    e1 = float(low_dn["S_moins_p"].mean() - high_dn["S_moins_p"].mean())
    e2 = {}
    for law, group in classed.groupby("loi", sort=True):
        e2[law] = {"toutes": float(spearmanr(group["d_sur_N"], group["biais_relatif"]).statistic)}
        for ridge, part in group.groupby("ridge_c", sort=True):
            e2[law][str(ridge)] = float(spearmanr(part["d_sur_N"], part["biais_relatif"]).statistic)
    strong = gaussian[gaussian["d_sur_N"] >= 0.5]
    tight, loose = strong[strong["ridge_c"] == 1e-3], strong[strong["ridge_c"] == 1e-1]
    e3 = float(loose["S_moins_p"].mean() - tight["S_moins_p"].mean())
    return {
        "E1": {"ecart": e1, "confirme": e1 >= 0.02, "S_moins_p_faible_dN": float(low_dn["S_moins_p"].mean()),
               "S_moins_p_fort_dN": float(high_dn["S_moins_p"].mean()), "cellules": [len(low_dn), len(high_dn)]},
        "E2": {"spearman": e2, "confirme": all(v["toutes"] > 0.5 for v in e2.values())},
        "E3": {"ecart": e3, "confirme": e3 >= 0.02,
               "cout_rappel": float(tight["rappel"].mean() - loose["rappel"].mean())},
    }


def expectation_e4(table):
    failures = []
    for (law, d, shift), group in table.groupby(["loi", "d", "decalage"], sort=True):
        values = group.sort_values("kappa")["S_minus"].to_numpy()
        if not (values[1:] >= values[:-1]).all():
            failures.append({"loi": law, "d": d, "decalage": shift, "S_minus": values.tolist()})
    return {"cellules": int(table.groupby(["loi", "d", "decalage"]).ngroups), "non_croissantes": failures, "confirme": not failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--smoke", action="store_true", help="grilles minuscules, sans la partie A")
    parser.add_argument("--processes", type=int, default=1)
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--max-tasks", type=int, default=None, help="s'arrête après ce nombre de tâches par partie")
    args = parser.parse_args()

    start = time.perf_counter()
    config = yaml.safe_load(args.config.resolve().read_text(encoding="utf-8"))
    seed = config["seed"]
    hd_grid, buffer_grid = (HD_SMOKE, BUFFER_SMOKE) if args.smoke else (HD_GRID, BUFFER_GRID)
    out = args.outputs / ("montecarlo_hd_smoke" if args.smoke else "montecarlo_hd")
    out.mkdir(parents=True, exist_ok=True)

    targets = hd_targets(hd_grid)
    pd.DataFrame(
        [{"loi": law, "d": d, "cible": target, "effect_size": effect} for (law, d), (target, effect) in sorted(targets.items())]
    ).to_csv(out / "effect_sizes.csv", index=False, lineterminator="\n")
    keyed_hd = hd_tasks(hd_grid, seed, targets)
    hd_rows = run_tasks(keyed_hd, run_hd_task, out / "raw_hd.jsonl", grid_fingerprint(hd_grid, seed), args.processes, args.max_tasks)
    keyed_buffer = buffer_tasks(buffer_grid, seed, buffer_targets(buffer_grid))
    buffer_rows = run_tasks(keyed_buffer, run_buffer_task, out / "raw_tampon.jsonl", grid_fingerprint(buffer_grid, seed), args.processes, args.max_tasks)
    done = len({(r["loi"], r["d"], r["N"], r["repetition"]) for r in hd_rows})
    done_buffer = len({(r["loi"], r["d"], r["repetition"]) for r in buffer_rows})
    if done < len(keyed_hd) or done_buffer < len(keyed_buffer):
        print("Interrompu volontairement : relancer pour reprendre.")
        return

    hd_table = build_hd_table(hd_rows)
    hd_table.to_csv(out / "table_hd.csv", index=False, lineterminator="\n")
    buffer_table = build_buffer_table(buffer_rows)
    buffer_table.to_csv(out / "table_tampon.csv", index=False, lineterminator="\n")
    smallest_kappa(buffer_table).to_csv(out / "kappa_minimal.csv", index=False, lineterminator="\n")
    non_optimal = sum(not r["copie"] and r["status"] != "optimal" for r in hd_rows)
    non_optimal_buffer = sum(r["status"] != "optimal" and r["decalage"] == buffer_grid["shifts"][0] for r in buffer_rows)
    summary = {"non_optimaux_hd": non_optimal, "non_optimaux_tampon": non_optimal_buffer, "E4": expectation_e4(buffer_table)}
    if not args.smoke:
        summary.update(expectations_hd(hd_table, hd_grid["p"]))
        summary["A"] = sensitivity_inaccurate(args.outputs, seed)
    (out / "verdict.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    write_run_info(
        out / "run_info.json", seed, time.perf_counter() - start, ("clarabel", "cvxpy", "numpy", "pandas", "pyyaml", "scipy")
    )
    print(f"{non_optimal} + {non_optimal_buffer} ajustements non optimaux -> {out}")


if __name__ == "__main__":
    main()
