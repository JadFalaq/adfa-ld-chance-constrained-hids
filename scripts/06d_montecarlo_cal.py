"""Étape 6d : Monte Carlo du mode class_cal. Aucune donnée ADFA-LD."""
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hids.montecarlo import grid_fingerprint, run_tasks  # noqa: E402
from hids.montecarlo_cal import (  # noqa: E402
    CAL_GRID,
    CAL_SMOKE,
    build_cal_table,
    cal_targets,
    cal_tasks,
    expectation_e8_prime,
    expectations,
    run_cal_task,
)
from hids.report import write_run_info  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--smoke", action="store_true", help="grille minuscule")
    parser.add_argument("--processes", type=int, default=1)
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--reference", type=Path, default=None, help="table antérieure : ses colonnes doivent être identiques")
    args = parser.parse_args()

    start = time.perf_counter()
    config = yaml.safe_load(args.config.resolve().read_text(encoding="utf-8"))
    seed = config["seed"]
    grid = CAL_SMOKE if args.smoke else CAL_GRID
    out = args.outputs / ("montecarlo_cal_smoke" if args.smoke else "montecarlo_cal")
    out.mkdir(parents=True, exist_ok=True)

    targets = cal_targets(grid)
    pd.DataFrame(
        [{"loi": law, "d": d, "cible": delta, "effect_size": effect, "statut": "atteinte" if effect is not None else "non atteignable"}
         for (law, d, delta), effect in sorted(targets.items())]
    ).to_csv(out / "effect_sizes.csv", index=False, lineterminator="\n")
    keyed = cal_tasks(grid, seed, targets)
    rows = run_tasks(keyed, run_cal_task, out / "raw.jsonl", grid_fingerprint(grid, seed), args.processes, args.max_tasks)
    done = len({(r["loi"], r["d"], r["N"], r["repetition"], r["delta_cible"]) for r in rows})
    if done < len(keyed):
        print("Interrompu volontairement : relancer pour reprendre.")
        return

    table = build_cal_table(rows)
    table.to_csv(out / "table.csv", index=False, lineterminator="\n")
    if args.reference is not None:
        reference = pd.read_csv(args.reference)
        current = pd.read_csv(out / "table.csv")[reference.columns]
        pd.testing.assert_frame_equal(current, reference, check_exact=True)
        print(f"Colonnes identiques à {args.reference.name}")
    verdict, e7 = expectations(table)
    verdict["E8_prime"], by_ratio = expectation_e8_prime(table)
    by_ratio.to_csv(out / "e8_prime.csv", index=False, lineterminator="\n")
    e7.to_csv(out / "e7.csv", index=False, lineterminator="\n")
    verdict["non_optimaux"] = sum(not r["copie"] and r["status"] != "optimal" for r in rows)
    (out / "verdict.json").write_text(json.dumps(verdict, indent=2, ensure_ascii=False), encoding="utf-8")
    write_run_info(
        out / "run_info.json", seed, time.perf_counter() - start, ("clarabel", "cvxpy", "numpy", "pandas", "pyyaml", "scipy")
    )
    print(f"{verdict['non_optimaux']} ajustements non optimaux -> {out}")


if __name__ == "__main__":
    main()
