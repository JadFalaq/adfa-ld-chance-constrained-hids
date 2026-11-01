"""Étape 5, préalable P2 : calibration des z-scores des moments sur plusieurs seeds.

Critère déclaré d'avance : moyenne des z dans ±0,3 et écart-type des z dans [0,8 ; 1,2].
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hids.moments import standard_errors  # noqa: E402
from hids.report import write_run_info  # noqa: E402
from hids.simulate import LAWS, base_params, sample, true_moments  # noqa: E402

N_SEEDS = 200
N_DRAWS = 200_000
D = 4
MEAN_LIMIT = 0.3
STD_LIMITS = (0.8, 1.2)


def z_scores(law, params, seed_sequence):
    X = sample(law, params, N_DRAWS, np.random.default_rng(seed_sequence))
    mu, Sigma = true_moments(law, params)
    se_mean, se_cov = standard_errors(X)
    z_mean = (X.mean(axis=0) - mu) / se_mean
    z_cov = (np.cov(X, rowvar=False, ddof=1) - Sigma) / se_cov
    rows = [(f"moyenne_{j}", "moyenne", z) for j, z in enumerate(z_mean)]
    rows += [(f"variance_{j}", "variance", z_cov[j, j]) for j in range(D)]
    rows += [(f"covariance_{i}_{j}", "covariance", z_cov[i, j]) for i in range(D) for j in range(i + 1, D)]
    return rows


def summarise(group):
    z = group["z"].to_numpy()
    return pd.Series(
        {
            "z_moyenne": z.mean(),
            "z_ecart_type": z.std(ddof=1),
            "part_abs_z_sup_2": np.mean(np.abs(z) > 2),
            "part_abs_z_sup_3": np.mean(np.abs(z) > 3),
            "z_non_finis": int((~np.isfinite(z)).sum()),
        }
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    args = parser.parse_args()

    start = time.perf_counter()
    config = yaml.safe_load(args.config.resolve().read_text(encoding="utf-8"))
    seeds = np.random.SeedSequence(config["seed"]).spawn(N_SEEDS * len(LAWS))
    rows = []
    for index, law in enumerate(LAWS):
        params = base_params(law, D)
        for s, sequence in enumerate(seeds[index * N_SEEDS : (index + 1) * N_SEEDS]):
            for name, kind, z in z_scores(law, params, sequence):
                rows.append({"loi": law, "statistique": name, "type": kind, "seed": s, "z": z})
    data = pd.DataFrame(rows)

    per_stat = data.groupby(["loi", "type", "statistique"], sort=False)[["z"]].apply(summarise).reset_index()
    per_stat["critere_moyenne"] = per_stat["z_moyenne"].abs() <= MEAN_LIMIT
    per_stat["critere_ecart_type"] = per_stat["z_ecart_type"].between(*STD_LIMITS)
    per_type = data.groupby(["loi", "type"], sort=False)[["z"]].apply(summarise).reset_index()

    out = ROOT / "outputs" / "sim_calibration"
    out.mkdir(parents=True, exist_ok=True)
    per_stat.to_csv(out / "calibration_par_statistique.csv", index=False, lineterminator="\n")
    per_type.to_csv(out / "calibration_par_type.csv", index=False, lineterminator="\n")
    write_run_info(
        out / "run_info.json", config["seed"], time.perf_counter() - start, ("numpy", "pandas", "pyyaml", "scikit-learn")
    )

    failures = per_stat[~(per_stat["critere_moyenne"] & per_stat["critere_ecart_type"])]
    print(f"{len(per_stat)} statistiques, {N_SEEDS} seeds, {N_DRAWS} tirages : {len(failures)} échec(s) -> {out.relative_to(ROOT)}")
    print(f"Hors moyenne ±{MEAN_LIMIT} : {int((~per_stat['critere_moyenne']).sum())}")


if __name__ == "__main__":
    main()
