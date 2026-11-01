"""Étape 3b : IC du DR par bootstrap de dossiers, depuis les prédictions déjà sauvegardées."""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hids.data import NORMAL_CLASS  # noqa: E402
from hids.evaluate import binary_rates, cluster_bootstrap_rate  # noqa: E402
from hids.report import upsert_section, write_run_info  # noqa: E402

N_BOOT = 2000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--report", type=Path, default=ROOT / "docs" / "assignment_report.md")
    args = parser.parse_args()

    start = time.perf_counter()
    config = yaml.safe_load(args.config.resolve().read_text(encoding="utf-8"))
    seed = config["seed"]
    out = args.outputs / "baselines"

    rows = []
    for n in sorted(config["n_values"]):
        predictions = pd.read_csv(out / f"predictions_n{n}.csv")
        for model, group in predictions.groupby("model", sort=False):
            rates = binary_rates(group["classe"], group["prediction"])
            attacks = group[group["classe"] != NORMAL_CLASS]
            # Même seed partout : les modèles voient les mêmes tirages de dossiers.
            low, high = cluster_bootstrap_rate(
                attacks["prediction"] != NORMAL_CLASS, attacks["dossier"], attacks["classe"], N_BOOT, seed
            )
            rows.append(
                {
                    "n": n,
                    "model": model,
                    "dr": rates["dr"],
                    "cp_low": rates["dr_low"],
                    "cp_high": rates["dr_high"],
                    "cluster_low": low,
                    "cluster_high": high,
                    "cp_width": rates["dr_high"] - rates["dr_low"],
                    "cluster_width": high - low,
                    "fpr": rates["fpr"],
                    "fpr_cp_low": rates["fpr_low"],
                    "fpr_cp_high": rates["fpr_high"],
                }
            )
    table = pd.DataFrame(rows)
    table["width_ratio"] = table["cluster_width"] / table["cp_width"]
    table.to_csv(out / "cluster_ci.csv", index=False, lineterminator="\n")

    body = [
        f"Bootstrap percentile à 95 % du DR : les 18 dossiers d'attaque du test sont rééchantillonnés avec remise, 3 par famille, B = {N_BOOT}, seed {seed}.",
        "Avec 3 dossiers par famille, le nombre de tirages distincts est limité et l'IC par grappes peut lui-même être trop étroit : c'est un ordre de grandeur.",
        "",
        "Le FPR garde Clopper-Pearson, sous l'hypothèse de traces Normal indépendantes (ADFA-LD n'a pas d'identifiant de session).",
        "",
        "| n | Modèle | DR | IC Clopper-Pearson | IC grappes | Largeur grappes / CP | FPR [IC Clopper-Pearson] |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for _, r in table.iterrows():
        body.append(
            f"| {r['n']} | {r['model']} | {r['dr']:.4f} | [{r['cp_low']:.4f}, {r['cp_high']:.4f}] "
            f"| [{r['cluster_low']:.4f}, {r['cluster_high']:.4f}] | {r['width_ratio']:.2f} "
            f"| {r['fpr']:.4f} [{r['fpr_cp_low']:.4f}, {r['fpr_cp_high']:.4f}] |"
        )
    upsert_section(args.report, "IC par grappes", "\n".join(body))
    write_run_info(
        out / "run_info_cluster_ci.json", seed, time.perf_counter() - start, ("numpy", "pandas", "pyyaml", "scipy")
    )
    print(f"{len(table)} configurations, rapport largeur grappes/CP : "
          f"{table['width_ratio'].min():.2f} à {table['width_ratio'].max():.2f} -> {out}")


if __name__ == "__main__":
    main()
