"""Partie B : modèles de comptage sur le train. Niveau trace (principal) et fenêtres (secondaire)."""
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
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy.sparse import load_npz  # noqa: E402
from scipy.stats import lognorm, nbinom  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hids.counts_tests import (  # noqa: E402
    cameron_trivedi, fit_nb, fit_poisson, fit_zinb, holm, lrt_poisson_nb, pearson_gof, predicted_pmf, window_counts, zero_fraction,
)
from hids.data import list_traces  # noqa: E402
from hids.ngrams import read_tokens  # noqa: E402
from hids.report import write_run_info  # noqa: E402

N_CALLS = 30
RARE_MINIMUM = 200
ZERO_SE_LIMIT = 3.0
ALPHA = 0.05
ZINB_MAX_TRACES = 833
INK = "#333333"


def analyse_call(y, offset, stratum, call, level, classe):
    row = {"niveau": level, "classe": classe, "appel": int(call), "strate": stratum, "n": len(y),
           "moyenne": float(np.mean(y)), "variance": float(np.var(y, ddof=1))}
    if np.sum(y) == 0:
        # Appel absent de cette classe : pas de modèle à ajuster, exclu et compté.
        row.update(poisson_converge=False, nb_converge=False, zinb_converge=False, statut="tout a zero")
        for column in ("p_lrt", "p_ct", "p_chi2_poisson", "p_chi2_nb", "p_chi2_zinb"):
            row[column] = float("nan")
        return row, None
    poisson_fit = fit_poisson(y, offset)
    nb = fit_nb(y, offset)
    zinb = fit_zinb(y, offset)
    row.update(poisson_converge=poisson_fit.converged, nb_converge=nb.converged, zinb_converge=zinb.converged,
               aic_poisson=poisson_fit.aic, aic_nb=nb.aic, aic_zinb=zinb.aic, r_nb=nb.r, pi0_zinb=zinb.pi0)
    row["lrt"], row["p_lrt"] = lrt_poisson_nb(poisson_fit, nb)
    row["alpha_ct"], row["p_ct"] = cameron_trivedi(y, poisson_fit.mu)
    for fit, name in ((poisson_fit, "poisson"), (nb, "nb"), (zinb, "zinb")):
        row[f"chi2_{name}"], row[f"ddl_{name}"], row[f"p_chi2_{name}"] = pearson_gof(y, fit)
        row["zeros_obs"], row[f"zeros_{name}"], row[f"zeros_se_{name}"] = zero_fraction(y, fit)
    if not (poisson_fit.converged and nb.converged):
        row["p_lrt"] = float("nan")
    return row, (poisson_fit, nb)


def finish(table):
    """Holm par (niveau, classe), sur les appels convergés."""
    for _, index in table.groupby(["niveau", "classe"]).groups.items():
        for column in ("p_lrt", "p_ct", "p_chi2_poisson", "p_chi2_nb", "p_chi2_zinb"):
            table.loc[index, f"{column}_holm"] = holm(table.loc[index, column].astype(float).to_numpy())
    return table


def verdict(part):
    usable = part[part["poisson_converge"] & part["nb_converge"]]
    with_zinb = usable[usable["zinb_converge"]]
    return {
        "appels": len(part),
        "non_convergents_exclus": int(len(part) - len(usable)),
        "part_nb_preferee": float((usable["p_lrt_holm"] < ALPHA).mean()),
        "part_zinb_ameliore_aic": float((with_zinb["aic_zinb"] < with_zinb["aic_nb"]).mean()),
        "part_zeros_mal_predits_poisson": float((usable["zeros_se_poisson"] > ZERO_SE_LIMIT).mean()),
        "part_zeros_mal_predits_nb": float((usable["zeros_se_nb"] > ZERO_SE_LIMIT).mean()),
        "part_chi2_rejette_nb": float((usable["p_chi2_nb_holm"] < ALPHA).mean()),
        "part_chi2_rejette_zinb": float((with_zinb["p_chi2_zinb_holm"] < ALPHA).mean()),
    }


def length_analysis(lengths):
    shape, loc, scale = lognorm.fit(lengths, floc=0)
    ll_lognormal = lognorm.logpdf(lengths, shape, loc, scale).sum()
    nb = fit_nb(lengths)
    ll_nb = nbinom.logpmf(lengths, nb.r, nb.r / (nb.r + nb.mu)).sum()
    return {"aic_lognormale": float(4 - 2 * ll_lognormal), "aic_nb": float(4 - 2 * ll_nb), "r_nb": nb.r, "converge_nb": nb.converged}


def rootogram(y, offset, call, path):
    poisson_fit, nb = fit_poisson(y, offset), fit_nb(y, offset)
    top = int(np.percentile(y, 99)) + 1
    values = np.arange(top + 1)
    observed = np.bincount(np.minimum(y.astype(int), top), minlength=top + 1)[: top + 1]
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for axis, fit, title in zip(axes, (poisson_fit, nb), ("Poisson", "Binomiale négative")):
        expected = predicted_pmf(fit, values).sum(axis=0)
        axis.bar(values, np.sqrt(observed), bottom=np.sqrt(expected) - np.sqrt(observed), color="#2a78d6", width=0.8)
        axis.plot(values, np.sqrt(expected), color="#eb6834", linewidth=2)
        axis.axhline(0, color="#aaaaaa", linewidth=1)
        axis.set_title(f"{title}, appel {call}", fontsize=10, color=INK)
        axis.set_xlabel("Compte par trace", fontsize=9, color=INK)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Racine de l'effectif", fontsize=9, color=INK)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def dispersion_plot(table, path):
    part = table[(table["niveau"] == "trace") & (table["classe"] == "Normal")]
    figure, axis = plt.subplots(figsize=(5.6, 4))
    for stratum, color, marker in (("frequent", "#2a78d6", "o"), ("rare", "#eb6834", "s")):
        rows = part[part["strate"] == stratum]
        axis.scatter(rows["moyenne"], rows["variance"], color=color, marker=marker, s=26, label=f"Appels {'fréquents' if stratum == 'frequent' else 'rares'}")
    bounds = np.array([part["moyenne"].min(), part["moyenne"].max()])
    axis.plot(bounds, bounds, color="#aaaaaa", linewidth=1, label="Variance = moyenne (Poisson)")
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("Moyenne du compte par trace", fontsize=9, color=INK)
    axis.set_ylabel("Variance du compte par trace", fontsize=9, color=INK)
    axis.legend(fontsize=8, frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    start = time.perf_counter()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data_root = config_path.parent / config["data_root"]
    df = list_traces(data_root, split=config["split"])
    train = df[df["split"] == "train"]
    meta = pd.read_csv(args.outputs / "datasets" / "train_meta.csv")
    folder = args.outputs / "representation_cv"
    unigram = load_npz(folder / "unigram.npz").toarray()
    lengths = np.load(folder / "lengths.npy")
    alphabet = np.array(json.loads((folder / "alphabet.json").read_text(encoding="utf-8")))
    totals = unigram.sum(axis=0)
    n_calls = 3 if args.smoke else N_CALLS
    order = np.argsort(-totals, kind="stable")
    frequent = order[:n_calls]
    rare_pool = np.flatnonzero(totals >= (1 if args.smoke else RARE_MINIMUM))
    rare_pool = rare_pool[~np.isin(rare_pool, frequent)]
    rare = rare_pool[np.argsort(totals[rare_pool], kind="stable")][:n_calls]
    selected = [(j, "frequent") for j in frequent] + [(j, "rare") for j in rare]

    out = args.outputs / "counts"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for classe, mask in (("Normal", meta["label_binaire"] == 0), ("Attack", meta["label_binaire"] == 1)):
        mask = mask.to_numpy()
        for j, stratum in selected:
            row, _ = analyse_call(unigram[mask, j], np.log(lengths[mask]), stratum, alphabet[j], "trace", classe)
            rows.append(row)
    normal_paths = [data_root / p for p, label in zip(train["path"], meta["label_binaire"]) if label == 0]
    windows = np.vstack([c for c in (window_counts(read_tokens(p), alphabet[[j for j, _ in selected]]) for p in normal_paths) if len(c)])
    for column, (j, stratum) in enumerate(selected):
        row, _ = analyse_call(windows[:, column], None, stratum, alphabet[j], "fenetre_p_valeurs_non_valides", "Normal")
        rows.append(row)
    table = finish(pd.DataFrame(rows))
    table.to_csv(out / "per_call.csv", index=False, lineterminator="\n")

    normal = meta["label_binaire"].to_numpy() == 0
    terciles = np.quantile(lengths[normal], [1 / 3, 2 / 3])
    groups = np.digitize(lengths[normal], terciles)
    dispersion = []
    for j, stratum in selected:
        for level in range(3):
            part = groups == level
            fit = fit_nb(unigram[normal, j][part], np.log(lengths[normal][part]))
            dispersion.append({"appel": int(alphabet[j]), "strate": stratum, "tercile_T": level, "alpha": 1 / fit.r, "converge": fit.converged})
    dispersion = pd.DataFrame(dispersion)
    dispersion.to_csv(out / "dispersion_vs_T.csv", index=False, lineterminator="\n")

    report = {
        "seuil_rare": {"frequence_totale_min": RARE_MINIMUM, "frequence_max_retenue": int(totals[rare].max()), "appels_rares": len(rare)},
        "regle_zeros": f"mal prédits si |obs - prédit| > {ZERO_SE_LIMIT} erreurs-types",
        "trace_normal": verdict(table[(table["niveau"] == "trace") & (table["classe"] == "Normal")]),
        "trace_attack": verdict(table[(table["niveau"] == "trace") & (table["classe"] == "Attack")]),
        "fenetres_p_valeurs_non_valides": verdict(table[table["niveau"] != "trace"]),
        "fenetres_nombre": len(windows),
        "longueur_normal": length_analysis(lengths[normal]),
        "alpha_median_par_tercile_T": dispersion[dispersion["converge"]].groupby("tercile_T")["alpha"].median().to_dict(),
    }
    (out / "verdict.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    j_top, _ = selected[0]
    rootogram(unigram[normal, j_top], np.log(lengths[normal]), alphabet[j_top], out / "rootogramme.png")
    dispersion_plot(table, out / "dispersion_moyenne.png")
    write_run_info(out / "run_info.json", config["seed"], time.perf_counter() - start, ("matplotlib", "numpy", "pandas", "pyyaml", "scipy", "statsmodels"))
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
