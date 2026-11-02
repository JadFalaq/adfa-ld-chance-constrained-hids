"""Étape 7a : description des représentations sur le train. Aucune métrique de classification, test jamais lu."""
import argparse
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hids.data import list_traces  # noqa: E402
from hids.features import TRANSFORMS, build_matrix, mutual_information_scores, select_top, transform_counts  # noqa: E402
from hids.moments import class_moments, regularize, report  # noqa: E402
from hids.ngrams import read_tokens  # noqa: E402
from hids.report import write_run_info  # noqa: E402

N_VALUES = (3, 5, 7)
KS = (20, 50, 100, 200)
RIDGES = (1e-3, 1e-2, 1e-1)
CLASS_NAMES = {0: "Normal", 1: "Attack"}
SPECTRA = (("unigramme", None, None), ("ngramme", 3, 100), ("ngramme", 5, 200), ("ngramme", 7, 200))
COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
INK = "#333333"


def describe(X, y, representation, n, K, K_eff, kind, totals, spectra):
    rows = []
    transformed = transform_counts(X, kind, totals)
    for label, (_, Sigma) in class_moments(transformed, y).items():
        summary = report(Sigma)
        N = int(np.sum(y == label))
        row = {
            "representation": representation, "n": n, "K_demande": K, "K_eff": K_eff, "transformation": kind,
            "classe": CLASS_NAMES[label], "effectif": N, "d_sur_N": K_eff / N, "rang": summary["rank"],
            "conditionnement_avant": summary["condition"],
        }
        for ridge in RIDGES:
            row[f"conditionnement_ridge_{ridge:g}"] = report(regularize(Sigma, "ridge", c=ridge))["condition"]
        rows.append(row)
        if kind == "raw" and (representation, n, K) in SPECTRA:
            spectra[(representation, n, K, CLASS_NAMES[label])] = np.linalg.eigvalsh(Sigma)[::-1]
    return rows


def plot_spectra(spectra, path):
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for axis, name in zip(axes, ("Normal", "Attack")):
        for color, (representation, n, K) in zip(COLORS, SPECTRA):
            values = spectra.get((representation, n, K, name))
            if values is None:
                continue
            positive = values[values > 0]
            label = representation if n is None else f"n={n}, K={K}"
            axis.plot(np.arange(1, len(positive) + 1), positive, color=color, linewidth=2, label=label)
        axis.set_yscale("log")
        axis.set_title(f"Classe {name}", fontsize=10, color=INK)
        axis.set_xlabel("Rang de la valeur propre", fontsize=9, color=INK)
        axis.grid(color="#eeeeee", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=8, colors=INK)
    axes[0].set_ylabel("Valeur propre de Σ (comptes bruts, log)", fontsize=9, color=INK)
    axes[1].legend(fontsize=8, frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()

    start = time.perf_counter()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed = config["seed"]
    data_root = config_path.parent / config["data_root"]
    df = list_traces(data_root, split=config["split"])
    train = df[df["split"] == "train"]
    meta = pd.read_csv(args.outputs / "datasets" / "train_meta.csv")
    if meta["trace_id"].tolist() != train["trace_id"].tolist():
        raise AssertionError("train_meta.csv n'est pas aligné avec l'inventaire des traces")
    y = meta["label_binaire"].to_numpy()
    paths = [data_root / p for p in train["path"]]
    lengths = np.array([len(read_tokens(path)) for path in paths])

    out = args.outputs / "representation"
    out.mkdir(parents=True, exist_ok=True)
    rows, keff_rows, spectra = [], [], {}

    alphabet = sorted({token for path in paths for token in read_tokens(path)})
    X_unigram = build_matrix(paths, [(token,) for token in alphabet], 1)
    for kind in TRANSFORMS:
        rows += describe(X_unigram, y, "unigramme", None, None, len(alphabet), kind, lengths, spectra)

    for n in N_VALUES:
        X = load_npz(args.outputs / "datasets" / f"train_n{n}.npz")
        scores, threshold = mutual_information_scores(X, y, seed)
        print(f"n={n} : seuil IM {threshold:.5f}, {int(np.sum(scores > threshold))} colonnes éligibles sur {X.shape[1]}", flush=True)
        for K in KS:
            indices = select_top(scores, threshold, K)
            keff_rows.append({"n": n, "K": K, "K_eff": len(indices), "colonnes": X.shape[1],
                              "eligibles": int(np.sum(scores > threshold)), "seuil_im": threshold})
            if len(indices) == 0:
                continue
            for kind in TRANSFORMS:
                rows += describe(X[:, indices], y, "ngramme", n, K, len(indices), kind, lengths - n + 1, spectra)

    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False, lineterminator="\n")
    pd.DataFrame(keff_rows).to_csv(out / "k_eff.csv", index=False, lineterminator="\n")
    plot_spectra(spectra, out / "spectres.png")
    write_run_info(out / "run_info.json", seed, time.perf_counter() - start,
                   ("matplotlib", "numpy", "pandas", "pyyaml", "scikit-learn", "scipy"))
    print(f"{len(rows)} lignes -> {out}")


if __name__ == "__main__":
    main()
