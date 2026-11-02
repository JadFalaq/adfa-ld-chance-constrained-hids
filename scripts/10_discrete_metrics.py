"""Partie D : métriques discrètes et divergences, sur le train seulement."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy.sparse import csr_matrix, load_npz  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hids.data import ATTACK_CLASSES, NORMAL_CLASS, list_traces  # noqa: E402
from hids.metrics_discrete import (  # noqa: E402
    class_given_call, gram_spectrum, hellinger, information_weights, js_divergence, kl_divergence, pairwise, smooth, unit_edit_distance,
    vdm_matrix, weighted_edit_distance,
)
from hids.montecarlo import key_rng  # noqa: E402
from hids.ngrams import read_tokens  # noqa: E402
from hids.report import write_run_info  # noqa: E402

GAMMAS = (0.1, 1.0, 10.0)
W = 76
RISK = 0.01


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    start = time.perf_counter()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed = config["seed"]
    n_pairs, n_gram = (50, 30) if args.smoke else (2000, 500)
    data_root = config_path.parent / config["data_root"]
    df = list_traces(data_root, split=config["split"])
    train = df[df["split"] == "train"].reset_index(drop=True)
    folder = args.outputs / "representation_cv"
    counts = load_npz(folder / "unigram.npz").toarray().astype(float)
    alphabet = np.array(json.loads((folder / "alphabet.json").read_text(encoding="utf-8")))
    classes = train["class"].to_numpy()
    is_normal = classes == NORMAL_CLASS
    labels = (*ATTACK_CLASSES, NORMAL_CLASS)
    by_class = np.column_stack([counts[classes == label].sum(axis=0) for label in labels])

    out = args.outputs / "discrete"
    out.mkdir(parents=True, exist_ok=True)
    conditional = class_given_call(by_class)
    vdm1, vdm2 = vdm_matrix(conditional, 1), vdm_matrix(conditional, 2)
    pd.DataFrame(vdm1, index=alphabet, columns=alphabet).to_csv(out / "vdm_q1.csv", lineterminator="\n")
    pd.DataFrame(vdm2, index=alphabet, columns=alphabet).to_csv(out / "vdm_q2.csv", lineterminator="\n")
    weights = information_weights(csr_matrix((counts > 0).astype(float)), (~is_normal).astype(int), np.random.SeedSequence([seed, 10]))
    pd.DataFrame({"appel": alphabet, "poids_im": weights}).to_csv(out / "poids_im.csv", index=False, lineterminator="\n")

    position = {call: index for index, call in enumerate(alphabet)}
    rng = key_rng(seed, "fenetres")
    long_enough = [i for i, p in enumerate(train["path"]) if len(read_tokens(data_root / p)) >= W]

    def draw_window(index):
        tokens = read_tokens(data_root / train["path"][index])
        begin = int(rng.integers(len(tokens) - W + 1))
        return np.array([position[t] for t in tokens[begin : begin + W]])

    edit_rows = []
    for _ in range(n_pairs):
        i, j = rng.choice(long_enough, size=2, replace=False)
        a, b = draw_window(i), draw_window(j)
        edit_rows.append({"unitaire": unit_edit_distance(a.tolist(), b.tolist()), "vdm_q1": weighted_edit_distance(a, b, vdm1),
                          "meme_classe": classes[i] == classes[j], "deux_normales": bool(is_normal[i] and is_normal[j])})
    edits = pd.DataFrame(edit_rows)
    edits.to_csv(out / "edition_paires.csv", index=False, lineterminator="\n")

    P = smooth(counts)
    rng = key_rng(seed, "gram")
    sample = np.sort(rng.choice(len(P), size=min(n_gram, len(P)), replace=False))
    distances = {
        "js": pairwise(js_divergence, P[sample]),
        "hellinger": pairwise(hellinger, P[sample]),
        "kl_lissee": pairwise(kl_divergence, P[sample]),
    }
    windows = [draw_window(i) for i in long_enough[: n_gram]] if args.smoke else [draw_window(i) for i in rng.choice(long_enough, size=n_gram, replace=False)]
    size = len(windows)
    edit_matrix = np.zeros((size, size))
    for i in range(size):
        for j in range(i + 1, size):
            edit_matrix[i, j] = edit_matrix[j, i] = weighted_edit_distance(windows[i], windows[j], vdm1)
    distances["edition_vdm_fenetres"] = edit_matrix
    spectra = []
    for name, matrix in distances.items():
        for gamma in GAMMAS:
            low, high = gram_spectrum(matrix, gamma)
            spectra.append({"distance": name, "gamma": gamma, "valeur_propre_min": low, "valeur_propre_max": high, "min_relative": low / high})
    spectra = pd.DataFrame(spectra)
    spectra.to_csv(out / "gram_spectres.csv", index=False, lineterminator="\n")

    normal_index, attack_index = np.flatnonzero(is_normal), np.flatnonzero(~is_normal)
    rng = key_rng(seed, "bruit")
    pairs = rng.choice(normal_index, size=(n_pairs, 2))
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    null_pairs = js_divergence(P[pairs[:, 0]], P[pairs[:, 1]])
    pool = counts[is_normal].sum(axis=0)
    pool = pool / pool.sum()
    T = int(np.median(counts[is_normal].sum(axis=1)))
    null_multinomial = js_divergence(smooth(rng.multinomial(T, pool, size=n_pairs)), smooth(rng.multinomial(T, pool, size=n_pairs)))
    attack_vs_normal = js_divergence(P[attack_index], P[rng.choice(normal_index, size=len(attack_index))])
    threshold_pairs = float(np.quantile(null_pairs, 1 - RISK))
    threshold_multinomial = float(np.quantile(null_multinomial, 1 - RISK))
    verdict = {
        "identifiant_programme": "aucun dans les noms de fichiers (UTD-xxxx, UAD-famille-dossier-i) : analyse par programme impossible sur ADFA-LD",
        "alpha_lissage": 1.0,
        "seuil_js_paires_normales": threshold_pairs,
        "seuil_js_multinomial_T_fixe": threshold_multinomial,
        "T_median": T,
        "attaques_au_dessus_seuil_paires": float((attack_vs_normal > threshold_pairs).mean()),
        "attaques_au_dessus_seuil_multinomial": float((attack_vs_normal > threshold_multinomial).mean()),
        "normales_au_dessus_seuil_multinomial": float((null_pairs > threshold_multinomial).mean()),
        "appels_poids_positif": int((weights > 0).sum()),
        "edition_mediane_unitaire": float(edits["unitaire"].median()),
        "edition_mediane_vdm": float(edits["vdm_q1"].median()),
    }
    (out / "verdict.json").write_text(json.dumps(verdict, indent=2, ensure_ascii=False), encoding="utf-8")
    write_run_info(out / "run_info.json", seed, time.perf_counter() - start, ("numpy", "pandas", "pyyaml", "rapidfuzz", "scipy"))
    print(json.dumps(verdict, ensure_ascii=False, indent=1))
    print(spectra.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
