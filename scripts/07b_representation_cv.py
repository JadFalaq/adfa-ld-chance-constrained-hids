"""Partie A : diagnostic de rang et CV groupée de class_cal sur le train. Le test n'est jamais lu."""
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
from scipy.sparse import load_npz, save_npz  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hids.data import list_traces  # noqa: E402
from hids.features import build_matrix, permutation_null, select_top  # noqa: E402
from hids.moments import report  # noqa: E402
from hids.montecarlo import grid_fingerprint, run_tasks  # noqa: E402
from hids.ngrams import read_tokens  # noqa: E402
from hids.report import write_run_info  # noqa: E402
from hids.representation_cv import CV_GRID, CV_SMOKE, all_cv_tasks, run_cv_task, shortlist, summarise_folds  # noqa: E402


def rank_rows(X, y, name, n, K, columns):
    rows = []
    dense = X[:, columns].toarray().astype(float)
    for label, class_name in ((0, "Normal"), (1, "Attack")):
        part = dense[y == label]
        variance_zero = part.std(axis=0) == 0
        support = (part != 0).sum(axis=0)
        _, first = np.unique(part, axis=1, return_index=True)
        unique = np.zeros(part.shape[1], dtype=bool)
        unique[first] = True
        kept = unique & ~variance_zero
        rank_after = report(np.atleast_2d(np.cov(part[:, kept], rowvar=False, ddof=1)))["rank"] if kept.sum() > 0 else 0
        rows.append({
            "representation": name, "n": n, "K": K, "classe": class_name, "colonnes": part.shape[1], "effectif": len(part),
            "variance_nulle": int(variance_zero.sum()), "support_lt_5": int((support < 5).sum()),
            "dupliquees": int((~unique).sum()), "colonnes_restantes": int(kept.sum()), "rang_apres_suppression": rank_after,
            "part_nulles_normal": float(((dense[y == 0] != 0).sum(axis=0) == 0).mean()),
            "part_nulles_attack": float(((dense[y == 1] != 0).sum(axis=0) == 0).mean()),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--processes", type=int, default=1)
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--max-tasks", type=int, default=None)
    args = parser.parse_args()

    start = time.perf_counter()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed = config["seed"]
    data_root = config_path.parent / config["data_root"]
    df = list_traces(data_root, split=config["split"])
    train = df[df["split"] == "train"]
    meta = pd.read_csv(args.outputs / "datasets" / "train_meta.csv")
    y = meta["label_binaire"].to_numpy()
    paths = [data_root / p for p in train["path"]]

    out = args.outputs / "representation_cv"
    out.mkdir(parents=True, exist_ok=True)
    lengths = np.array([len(read_tokens(path)) for path in paths])
    alphabet = sorted({token for path in paths for token in read_tokens(path)})
    unigram = build_matrix(paths, [(token,) for token in alphabet], 1)
    np.save(out / "lengths.npy", lengths)
    save_npz(out / "unigram.npz", unigram)
    (out / "alphabet.json").write_text(json.dumps(alphabet), encoding="utf-8")

    grid = CV_SMOKE if args.smoke else CV_GRID
    if not args.smoke:
        rows = rank_rows(unigram, y, "unigramme", None, None, np.arange(unigram.shape[1]))
        eligible_rows = []
        for n in config["n_values"]:
            X = load_npz(args.outputs / "datasets" / f"train_n{n}.npz").tocsr()
            scores, perm_max, perm_mean = permutation_null(X, y, np.random.SeedSequence([seed, n]))
            eligible_rows.append({"n": n, "colonnes": X.shape[1], "eligibles": int((scores > perm_max).sum())})
            for K in (20, 50, 100, 200):
                columns = select_top(scores, perm_max, perm_mean, K)
                rows += rank_rows(X, y, "ngramme", n, K, columns)
                eligible_rows[-1][f"K_eff_{K}"] = len(columns)
        rank = pd.DataFrame(rows)
        rank["rang_ok"] = rank["rang_apres_suppression"] >= 0.9 * np.minimum(rank["colonnes_restantes"], rank["effectif"] - 1)
        (args.outputs / "representation").mkdir(exist_ok=True)
        rank.to_csv(args.outputs / "representation" / "rank_diag.csv", index=False, lineterminator="\n")
        pd.DataFrame(eligible_rows).to_csv(args.outputs / "representation" / "k_eff.csv", index=False, lineterminator="\n")
        share = float(rank["rang_ok"].mean())
        e9 = {"part": share, "confirme": share >= 0.8}
        print(f"E9 : {share:.3f}", flush=True)

    keyed = all_cv_tasks(grid, args.outputs, seed)
    records_path = out / ("raw_smoke.jsonl" if args.smoke else "raw.jsonl")
    fingerprint = grid_fingerprint(json.loads(json.dumps(grid, default=str)), seed)
    run_tasks(keyed, run_cv_task, records_path, fingerprint, args.processes, args.max_tasks)
    records = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines()[1:]]
    if len(records) < len(keyed):
        print("Interrompu volontairement : relancer pour reprendre.")
        return
    records.sort(key=lambda record: str(record["key"]))
    folds = pd.DataFrame([row for record in records for row in record["rows"]])
    pooled = pd.DataFrame([row for record in records for row in record["pooled"]])
    suffix = "_smoke" if args.smoke else ""
    folds.to_csv(out / f"folds{suffix}.csv", index=False, lineterminator="\n")
    pooled.to_csv(out / f"pooled{suffix}.csv", index=False, lineterminator="\n")
    summary = summarise_folds(folds)
    summary.to_csv(out / f"summary{suffix}.csv", index=False, lineterminator="\n")
    best, top = shortlist(summary)
    top.to_csv(out / f"top5{suffix}.csv", index=False, lineterminator="\n")
    choice = {
        "representation": best["representation"], "n": None if pd.isna(best["n"]) else int(best["n"]),
        "K": None if pd.isna(best["K"]) else int(best["K"]), "transformation": best["transformation"],
        "standardisation": bool(best["standardisation"]), "support_min": int(best["support_min"]),
        "score": float(best["score"]), "ridge_c": 0.01, "C": 100.0, "fit_fraction": 0.5,
    }
    (out / f"shortlist{suffix}.json").write_text(json.dumps(choice, indent=2, ensure_ascii=False), encoding="utf-8")
    verdict = {"shortlist": choice}
    if not args.smoke:
        keys = ["representation", "n", "K", "transformation", "support_min", "p", "regle"]
        wide = summary.pivot_table(index=keys, columns="standardisation", values="conditionnement", dropna=False)
        ratio = float((wide[False] / wide[True]).median())
        verdict["E9"] = e9
        verdict["E10"] = {"ratio_median": ratio, "confirme": ratio >= 10}
        (out / "verdict.json").write_text(json.dumps(verdict, indent=2, ensure_ascii=False), encoding="utf-8")
    write_run_info(out / "run_info.json", seed, time.perf_counter() - start, ("clarabel", "cvxpy", "numpy", "pandas", "pyyaml", "scikit-learn", "scipy"))
    print(json.dumps(choice, ensure_ascii=False))


if __name__ == "__main__":
    main()
