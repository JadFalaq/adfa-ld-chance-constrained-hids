"""Partie H : extensions EXPLORATOIRES sur le train. Le test n'est jamais lu."""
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
from scipy.sparse import csr_matrix  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hids.data import list_traces  # noqa: E402
from hids.extensions import fit_insertion_robust, insert_calls, mean_pairwise_angle, output_ratio, risk_coverage, window_matrix  # noqa: E402
from hids.models import ChanceConstrainedClassifier as Model  # noqa: E402
from hids.moments import class_moments, regularize, report  # noqa: E402
from hids.montecarlo import key_rng  # noqa: E402
from hids.ngrams import read_tokens  # noqa: E402
from hids.pipeline import fit_preprocessor  # noqa: E402
from hids.report import write_run_info  # noqa: E402
from hids.representation_cv import _load, outer_folds  # noqa: E402
from hids.training import recall_at_threshold, threshold_at_fpr  # noqa: E402

LABEL = "exploratoire"
KAPPAS = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
BUDGETS = (0.01, 0.05, 0.10)
RIDGES = tuple(10.0**power for power in range(-8, 1))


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
    data_root = config_path.parent / config["data_root"]
    frame = list_traces(data_root, split=config["split"])
    train_frame = frame[frame["split"] == "train"]
    name = "shortlist_smoke.json" if args.smoke else "shortlist.json"
    choice = json.loads((args.outputs / "representation_cv" / name).read_text(encoding="utf-8"))
    if choice["n"] is not None:
        print("Extensions écrites pour l'unigramme : représentation unigramme utilisée quand même.")
    meta, y, groups, X_ngram, _ = _load(str(args.outputs), choice["n"])
    _, _, _, X, totals = _load(str(args.outputs), None)
    alphabet = json.loads((args.outputs / "representation_cv" / "alphabet.json").read_text(encoding="utf-8"))
    traces = [read_tokens(data_root / path) for path in train_frame["path"]]
    folds = outer_folds(meta, groups, seed)
    out = args.outputs / "extensions"
    out.mkdir(parents=True, exist_ok=True)
    ridges = (1e-6, 1e-2) if args.smoke else RIDGES
    budgets = (0.05,) if args.smoke else BUDGETS

    def preprocess(train):
        return fit_preprocessor(X[train], (y[train] == 1).astype(int), totals[train], None, "log1p", False, 1, seed)

    ratios, labels = [], []
    drop_rows = []
    robust_rows = []
    for fold, (train, val) in enumerate(folds):
        pre = preprocess(train)
        Z_t = pre.transform(X[train], totals[train])
        model = Model("class", C=100.0, p=0.9, ridge_c=1e-2).fit(Z_t, y[train])
        svc = Model("svc", C=100.0).fit(Z_t, y[train])
        columns = pre.columns
        for index in val:
            windows = window_matrix(traces[index], alphabet)[:, columns]
            ratios.append(output_ratio(np.log1p(windows), model.w_, model.b_))
            labels.append(y[index])
        val_normal = val[y[val] == -1]
        val_attack = val[y[val] == 1]
        train_normal = train[y[train] == -1]
        rng = key_rng(seed, "insertion", fold)
        attacked = {}
        for budget in budgets:
            modified = [insert_calls(traces[i], traces[int(rng.choice(train_normal))], budget, rng) for i in val_attack]
            attacked[budget] = build_matrix_from_lists(modified, alphabet)
        Z_normal, Z_attack = pre.transform(X[val_normal], totals[val_normal]), pre.transform(X[val_attack], totals[val_attack])
        for model_name, candidate in (("class", model), ("svc", svc)):
            threshold = threshold_at_fpr(candidate.decision_function(Z_normal))
            drop_rows.append({"statut": LABEL, "modele": model_name, "pli": fold, "budget": 0.0, "rappel": recall_at_threshold(candidate.decision_function(Z_attack), threshold)})
            for budget, matrix in attacked.items():
                lengths = np.array(matrix.sum(axis=1)).ravel()
                drop_rows.append({"statut": LABEL, "modele": model_name, "pli": fold, "budget": budget,
                                  "rappel": recall_at_threshold(candidate.decision_function(pre.transform(matrix, lengths)), threshold)})
        raw = X[train][:, columns].toarray().astype(float)
        for budget in (0.0, *budgets):
            counts = budget * float(np.median(totals[train]))
            w, b, objective = fit_insertion_robust(raw, y[train], counts, ridge_c=1e-2)
            raw_val = X[val][:, columns].toarray().astype(float)
            scores = raw_val @ w + b
            threshold = threshold_at_fpr(scores[y[val] == -1])
            robust_rows.append({"statut": LABEL, "pli": fold, "budget": budget, "objectif": objective, "norme_w": float(np.linalg.norm(w)),
                                "rappel_fpr1": recall_at_threshold(scores[y[val] == 1], threshold)})

    risk = pd.DataFrame(risk_coverage(ratios, labels, KAPPAS)).assign(statut=LABEL)
    risk.to_csv(out / "risque_couverture.csv", index=False, lineterminator="\n")
    drops = pd.DataFrame(drop_rows)
    drops.to_csv(out / "insertion_simulee.csv", index=False, lineterminator="\n")
    robust = pd.DataFrame(robust_rows)
    robust.to_csv(out / "insertion_robuste.csv", index=False, lineterminator="\n")

    sweep = []
    for ridge in ridges:
        directions, conditions, S_minus, S_plus, recalls, degenerate, failed = [], [], [], [], [], 0, 0
        for train, val in folds:
            pre = preprocess(train)
            Z_t, Z_v = pre.transform(X[train], totals[train]), pre.transform(X[val], totals[val])
            try:
                model = Model("class", C=100.0, p=0.9, ridge_c=ridge).fit(Z_t, y[train])
            except RuntimeError:
                failed += 1
                continue
            if np.linalg.norm(model.w_) < 1e-6:
                degenerate += 1
                continue
            full = np.zeros(X.shape[1])
            full[pre.columns] = model.w_
            directions.append(full)
            conditions += [report(regularize(Sigma, "ridge", c=ridge))["condition"] for _, Sigma in class_moments(Z_t, y[train]).values()]
            margin = model.margin_satisfaction(Z_v, y[val])
            S_minus.append(margin[-1])
            S_plus.append(margin[1])
            scores = model.decision_function(Z_v)
            recalls.append(recall_at_threshold(scores[y[val] == 1], threshold_at_fpr(scores[y[val] == -1])))
        sweep.append({"statut": LABEL, "ridge_c": ridge, "plis_degeneres": degenerate, "plis_non_optimaux": failed, "conditionnement_median": float(np.median(conditions)) if conditions else float("nan"),
                      "S_normal": float(np.mean(S_minus)) if S_minus else float("nan"), "S_attack": float(np.mean(S_plus)) if S_plus else float("nan"),
                      "rappel_fpr1": float(np.mean(recalls)) if recalls else float("nan"),
                      "angle_moyen_rad": mean_pairwise_angle(directions) if len(directions) > 1 else float("nan")})
    sweep = pd.DataFrame(sweep)
    sweep.to_csv(out / "balayage_ridge.csv", index=False, lineterminator="\n")
    write_run_info(out / "run_info.json", seed, time.perf_counter() - start, ("clarabel", "cvxpy", "numpy", "pandas", "pyyaml", "scipy"))
    print(risk.round(3).to_string(index=False))
    print(drops.groupby(["modele", "budget"])["rappel"].mean().round(3).to_string())
    print(robust.groupby("budget")[["objectif", "norme_w", "rappel_fpr1"]].mean().round(3).to_string())
    print(sweep.drop(columns="statut").round(4).to_string(index=False))


def build_matrix_from_lists(sequences, alphabet):
    position = {call: index for index, call in enumerate(alphabet)}
    matrix = np.zeros((len(sequences), len(alphabet)))
    for row, tokens in enumerate(sequences):
        for call in tokens:
            if call in position:
                matrix[row, position[call]] += 1
    return csr_matrix(matrix)


if __name__ == "__main__":
    main()
