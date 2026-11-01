"""Étape 3 : CV groupée sur le train (lex et support), puis test unique de la variante lex.

Tous les résultats de CV sont écrits avant la première ouverture du test.
"""
import argparse
import os
import sys
import time
from pathlib import Path

# BLAS multithread rend LogisticRegression plus de 15 fois plus lente sur ces matrices creuses.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy.sparse import load_npz  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hids import seal  # noqa: E402
from hids.baselines import check_dataset, cross_validate, fit_recording_warnings, make_models  # noqa: E402
from hids.data import ATTACK_CLASSES, NORMAL_CLASS  # noqa: E402
from hids.evaluate import classification_summary, confusion  # noqa: E402
from hids.report import write_run_info  # noqa: E402

LABELS = (*ATTACK_CLASSES, NORMAL_CLASS)
EXPECTED_TRAIN = {
    "Adduser": 56, "Hydra_FTP": 115, "Hydra_SSH": 117, "Java_Meterpreter": 84,
    "Meterpreter": 55, "Web_Shell": 78, "Normal": 833,
}
EXPECTED_TEST = {
    "Adduser": 35, "Hydra_FTP": 47, "Hydra_SSH": 59, "Java_Meterpreter": 40,
    "Meterpreter": 20, "Web_Shell": 40, "Normal": 4372,
}
VARIANTS = {"lex": "datasets", "support": "datasets_support"}


def load_train(outputs, variant, n):
    folder = outputs / VARIANTS[variant]
    meta = pd.read_csv(folder / "train_meta.csv")
    matrix = load_npz(folder / f"train_n{n}.npz")
    check_dataset(matrix, meta, EXPECTED_TRAIN)
    return matrix, meta


def run_cv(outputs, n_values, seed):
    rows = []
    for n in n_values:
        for variant in VARIANTS:
            matrix, meta = load_train(outputs, variant, n)
            for name in make_models(seed):
                scores = cross_validate(lambda: make_models(seed)[name], matrix, meta, seed)
                rows.append({"n": n, "tie_break": variant, "model": name, "features": matrix.shape[1], **scores})
                print(f"CV n={n} {variant} {name} : bal-acc {scores['cv_balanced_accuracy']:.4f}", flush=True)
    return pd.DataFrame(rows)


def run_test(outputs, out, n, seed, save_predictions=False, reason=None):
    """Entraîne tout avant d'ouvrir le test : une erreur d'entraînement ne consomme pas l'accès.

    Avec `reason` (réouverture), les matrices de confusion existantes sont comparées, jamais réécrites.
    """
    train, meta = load_train(outputs, "lex", n)
    y_train = meta["classe"].to_numpy()
    models = make_models(seed)
    fit_warnings = {name: fit_recording_warnings(model, train, y_train) for name, model in models.items()}

    test, test_meta = seal.load_test(n, purpose="assignment", outputs=outputs, reason=reason)
    check_dataset(test, test_meta, EXPECTED_TEST, n_columns=train.shape[1])
    y_test = test_meta["classe"].to_numpy()

    rows, predictions = [], []
    for name, model in models.items():
        pred = model.predict(test)
        predictions.append(
            pd.DataFrame(
                {
                    "n": n,
                    "model": name,
                    "trace_id": test_meta["trace_id"],
                    "classe": y_test,
                    "dossier": test_meta["dossier"],
                    "prediction": pred,
                }
            )
        )
        rows.append(
            {
                "n": n,
                "model": name,
                "features": train.shape[1],
                **classification_summary(y_test, pred, LABELS),
                "fit_warnings": ";".join(fit_warnings[name]),
            }
        )
        table = pd.DataFrame(confusion(y_test, pred, LABELS), index=LABELS, columns=LABELS)
        path = out / f"confusion_n{n}_{name}.csv"
        if reason is None:
            table.to_csv(path, index_label="vrai\\predit", lineterminator="\n")
        elif not pd.read_csv(path, index_col=0).rename_axis(None).equals(table):
            raise SystemExit(f"Matrice de confusion différente pour n={n}, {name} : arrêt, rien n'est sauvegardé.")
    if save_predictions:
        pd.concat(predictions).to_csv(out / f"predictions_n{n}.csv", index=False, lineterminator="\n")
    return rows


def write_report(path, cv, test):
    lines = [
        "# Volet A : classifieurs du devoir",
        "",
        "Fichier généré par `scripts/03_assignment_classifiers.py`.",
        "",
        "Hyperparamètres fixés a priori. Le test n'a servi ni à choisir n ni à choisir un modèle : ces tables ne désignent pas de meilleur modèle.",
        "",
    ]
    lex = cv[cv["tie_break"] == "lex"].set_index(["n", "model"])["cv_balanced_accuracy"]
    support = cv[cv["tie_break"] == "support"].set_index(["n", "model"])["cv_balanced_accuracy"]
    for n, group in test.groupby("n", sort=True):
        lines += [
            f"## n = {n}",
            "",
            "| Modèle | CV bal-acc lex | CV bal-acc support | Test accuracy | Test bal-acc | DR [IC 95 %] | FPR [IC 95 %] |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for _, r in group.iterrows():
            lines.append(
                f"| {r['model']} | {lex[(n, r['model'])]:.4f} | {support[(n, r['model'])]:.4f} "
                f"| {r['accuracy']:.4f} | {r['balanced_accuracy']:.4f} "
                f"| {r['dr']:.4f} [{r['dr_low']:.4f}, {r['dr_high']:.4f}] "
                f"| {r['fpr']:.4f} [{r['fpr_low']:.4f}, {r['fpr_high']:.4f}] |"
            )
        lines.append("")
    lines += [
        "## Limites",
        "",
        "- Test très déséquilibré : 4372 normales contre 241 attaques. « Toujours Normal » atteint déjà 94,78 % d'accuracy.",
        "- Les IC de Clopper-Pearson traitent chaque trace comme indépendante. Les 241 attaques viennent de 18 dossiers : l'IC du DR est donc probablement trop étroit.",
        "- Le rappel par famille est descriptif (20 à 59 traces, 3 dossiers par famille).",
        "- Les features sont sélectionnées sur tout le train, avant le découpage de la CV : les scores de CV peuvent être optimistes.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--n", type=int, nargs="+", default=None)
    parser.add_argument("--cv-only", action="store_true", help="n'ouvre pas le test")
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument(
        "--reopen-reason",
        help="autorise une nouvelle lecture du test, consignée : pas de CV, aucun résultat existant réécrit",
    )
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()

    start = time.perf_counter()
    config = yaml.safe_load(args.config.resolve().read_text(encoding="utf-8"))
    n_values = sorted(args.n or config["n_values"])
    seed = config["seed"]

    if args.reopen_reason:
        out = args.outputs / "baselines"
        for n in n_values:
            run_test(args.outputs, out, n, seed, args.save_predictions, args.reopen_reason)
            print(f"n={n} : matrices de confusion identiques")
        write_run_info(
            out / "run_info_reopen.json", seed, time.perf_counter() - start,
            ("numpy", "pandas", "pyyaml", "scikit-learn", "scipy"),
        )
        return

    if not args.cv_only:
        for n in n_values:
            if seal.previous_accesses(n, "assignment", outputs=args.outputs):
                raise SystemExit(f"Test déjà ouvert pour n={n} (purpose=assignment) : relance refusée.")

    out = args.outputs / "baselines"
    out.mkdir(parents=True, exist_ok=True)
    cv = run_cv(args.outputs, n_values, seed)
    cv.to_csv(out / "results_cv.csv", index=False, lineterminator="\n")

    if not args.cv_only:
        rows = []
        for n in n_values:
            rows += run_test(args.outputs, out, n, seed, args.save_predictions)
        test = pd.DataFrame(rows)
        test.to_csv(out / "results_test.csv", index=False, lineterminator="\n")
        write_report(ROOT / "docs" / "assignment_report.md", cv, test)

    write_run_info(
        out / "run_info.json", seed, time.perf_counter() - start,
        ("numpy", "pandas", "pyyaml", "scikit-learn", "scipy"),
    )
    print(f"Résultats -> {out}")


if __name__ == "__main__":
    main()
