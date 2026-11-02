"""Enchaîne le pipeline. --smoke : mini-arborescence, dossier de sortie à part. --final exige le verrou de l'étape 11."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
MINI_CONFIG = ROOT / "tests" / "data_mini" / "config.yaml"
# L'étape 3 et la partie F ont déjà consulté le test : elles ne sont pas relancées ici.
REPRODUCE = (
    ("00_audit_data.py",), ("01_count_ngrams.py", "--n", "3", "5", "7"), ("01b_compare_legacy.py",),
    ("02_build_datasets.py", "--n", "3", "5", "7"), ("02_build_datasets.py", "--n", "3", "5", "7", "--tie-break", "support"),
    ("04b_calibrate_simulators.py",), ("06_montecarlo.py", "--processes", "8"), ("06c_montecarlo_hd.py", "--processes", "8"),
    ("06d_montecarlo_cal.py", "--processes", "8"), ("07a_split.py",), ("07a_groups.py",), ("07a_representation.py",),
    ("07b_representation_cv.py", "--processes", "8"), ("08_counting_models.py",), ("09_score_diagnostics.py",), ("10_discrete_metrics.py",),
    ("12_train_real.py", "--processes", "8"), ("14_extensions.py",), ("16_report.py",),
)
SMOKE = (
    ("02_build_datasets.py", "--n", "3"), ("07a_split.py",), ("07a_groups.py",), ("07b_representation_cv.py", "--smoke"),
    ("08_counting_models.py", "--smoke"), ("09_score_diagnostics.py", "--smoke"), ("10_discrete_metrics.py", "--smoke"),
    ("12_train_real.py", "--smoke"), ("14_extensions.py", "--smoke"), ("16_report.py",),
)


def run(step, extra):
    command = [sys.executable, str(SCRIPTS / step[0]), *step[1:], *extra]
    print("->", step[0], flush=True)
    subprocess.run(command, check=True, cwd=ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--final", action="store_true", help="ouvre le test scellé, exige docs/prereg.lock.json")
    parser.add_argument("--outputs", type=Path, default=None, help="dossier de sortie du mode --smoke")
    parser.add_argument("--index", type=Path, default=None)
    args = parser.parse_args()
    if args.smoke:
        if args.outputs is None or args.final:
            raise SystemExit("--smoke demande --outputs, et n'accepte pas --final")
        index = args.index or args.outputs / "RESULTATS_INDEX.md"
        for step in SMOKE:
            extra = ["--config", str(MINI_CONFIG), "--outputs", str(args.outputs)]
            if step[0] == "16_report.py":
                extra += ["--index", str(index)]
            run(step, extra)
        run(("13_final_eval.py", "--dry-run"), [])
        return
    if args.final:
        if not (ROOT / "docs" / "prereg.lock.json").is_file():
            raise SystemExit("--final exige docs/prereg.lock.json : lancer d'abord scripts/11_freeze.py")
        run(("13_final_eval.py", "--final"), [])
        return
    for step in REPRODUCE:
        run(step, [])


if __name__ == "__main__":
    main()
