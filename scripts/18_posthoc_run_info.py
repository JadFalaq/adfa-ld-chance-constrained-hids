"""Traçabilité reconstituée A POSTERIORI des exécutions réelles de 11_freeze.py et 13_final_eval.py (2026-11-28).

Ces deux exécutions n'ont pas écrit de run_info.json. Ce script en reconstitue un à partir de sources vérifiables :
commits des tags git, horodatages du journal du scellé, graine de config.yaml. Les versions des paquets sont celles
installées au moment de la reconstitution (requirements.txt figé, .venv inchangé depuis) : elles ne sont pas une
mesure prise pendant l'exécution. La durée n'a pas été mesurée. Rien n'est rejoué, aucun fichier verrouillé n'est lu
autrement qu'en lecture.
"""
import argparse
import json
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PACKAGES = ("clarabel", "cvxpy", "numpy", "pandas", "pyyaml", "scikit-learn", "scipy")
NOTE = "reconstitué a posteriori : versions actuelles (requirements.txt figé), durée non mesurée"


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def reconstruct(outputs, config_path):
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    entries = [json.loads(line) for line in (outputs / "seal_log.jsonl").read_text(encoding="utf-8").splitlines()]
    opening = [e for e in entries if e["purpose"] == "final" and e["allowed"] and "event" not in e]
    cache = [e for e in entries if e.get("event") == "cache"]
    lock = json.loads((ROOT / "docs" / "prereg.lock.json").read_text(encoding="utf-8"))
    common = {"python": platform.python_version(), "versions": {name: version(name) for name in PACKAGES},
              "seed": config["seed"], "duration_s": None, "statut": NOTE}
    freeze = {**common, "script": "scripts/11_freeze.py", "git_hash_arbre_gele": lock["git"],
              "git_hash_commit_du_verrou": git("rev-parse", "prereg-v1^{commit}"),
              "date_commit_du_verrou": git("log", "-1", "--format=%cI", "prereg-v1"), "sha256_verrou": lock["sha256_verrou"]}
    final = {**common, "script": "scripts/13_final_eval.py --final", "git_hash_au_lancement": git("rev-parse", "prereg-v1^{commit}"),
             "git_hash_commit_des_resultats": git("rev-parse", "final-v1^{commit}"),
             "date_ouverture_journal": opening[0]["timestamp"] if len(opening) == 1 else None,
             "ouvertures_final": len(opening), "sha256_cache": cache[0]["sha256"] if len(cache) == 1 else None}
    return freeze, final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    freeze, final = reconstruct(args.outputs, args.config)
    for folder, payload in (("freeze", freeze), ("final", final)):
        target = args.outputs / folder
        target.mkdir(parents=True, exist_ok=True)
        (target / "run_info_a_posteriori.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"freeze": freeze, "final": final}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
