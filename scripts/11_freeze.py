"""Partie G : verrouille le pré-enregistrement. Refuse sans docs/USER_APPROVAL.txt ou si l'arbre git n'est pas propre."""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

from hids.report import write_run_info  # noqa: E402
from hids.seal import sha256_file  # noqa: E402

FILES = (
    "docs/prereg.md",
    "config.yaml",
    "outputs/datasets/train_meta.csv",
    "outputs/splits/validation_normals_split.json",
    "outputs/representation_cv/shortlist.json",
    "outputs/representation_cv/alphabet.json",
    "outputs/models/MANIFEST.json",
)


def git_state(root):
    status = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=True).stdout
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
    return status.strip(), commit


def freeze(root):
    root = Path(root)
    if not (root / "docs" / "USER_APPROVAL.txt").is_file():
        raise SystemExit("Refusé : docs/USER_APPROVAL.txt n'existe pas. C'est l'utilisateur qui le crée.")
    status, commit = git_state(root)
    if status:
        raise SystemExit("Refusé : l'arbre git n'est pas propre.")
    entries = {name: sha256_file(root / name) for name in FILES}
    manifest = json.loads((root / "outputs/models/MANIFEST.json").read_text(encoding="utf-8"))
    for row in manifest:
        relative = f"outputs/models/{row['fichier']}"
        entries[relative] = sha256_file(root / relative)
    lock = {"fichiers": entries, "git": commit, "sha256_verrou": hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()}
    path = root / "docs" / "prereg.lock.json"
    path.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=None, help="pour la graine de run_info.json ; par défaut <root>/config.yaml")
    args = parser.parse_args()
    start = time.perf_counter()
    path = freeze(args.root)
    # Écrit après le verrou, dans outputs/ (ignoré par git) : le verrou et l'arbre git ne changent pas.
    config = yaml.safe_load((args.config or args.root / "config.yaml").read_text(encoding="utf-8"))
    out = args.root / "outputs" / "freeze"
    out.mkdir(parents=True, exist_ok=True)
    write_run_info(out / "run_info.json", config["seed"], time.perf_counter() - start, ("pyyaml",))
    print(f"Verrou écrit : {path.name}")


if __name__ == "__main__":
    main()
