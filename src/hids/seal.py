"""Garde-fou du test : seule porte de lecture des matrices et métadonnées de test."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from scipy.sparse import load_npz

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"
PREREG_LOCK = ROOT / "docs" / "prereg.lock.json"
PURPOSES = ("assignment", "exploratory", "final")


def _log(outputs, purpose, n, grouping, file_hash, allowed, reason=None):
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "purpose": purpose,
        "n": n,
        "grouping": grouping,
        "sha256": file_hash,
        "allowed": allowed,
    }
    if reason is not None:
        entry["reason"] = reason
    outputs.mkdir(parents=True, exist_ok=True)
    with (outputs / "seal_log.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


def previous_accesses(n, purpose, grouping="category", outputs=OUTPUTS):
    """Nombre d'ouvertures déjà consignées du test pour ce n et ce purpose."""
    log = Path(outputs) / "seal_log.jsonl"
    if not log.is_file():
        return 0
    entries = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    return sum(
        e["allowed"] and e["n"] == n and e["purpose"] == purpose and e["grouping"] == grouping
        for e in entries
    )


def load_test(n, purpose, grouping="category", outputs=OUTPUTS, reason=None):
    """Renvoie (X_test, meta_test) et consigne l'appel, y compris s'il est refusé.

    `reason` motive une réouverture et est écrit dans le journal.
    """
    outputs = Path(outputs)
    if purpose not in PURPOSES:
        _log(outputs, purpose, n, grouping, None, False)
        raise ValueError(f"Purpose inconnu : {purpose!r} (attendus : {', '.join(PURPOSES)})")
    if purpose == "final" and not PREREG_LOCK.is_file():
        _log(outputs, purpose, n, grouping, None, False)
        raise PermissionError(f"purpose='final' refusé : {PREREG_LOCK.name} n'existe pas")

    folder = outputs / "datasets"
    if grouping != "category":
        folder = folder / grouping
    matrix_path = folder / f"test_n{n}.npz"
    file_hash = hashlib.sha256(matrix_path.read_bytes()).hexdigest()
    _log(outputs, purpose, n, grouping, file_hash, True, reason)
    return load_npz(matrix_path), pd.read_csv(folder / "test_meta.csv")
