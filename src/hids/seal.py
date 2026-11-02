"""Garde-fou du test : seule porte de lecture des matrices et métadonnées de test."""
import hashlib
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import load_npz

from hids.data import NORMAL_CLASS

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"
PREREG_LOCK = ROOT / "docs" / "prereg.lock.json"
PURPOSES = ("assignment", "exploration", "final")
SPLIT_FILE = Path("splits") / "validation_normals_split.json"


def _list_hash(ids):
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def split_validation_normals(trace_ids, seed, exploration_size, sealed_size):
    """D11 : découpe les identifiants, sans lire les traces. Listes triées et hash de chacune.

    Limite : sans identifiant de session, des quasi-doublons peuvent exister entre les deux moitiés.
    """
    ordered = sorted(trace_ids)
    if len(set(ordered)) != len(ordered) or len(ordered) != exploration_size + sealed_size:
        raise ValueError(f"{len(ordered)} identifiants, {exploration_size} + {sealed_size} attendus")
    chosen = np.random.default_rng(seed).permutation(len(ordered))[:exploration_size]
    in_exploration = np.zeros(len(ordered), dtype=bool)
    in_exploration[chosen] = True
    exploration = [t for t, kept in zip(ordered, in_exploration) if kept]
    sealed = [t for t, kept in zip(ordered, in_exploration) if not kept]
    return {
        "seed": seed,
        "exploration": exploration,
        "sealed": sealed,
        "sha256_exploration": _list_hash(exploration),
        "sha256_sealed": _list_hash(sealed),
    }


def _load_split(outputs):
    path = outputs / SPLIT_FILE
    if not path.is_file():
        raise FileNotFoundError(f"Split D11 introuvable : {path}")
    split = json.loads(path.read_text(encoding="utf-8"))
    if _list_hash(split["exploration"]) != split["sha256_exploration"] or _list_hash(split["sealed"]) != split["sha256_sealed"]:
        raise ValueError("Le split D11 ne correspond plus à ses hash")
    return split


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
    - "assignment" : tout le test, volet A déjà fait, avec un avertissement ;
    - "exploration" : les normales de la moitié d'exploration seulement, jamais d'attaque ni de trace scellée ;
    - "final" : la moitié scellée et les dossiers d'attaque 8 à 10, jamais la moitié d'exploration.
    """
    outputs = Path(outputs)
    if purpose not in PURPOSES:
        _log(outputs, purpose, n, grouping, None, False)
        raise ValueError(f"Purpose inconnu : {purpose!r} (attendus : {', '.join(PURPOSES)})")
    if purpose == "final" and not PREREG_LOCK.is_file():
        _log(outputs, purpose, n, grouping, None, False)
        raise PermissionError(f"purpose='final' refusé : {PREREG_LOCK.name} n'existe pas")

    split = _load_split(outputs) if purpose != "assignment" else None
    folder = outputs / "datasets"
    if grouping != "category":
        folder = folder / grouping
    matrix_path = folder / f"test_n{n}.npz"
    file_hash = hashlib.sha256(matrix_path.read_bytes()).hexdigest()
    _log(outputs, purpose, n, grouping, file_hash, True, reason)
    matrix, meta = load_npz(matrix_path), pd.read_csv(folder / "test_meta.csv")
    if purpose == "assignment":
        warnings.warn("purpose='assignment' : volet A déjà fait, pas de nouvelle décision sur ce test", stacklevel=2)
        return matrix, meta
    is_normal = (meta["classe"] == NORMAL_CLASS).to_numpy()
    in_exploration = meta["trace_id"].isin(split["exploration"]).to_numpy()
    in_sealed = meta["trace_id"].isin(split["sealed"]).to_numpy()
    keep = in_exploration if purpose == "exploration" else (in_sealed | ~is_normal)
    rows = np.flatnonzero(keep & (is_normal if purpose == "exploration" else True))
    return matrix[rows], meta.iloc[rows].reset_index(drop=True)
