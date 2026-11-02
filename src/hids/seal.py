"""Garde-fou du test : seule porte de lecture des matrices et métadonnées de test."""
import hashlib
import json
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, load_npz

from hids.data import NORMAL_CLASS, list_traces

ROOT = Path(__file__).resolve().parents[2]
PREREG_ROOT = ROOT
OUTPUTS = ROOT / "outputs"
PREREG_LOCK = ROOT / "docs" / "prereg.lock.json"
PURPOSES = ("assignment", "exploration", "final")
SPLIT_FILE = Path("splits") / "validation_normals_split.json"


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_lock(lock_path=None, root=None):
    """Exige le verrou et la concordance de chaque SHA-256 qu'il consigne. Lève PermissionError sinon."""
    lock_path = Path(lock_path or PREREG_LOCK)
    root = Path(root or PREREG_ROOT)
    if not lock_path.is_file():
        raise PermissionError(f"purpose='final' refusé : {lock_path.name} n'existe pas")
    entries = json.loads(lock_path.read_text(encoding="utf-8")).get("fichiers", {})
    if not entries:
        raise PermissionError("purpose='final' refusé : le verrou ne consigne aucun fichier")
    for relative, expected in sorted(entries.items()):
        path = root / relative
        if not path.is_file() or sha256_file(path) != expected:
            raise PermissionError(f"purpose='final' refusé : {relative} a changé depuis le verrou")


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


def _log(outputs, purpose, n, grouping, file_hash, allowed, reason=None, event=None):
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
    if event is not None:
        entry["event"] = event
    outputs.mkdir(parents=True, exist_ok=True)
    with (outputs / "seal_log.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


def _unigram_from_files(data_root, meta, columns):
    """Unigrammes des seules traces de `meta`, colonnes gelées. Appels hors alphabet comptés, jamais ajoutés."""
    position = {call: index for index, call in enumerate(columns)}
    rows, cols, data, lengths, outside = [], [], [], [], []
    for row, path in enumerate(meta["path"]):
        tokens = Path(data_root, path).read_text().split()
        counts = Counter(int(token) for token in tokens)
        lengths.append(len(tokens))
        outside.append(sum(count for call, count in counts.items() if call not in position))
        for call, count in sorted(counts.items()):
            if call in position:
                rows.append(row)
                cols.append(position[call])
                data.append(count)
    matrix = csr_matrix((data, (rows, cols)), shape=(len(meta), len(columns)), dtype=np.int32)
    return matrix, lengths, outside


def _load_unigram(n, purpose, grouping, outputs, reason, data_root, columns):
    """Porte de lecture du test pour l'unigramme : n'ouvre QUE les fichiers que le purpose autorise (D11)."""
    frame = list_traces(data_root, split="first7")
    test = frame[frame["split"] == "test"].rename(columns={"class": "classe", "folder": "dossier"})
    split = _load_split(outputs)
    if purpose == "exploration":
        keep = test["trace_id"].isin(split["exploration"])
    elif purpose == "final":
        keep = test["trace_id"].isin(split["sealed"]) | (test["classe"] != NORMAL_CLASS)
    else:
        raise ValueError("L'unigramme n'est disponible que pour exploration et final")
    selected = test[keep].sort_values("trace_id").reset_index(drop=True)
    _log(outputs, purpose, n, grouping, _list_hash(selected["trace_id"].tolist()), True, reason)
    matrix, lengths, outside = _unigram_from_files(data_root, selected, columns)
    return matrix, selected.assign(longueur=lengths, hors_alphabet=outside)


def log_cache(outputs, n, cache_hash):
    """Consigne le SHA-256 du cache de l'étape 13. Ce n'est pas une ouverture de données."""
    _log(Path(outputs), "final", n, "category", cache_hash, True, event="cache")


def logged_cache_hash(outputs):
    """Dernier SHA-256 de cache consigné, None s'il n'y en a pas."""
    log = Path(outputs) / "seal_log.jsonl"
    if not log.is_file():
        return None
    entries = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    hashes = [e["sha256"] for e in entries if e.get("event") == "cache"]
    return hashes[-1] if hashes else None


def plan_ids(purpose, n, data_root, outputs=OUTPUTS):
    """Ensemble des identifiants que load_test renverrait, sans lire aucun fichier de trace ni écrire au journal.

    Calculé à partir des listes de D11 et des noms de dossiers. Le résultat ne dépend pas de n.
    """
    if purpose not in PURPOSES:
        raise ValueError(f"Purpose inconnu : {purpose!r} (attendus : {', '.join(PURPOSES)})")
    frame = list_traces(data_root, split="first7")
    test = frame[frame["split"] == "test"]
    if purpose == "assignment":
        return set(test["trace_id"])
    split = _load_split(Path(outputs))
    if purpose == "exploration":
        return set(split["exploration"])
    return set(split["sealed"]) | set(test.loc[test["class"] != NORMAL_CLASS, "trace_id"])


def previous_accesses(n, purpose, grouping="category", outputs=OUTPUTS):
    """Nombre d'ouvertures déjà consignées du test pour ce n et ce purpose."""
    log = Path(outputs) / "seal_log.jsonl"
    if not log.is_file():
        return 0
    entries = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    return sum(
        e["allowed"] and e["n"] == n and e["purpose"] == purpose and e["grouping"] == grouping and "event" not in e
        for e in entries
    )


def load_test(n, purpose, grouping="category", outputs=OUTPUTS, reason=None, data_root=None, columns=None):
    """Renvoie (X_test, meta_test) et consigne l'appel, y compris s'il est refusé.

    `reason` motive une réouverture et est écrit dans le journal.
    - "assignment" : tout le test, volet A déjà fait, avec un avertissement ;
    - "exploration" : les normales de la moitié d'exploration seulement, jamais d'attaque ni de trace scellée ;
    - "final" : la moitié scellée et les dossiers d'attaque 8 à 10, jamais la moitié d'exploration.

    n = 1 (unigramme) exige `data_root` et `columns` : aucune matrice de test n'existe, seuls les fichiers
    autorisés par le purpose sont lus.
    """
    outputs = Path(outputs)
    if purpose not in PURPOSES:
        _log(outputs, purpose, n, grouping, None, False)
        raise ValueError(f"Purpose inconnu : {purpose!r} (attendus : {', '.join(PURPOSES)})")
    if purpose == "final":
        try:
            check_lock()
        except PermissionError:
            _log(outputs, purpose, n, grouping, None, False)
            raise

    if n == 1:
        if data_root is None or columns is None:
            raise ValueError("n = 1 demande data_root et columns")
        return _load_unigram(n, purpose, grouping, outputs, reason, data_root, columns)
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
