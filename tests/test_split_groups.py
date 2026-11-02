import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix, save_npz

from hids import seal
from hids.data import ATTACK_CLASSES, NORMAL_CLASS
from hids.diagnostics import canonical_groups
from sklearn.feature_selection import mutual_info_classif

from hids.features import TRANSFORMS, discrete_mutual_information, reduce_features, select_top, transform_counts

ROOT = Path(__file__).resolve().parents[1]
IDS = [f"Validation_Data_Master/UVD-{i:04d}" for i in range(4372)]


def test_split_disjoint_complete_sizes_deterministic():
    first = seal.split_validation_normals(IDS, 1101, 1000, 3372)
    second = seal.split_validation_normals(list(reversed(IDS)), 1101, 1000, 3372)
    assert first == second
    assert len(first["exploration"]) == 1000 and len(first["sealed"]) == 3372
    assert not set(first["exploration"]) & set(first["sealed"])
    assert set(first["exploration"]) | set(first["sealed"]) == set(IDS)
    assert first["exploration"] == sorted(first["exploration"])
    assert first != seal.split_validation_normals(IDS, 1102, 1000, 3372)
    with pytest.raises(ValueError):
        seal.split_validation_normals(IDS, 1101, 1000, 3000)


@pytest.fixture
def sealed_outputs(tmp_path, monkeypatch):
    """Petit test synthétique : 10 normales (4 en exploration) et 3 attaques."""
    normals = [f"N{i}" for i in range(10)]
    attacks = [f"A{i}" for i in range(3)]
    ids = normals + attacks
    folder = tmp_path / "datasets"
    folder.mkdir()
    save_npz(folder / "test_n3.npz", csr_matrix(np.arange(13 * 2).reshape(13, 2)))
    pd.DataFrame({"trace_id": ids, "classe": [NORMAL_CLASS] * 10 + ["Adduser"] * 3}).to_csv(folder / "test_meta.csv", index=False)
    (tmp_path / "splits").mkdir()
    split = seal.split_validation_normals(normals, 3, 4, 6)
    (tmp_path / seal.SPLIT_FILE).write_text(json.dumps(split))
    lock = tmp_path / "lock.json"
    lock.write_text("{}")
    monkeypatch.setattr(seal, "PREREG_LOCK", lock)
    monkeypatch.setattr(seal, "check_lock", lambda *args, **kwargs: None)
    return tmp_path, split, attacks


def test_exploration_only_exploration_normals(sealed_outputs):
    outputs, split, attacks = sealed_outputs
    X, meta = seal.load_test(3, "exploration", outputs=outputs)
    assert sorted(meta["trace_id"]) == sorted(split["exploration"])
    assert not set(meta["trace_id"]) & set(split["sealed"])
    assert not set(meta["trace_id"]) & set(attacks)
    assert X.shape[0] == len(meta)
    # L'alignement matrice/métadonnées : la ligne vient bien de la trace.
    assert X.toarray()[0, 0] == 2 * int(meta["trace_id"].iloc[0][1:])


def test_final_never_contains_exploration(sealed_outputs):
    outputs, split, attacks = sealed_outputs
    X, meta = seal.load_test(3, "final", outputs=outputs)
    assert not set(meta["trace_id"]) & set(split["exploration"])
    assert set(meta["trace_id"]) == set(split["sealed"]) | set(attacks)
    assert X.shape[0] == len(meta)


def test_every_call_logged_and_assignment_warns(sealed_outputs):
    outputs, _, _ = sealed_outputs
    seal.load_test(3, "exploration", outputs=outputs)
    seal.load_test(3, "final", outputs=outputs)
    with pytest.warns(UserWarning, match="assignment"):
        seal.load_test(3, "assignment", outputs=outputs)
    with pytest.raises(ValueError):
        seal.load_test(3, "exploratory", outputs=outputs)
    entries = [json.loads(line) for line in (outputs / "seal_log.jsonl").read_text().splitlines()]
    assert [e["purpose"] for e in entries] == ["exploration", "final", "assignment", "exploratory"]
    assert [e["allowed"] for e in entries] == [True, True, True, False]


def test_tampered_split_refused(sealed_outputs):
    outputs, split, _ = sealed_outputs
    split["exploration"][0] = "ALTERE"
    (outputs / seal.SPLIT_FILE).write_text(json.dumps(split))
    with pytest.raises(ValueError, match="hash"):
        seal.load_test(3, "exploration", outputs=outputs)


def test_canonical_groups_hand_example():
    meta = pd.DataFrame({"classe": [NORMAL_CLASS] * 3 + ["Adduser"], "dossier": ["T", "T", "T", "Adduser_1"]})
    X = csr_matrix([[1, 1, 0], [2, 1, 0], [0, 0, 1], [1, 1, 0]])
    groups = canonical_groups(meta, X)
    assert groups[0] == groups[1] != groups[2]
    assert groups[3] == "Adduser_1"


def test_real_groups(tmp_path):
    outputs = tmp_path / "outputs"
    common = ["--config", str(ROOT / "config.yaml"), "--outputs", str(outputs)]
    subprocess.run([sys.executable, str(ROOT / "scripts" / "02_build_datasets.py"), *common, "--n", "3"], check=True, capture_output=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "07a_groups.py"), *common], check=True, capture_output=True)
    table = pd.read_csv(outputs / "representation" / "groups.csv")
    assert table["trace_id"].is_unique
    assert table.groupby("groupe")["classe"].apply(lambda s: (s == NORMAL_CLASS).nunique()).max() == 1
    attacks = table[table["classe"].isin(ATTACK_CLASSES)]
    assert attacks["groupe"].nunique() == 42
    assert table[table["classe"] == NORMAL_CLASS]["groupe"].nunique() == 712


def informative_data(seed=0):
    rng = np.random.default_rng(seed)
    y = np.array([0] * 150 + [1] * 150)
    X = rng.poisson(1.0, size=(300, 40)).astype(float)
    for column in range(3):
        X[:, column] = rng.poisson(0.2 + 4 * y)
    return csr_matrix(X), y


def test_reduce_keeps_informative_columns_and_bounds_k():
    X, y = informative_data()
    indices, scores, threshold, K_eff = reduce_features(X, y, 10, 42)
    assert {0, 1, 2} <= set(indices.tolist())
    assert K_eff == len(indices) <= 10
    assert set(indices.tolist()) <= set(np.flatnonzero(scores > threshold).tolist())


def test_reduce_reproducible_and_independent_of_row_order():
    X, y = informative_data()
    first = reduce_features(X, y, 10, 42)
    assert first[0].tolist() == reduce_features(X, y, 10, 42)[0].tolist()
    order = np.random.default_rng(1).permutation(300)
    shuffled = reduce_features(X[order], y[order], 10, 42)
    assert first[0].tolist() == shuffled[0].tolist()
    assert np.array_equal(first[2], shuffled[2])


def test_select_top_ties_and_threshold():
    scores = np.array([0.5, 0.1, 0.5, 0.9])
    perm_max = np.full(4, 0.2)
    perm_mean = np.full(4, 0.1)
    assert select_top(scores, perm_max, perm_mean, 2).tolist() == [3, 0]
    assert select_top(scores, np.full(4, 0.95), perm_mean, 2).tolist() == []
    assert select_top(scores, perm_max, perm_mean, 2, allowed=np.array([True, True, True, False])).tolist() == [0, 2]


def test_fast_mutual_information_matches_sklearn():
    X, y = informative_data()
    reference = mutual_info_classif(X, y, discrete_features=True, random_state=0)
    assert discrete_mutual_information(X, y) == pytest.approx(reference, abs=1e-10)


def test_high_cardinality_noise_not_preferred_to_low_cardinality_signal():
    rng = np.random.default_rng(0)
    y = np.array([0] * 200 + [1] * 200)
    noise = rng.integers(0, 40, size=400).astype(float)
    signal = rng.binomial(1, 0.2 + 0.4 * y).astype(float)
    assert mutual_info_classif(np.column_stack([noise, signal]), y, discrete_features=True, random_state=0)[0] > 0.04
    indices, _, _, _ = reduce_features(csr_matrix(np.column_stack([noise, signal])), y, 1, 42)
    assert indices.tolist() == [1]


def test_transforms():
    X = csr_matrix([[4.0, 0.0], [0.0, 9.0]])
    assert transform_counts(X, "raw").toarray().tolist() == X.toarray().tolist()
    assert transform_counts(X, "sqrt").toarray().tolist() == [[2.0, 0.0], [0.0, 3.0]]
    assert transform_counts(X, "log1p").toarray()[0, 0] == pytest.approx(np.log(5))
    # relative : L - n + 1, pas la somme des colonnes retenues.
    assert transform_counts(X, "relative", [8, 90]).toarray().tolist() == [[0.5, 0.0], [0.0, 0.1]]
    with pytest.raises(ValueError):
        transform_counts(X, "relative")
    with pytest.raises(ValueError):
        transform_counts(X, "autre")
    assert len(TRANSFORMS) == 4


@pytest.mark.parametrize("name", ["07a_representation.py", "07a_groups.py", "07a_split.py"])
def test_scripts_do_not_touch_load_test(name):
    source = (ROOT / "scripts" / name).read_text(encoding="utf-8")
    assert "load_test" not in source
    ast.parse(source)
