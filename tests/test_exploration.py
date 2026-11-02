import json

import numpy as np
import pandas as pd
import pytest

from hids import seal
from hids.data import ATTACK_CLASSES
from hids.evaluate import measure_shift


def test_shift_recovered_on_synthetic():
    rng = np.random.default_rng(0)
    reference = rng.normal(2.0, 3.0, size=2000)
    result = measure_shift(reference, rng.normal(2.0 + 0.5 * 3.0, 3.0, size=2000))
    assert abs(result["decalage_sigma"] - 0.5) <= 0.1
    assert abs(result["rapport_ecarts_types"] - 1.0) <= 0.1


@pytest.fixture
def tree(tmp_path, monkeypatch):
    root = tmp_path / "data"
    for folder in ("Training_Data_Master", "Validation_Data_Master"):
        (root / folder).mkdir(parents=True)
    (root / "Training_Data_Master" / "t.txt").write_text("1 2")
    ids = []
    for i in range(10):
        (root / "Validation_Data_Master" / f"U{i}.txt").write_text("1 1 2 9")
        ids.append(f"Validation_Data_Master/U{i}")
    for attack in ATTACK_CLASSES:
        for number in (1, 8):
            folder = root / "Attack_Data_Master" / f"{attack}_{number}"
            folder.mkdir(parents=True)
            (folder / "a.txt").write_text("2 2")
    outputs = tmp_path / "outputs"
    (outputs / "splits").mkdir(parents=True)
    split = seal.split_validation_normals(ids, 3, 4, 6)
    (outputs / seal.SPLIT_FILE).write_text(json.dumps(split))
    lock = tmp_path / "lock.json"
    lock.write_text("{}")
    monkeypatch.setattr(seal, "PREREG_LOCK", lock)
    monkeypatch.setattr(seal, "check_lock", lambda *args, **kwargs: None, raising=False)
    return root, outputs, split


def test_exploration_unigram_only_exploration_normals_and_one_log(tree):
    root, outputs, split = tree
    X, meta = seal.load_test(1, "exploration", outputs=outputs, data_root=root, columns=[1, 2])
    assert set(meta["trace_id"]) == set(split["exploration"])
    assert not set(meta["trace_id"]) & set(split["sealed"])
    assert (meta["classe"] == "Normal").all()
    assert X.toarray()[0].tolist() == [2, 1]
    assert meta["longueur"].tolist() == [4] * 4 and meta["hors_alphabet"].tolist() == [1] * 4
    lines = (outputs / "seal_log.jsonl").read_text().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["purpose"] == "exploration"


def test_exploration_opens_no_sealed_file(tree, monkeypatch):
    root, outputs, split = tree
    for trace_id in split["sealed"]:
        (root / f"{trace_id}.txt").unlink()
    for attack in ATTACK_CLASSES:
        (root / "Attack_Data_Master" / f"{attack}_8" / "a.txt").write_text("corrompu")
    X, _ = seal.load_test(1, "exploration", outputs=outputs, data_root=root, columns=[1, 2])
    assert X.shape[0] == 4


def test_final_unigram_excludes_exploration(tree):
    root, outputs, split = tree
    _, meta = seal.load_test(1, "final", outputs=outputs, data_root=root, columns=[1, 2])
    assert not set(meta["trace_id"]) & set(split["exploration"])
    assert set(split["sealed"]) <= set(meta["trace_id"])
    assert (meta["classe"] != "Normal").sum() == len(ATTACK_CLASSES)


def test_unigram_requires_data_root(tree):
    _, outputs, _ = tree
    with pytest.raises(ValueError, match="data_root"):
        seal.load_test(1, "exploration", outputs=outputs)
