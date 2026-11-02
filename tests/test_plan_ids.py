import json
from collections import Counter
from pathlib import Path

import pytest
import yaml

from hids import seal
from hids.data import ATTACK_CLASSES, list_traces

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = {"Adduser": 35, "Hydra_FTP": 47, "Hydra_SSH": 59, "Java_Meterpreter": 40, "Meterpreter": 20, "Web_Shell": 40}


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    data_root = ROOT / config["data_root"]
    frame = list_traces(data_root)
    normals = frame.loc[(frame["split"] == "test") & (frame["class"] == "Normal"), "trace_id"].tolist()
    outputs = tmp_path_factory.mktemp("plan")
    (outputs / "splits").mkdir()
    split = seal.split_validation_normals(normals, config["d11_split_seed"], config["d11_exploration_size"], config["d11_sealed_size"])
    (outputs / seal.SPLIT_FILE).write_text(json.dumps(split))
    return data_root, outputs, frame, split


def test_final_plan_counts(real):
    data_root, outputs, frame, split = real
    ids = seal.plan_ids("final", 1, data_root, outputs)
    plan = frame[frame["trace_id"].isin(ids)]
    assert len(plan) == len(ids) == 3372 + 241
    assert (plan["class"] == "Normal").sum() == 3372
    attacks = plan[plan["class"] != "Normal"]
    assert len(attacks) == 241 and attacks["folder"].nunique() == 18
    assert Counter(attacks["class"]) == FAMILIES
    assert not ids & set(split["exploration"])
    assert not ids & set(frame.loc[frame["split"] == "train", "trace_id"])
    assert set(attacks["class"]) == set(ATTACK_CLASSES)


def test_exploration_plan_counts(real):
    data_root, outputs, frame, _ = real
    ids = seal.plan_ids("exploration", 1, data_root, outputs)
    plan = frame[frame["trace_id"].isin(ids)]
    assert len(ids) == 1000 and (plan["class"] == "Normal").all()


def test_plan_writes_no_log_and_refuses_unknown(real):
    data_root, outputs, _, _ = real
    seal.plan_ids("final", 1, data_root, outputs)
    assert not (outputs / "seal_log.jsonl").exists()
    with pytest.raises(ValueError):
        seal.plan_ids("autre", 1, data_root, outputs)


def test_plan_equals_load_test_on_synthetic(tmp_path, monkeypatch):
    root = tmp_path / "data"
    for folder in ("Training_Data_Master", "Validation_Data_Master"):
        (root / folder).mkdir(parents=True)
    (root / "Training_Data_Master" / "t.txt").write_text("1")
    ids = []
    for i in range(6):
        (root / "Validation_Data_Master" / f"U{i}.txt").write_text("1 2")
        ids.append(f"Validation_Data_Master/U{i}")
    for attack in ATTACK_CLASSES:
        for number in (1, 8):
            folder = root / "Attack_Data_Master" / f"{attack}_{number}"
            folder.mkdir(parents=True)
            (folder / "a.txt").write_text("2")
    outputs = tmp_path / "outputs"
    (outputs / "splits").mkdir(parents=True)
    (outputs / seal.SPLIT_FILE).write_text(json.dumps(seal.split_validation_normals(ids, 1, 2, 4)))
    monkeypatch.setattr(seal, "check_lock", lambda *args, **kwargs: None)
    planned = {purpose: seal.plan_ids(purpose, 1, root, outputs) for purpose in ("final", "exploration")}
    # La planification reste possible si le contenu est illisible : elle n'ouvre aucune trace.
    monkeypatch.setattr(seal, "_unigram_from_files", lambda *args: pytest.fail("trace lue"))
    assert seal.plan_ids("final", 1, root, outputs) == planned["final"]
    monkeypatch.undo()
    monkeypatch.setattr(seal, "check_lock", lambda *args, **kwargs: None)
    for purpose, expected in planned.items():
        _, meta = seal.load_test(1, purpose, outputs=outputs, data_root=root, columns=[1, 2])
        assert set(meta["trace_id"]) == expected
