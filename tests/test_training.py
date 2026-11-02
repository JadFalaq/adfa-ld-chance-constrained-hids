import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hids.baselines import stide_database, stide_score
from hids.evaluate import binary_rates
from hids.training import (
    CHANCE_GRID, LS_GRID, RF_GRID, SVC_GRID, nested_splits, recall_at_threshold, sha256_file, threshold_at_fpr, load_frozen,
)

ROOT = Path(__file__).resolve().parents[1]


def test_grids_same_size():
    assert {len(grid) for grid in (CHANCE_GRID, LS_GRID, SVC_GRID, RF_GRID)} == {9}


def test_stide_known_rate():
    database = stide_database([[1, 2, 3, 4, 5, 6, 7]], width=3)
    # Fenêtres : (1,2,3), (2,3,9), (3,9,4) : deux absentes sur trois.
    assert stide_score([1, 2, 3, 9, 4], database, width=3) == pytest.approx(2 / 3)
    assert stide_score([1, 2], database, width=3) == 0.0


def test_dr_definition_by_hand():
    y_true = ["A", "A", "A", "A", "Normal", "Normal"]
    y_pred = ["A", "A", "A", "Normal", "A", "Normal"]
    rates = binary_rates(y_true, y_pred)
    assert rates["dr"] == pytest.approx(3 / (3 + 1))
    assert rates["fpr"] == pytest.approx(1 / 2)


def test_threshold_respects_target():
    normal = np.arange(1000.0)
    threshold = threshold_at_fpr(normal, 0.01)
    assert np.mean(normal > threshold) <= 0.01
    assert recall_at_threshold([threshold, threshold + 1], threshold) == 0.5


def make_meta():
    rows = []
    for family in ("Adduser", "Hydra_FTP"):
        for folder in range(1, 8):
            rows += [{"trace_id": f"{family}_{folder}/{i}", "classe": family, "groupe": f"{family}_{folder}"} for i in range(3)]
    rows += [{"trace_id": f"N/{i}", "classe": "Normal", "groupe": f"normal_{i // 2}"} for i in range(60)]
    return pd.DataFrame(rows)


def test_no_leak_between_outer_and_inner():
    meta = make_meta()
    groups = meta["groupe"].to_numpy()
    for train, val, inner in nested_splits(meta, groups, 42):
        assert not set(train) & set(val)
        assert not set(groups[train]) & set(groups[val])
        for fit_rows, held in inner:
            assert not set(fit_rows) & set(val) and not set(held) & set(val)
            assert not set(fit_rows) & set(held)
            assert not set(groups[fit_rows]) & set(groups[held])


def test_frozen_sha_checked(tmp_path):
    path = tmp_path / "m.pkl"
    path.write_bytes(pickle.dumps({"a": 1}))
    row = {"fichier": "m.pkl", "sha256": sha256_file(path)}
    assert load_frozen(tmp_path, row) == {"a": 1}
    path.write_bytes(pickle.dumps({"a": 2}))
    with pytest.raises(ValueError, match="SHA-256"):
        load_frozen(tmp_path, row)


def test_smoke_full_chain_with_lofo_excluding_family(tmp_path):
    from test_representation_cv import mini_tree, run_cv

    common, outputs = mini_tree(tmp_path / "a")
    run_cv(common)
    script = str(ROOT / "scripts" / "12_train_real.py")
    subprocess.run([sys.executable, script, "--smoke", *common, "--processes", "2"], check=True, capture_output=True)
    summary = pd.read_csv(outputs / "results" / "oof_summary_smoke.csv")
    assert set(summary["modele"]) >= {"svc", "stide", "ls|p=0.9|gaussian", "class_cal|p=0.9|gaussian"}
    lofo = pd.read_csv(outputs / "results" / "lofo_smoke.csv")
    assert set(lofo["famille"]) == set(pd.read_csv(outputs / "datasets" / "train_meta.csv").query("label_binaire == 1")["classe"])
    manifest = json.loads((outputs / "models" / "MANIFEST_smoke.json").read_text())
    assert {row["statut"] for row in manifest} <= {"OK", "ABSTENTION"}
    assert load_frozen(outputs / "models", manifest[0])["key"][0] == "class_cal"
