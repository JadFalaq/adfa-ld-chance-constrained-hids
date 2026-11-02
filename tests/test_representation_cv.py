import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from hids.data import ATTACK_CLASSES
from hids.pipeline import fit_preprocessor, support_mask
from hids.representation_cv import shortlist

ROOT = Path(__file__).resolve().parents[1]


def mini_tree(root):
    rng = np.random.default_rng(0)
    data = root / "data"

    def write(folder, name, low, high, size=60):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(" ".join(map(str, rng.integers(low, high, size=size))))

    for index in range(40):
        write(data / "Training_Data_Master", f"t{index}.txt", 1, 8)
    write(data / "Validation_Data_Master", "v.txt", 1, 8)
    for offset, attack in enumerate(ATTACK_CLASSES):
        for number in range(1, 9):
            for trace in range(3):
                write(data / "Attack_Data_Master" / f"{attack}_{number}", f"a{trace}.txt", 4 + offset, 12 + offset)
    config = root / "config.yaml"
    config.write_text("data_root: data\nseed: 42\nsplit: first7\nn_values: [3]\ntop_frac: 0.3\n")
    outputs = root / "outputs"
    common = ["--config", str(config), "--outputs", str(outputs)]
    for script in ("02_build_datasets.py", "07a_groups.py"):
        extra = ["--n", "3"] if script.startswith("02") else []
        subprocess.run([sys.executable, str(ROOT / "scripts" / script), *common, *extra], check=True, capture_output=True)
    return common, outputs


def run_cv(common, *extra):
    subprocess.run([sys.executable, str(ROOT / "scripts" / "07b_representation_cv.py"), "--smoke", *common, *extra], check=True, capture_output=True)


def test_group_only_in_val_has_no_effect_on_fitted_objects():
    rng = np.random.default_rng(0)
    X = csr_matrix(rng.poisson(1.0, size=(100, 20)))
    y = np.array([0, 1] * 50)
    train = np.arange(80)
    totals = np.full(100, 200)
    first = fit_preprocessor(X[train], y[train], totals[train], 5, "sqrt", True, 1, 42)
    altered = X.toarray()
    altered[80:] = 99
    second = fit_preprocessor(csr_matrix(altered)[train], y[train], totals[train], 5, "sqrt", True, 1, 42)
    assert np.array_equal(first.columns, second.columns) and np.array_equal(first.scale, second.scale)


def test_support_filter_counts_traces():
    X = csr_matrix([[1, 0], [2, 0], [0, 3]])
    assert support_mask(X, 2).tolist() == [True, False]


def test_smoke_deterministic_and_resumes(tmp_path):
    common, outputs = mini_tree(tmp_path / "a")
    run_cv(common, "--max-tasks", "1")
    folder = outputs / "representation_cv"
    assert not (folder / "folds_smoke.csv").exists()
    run_cv(common)
    first = (folder / "folds_smoke.csv").read_bytes()
    (folder / "raw_smoke.jsonl").unlink()
    run_cv(common, "--processes", "2")
    assert (folder / "folds_smoke.csv").read_bytes() == first
    assert json.loads((folder / "shortlist_smoke.json").read_text())["ridge_c"] == 0.01


def test_shortlist_rule():
    base = {"p": 0.90, "regle": "gaussian", "standardisation": False, "support_min": 1, "representation": "ngramme", "n": 3}
    summary = pd.DataFrame([
        {**base, "K": 100, "K_eff": 100, "transformation": "sqrt", "delta_v": 1.30},
        {**base, "K": 50, "K_eff": 50, "transformation": "log1p", "delta_v": 1.26},
        {**base, "K": 50, "K_eff": 50, "transformation": "sqrt", "delta_v": 1.26},
        {**base, "K": 200, "K_eff": 200, "transformation": "sqrt", "delta_v": 9.0},
        {**base, "K": 20, "K_eff": 20, "transformation": "sqrt", "delta_v": 0.5},
    ])
    best, _ = shortlist(summary)
    assert best["K"] == 50 and best["transformation"] == "sqrt"
