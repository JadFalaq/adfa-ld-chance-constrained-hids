import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from hids.models import ChanceConstrainedClassifier as Model
from hids.montecarlo_hd import HD_SMOKE, run_hd_task, smallest_kappa

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "06c_montecarlo_hd.py"


def run_smoke(outputs, *extra):
    subprocess.run([sys.executable, str(SCRIPT), "--smoke", "--outputs", str(outputs), *extra], check=True, capture_output=True)
    return outputs / "montecarlo_hd_smoke"


def test_smoke_same_tables_with_one_and_two_processes(tmp_path):
    one = run_smoke(tmp_path / "one", "--processes", "1")
    two = run_smoke(tmp_path / "two", "--processes", "2")
    for name in ("table_hd.csv", "table_tampon.csv", "kappa_minimal.csv"):
        assert (one / name).read_bytes() == (two / name).read_bytes()


def test_resume_after_interruption(tmp_path):
    direct = run_smoke(tmp_path / "direct")
    resumed = tmp_path / "resumed"
    folder = run_smoke(resumed, "--max-tasks", "1")
    assert not (folder / "table_hd.csv").exists()
    with (folder / "raw_hd.jsonl").open("a", encoding="utf-8") as handle:
        handle.write('{"key": ["gaussian", 20')
    run_smoke(resumed)
    for name in ("table_hd.csv", "table_tampon.csv"):
        assert (folder / name).read_bytes() == (direct / name).read_bytes()


def test_svc_fitted_once_across_ridges(monkeypatch):
    calls = []
    original = Model.fit

    def counting(self, X, y):
        calls.append(self.mode)
        return original(self, X, y)

    monkeypatch.setattr(Model, "fit", counting)
    result = run_hd_task({"grid": {**HD_SMOKE, "M": 100}, "seed": 42, "law": "gaussian", "d": 20, "N": 200,
                          "repetition": 0, "target": 3.5, "effect": 0.9})
    assert calls.count("svc") == 1 and calls.count("class") == len(HD_SMOKE["ridges"])
    assert len({r["S_minus"] for r in result["rows"] if r["modele"] == "svc"}) == 1


def test_smallest_kappa_hand_example():
    table = pd.DataFrame(
        {"loi": ["a"] * 3, "d": [5] * 3, "decalage": [0.1] * 3, "kappa": [1.28, 2.0, 3.0], "S_minus": [0.8, 0.95, 0.99]}
    )
    assert smallest_kappa(table).iloc[0]["kappa_min"] == 2.0
    table["S_minus"] = 0.5
    assert pd.isna(smallest_kappa(table).iloc[0]["kappa_min"])


def test_allow_inaccurate_default_stays_strict():
    assert Model("class").allow_inaccurate is False
    assert np.isclose(Model("class", p=0.9, kappa_rule="cantelli").kappa, 3.0)
