import subprocess
import sys
from pathlib import Path

import pytest

from hids import montecarlo
from hids.models import ChanceConstrainedClassifier
from hids.montecarlo import (
    SMOKE_GRID,
    calibrate_effect,
    calibrate_separation,
    key_sequence,
    mahalanobis_distance,
    run_task,
    true_separation,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "06_montecarlo.py"


def run_smoke(outputs, *extra):
    command = [sys.executable, str(SCRIPT), "--smoke", "--outputs", str(outputs), *extra]
    subprocess.run(command, check=True, capture_output=True)
    return outputs / "montecarlo_smoke"


def test_seed_depends_only_on_key():
    first = key_sequence(42, "gaussian", 5, 200, 0, "train").generate_state(4).tolist()
    assert first == key_sequence(42, "gaussian", 5, 200, 0, "train").generate_state(4).tolist()
    assert first != key_sequence(42, "gaussian", 5, 200, 1, "train").generate_state(4).tolist()


@pytest.mark.parametrize("law", list(montecarlo.LAW_SPECS))
@pytest.mark.parametrize("d", [5, 20])
def test_effect_reaches_target_distance(law, d):
    assert mahalanobis_distance(law, d, calibrate_effect(law, d)) == pytest.approx(2.5, abs=1e-8)


def test_smoke_same_table_with_one_and_two_processes(tmp_path):
    one = run_smoke(tmp_path / "one", "--processes", "1")
    two = run_smoke(tmp_path / "two", "--processes", "2")
    assert (one / "table.csv").read_bytes() == (two / "table.csv").read_bytes()
    assert (one / "S_vs_p.png").is_file() and (one / "run_info.json").is_file()


def test_resume_after_interruption_gives_same_table(tmp_path):
    direct = run_smoke(tmp_path / "direct")
    resumed = tmp_path / "resumed"
    folder = run_smoke(resumed, "--max-tasks", "3")
    assert not (folder / "table.csv").exists()
    raw = folder / "raw.jsonl"
    assert len(raw.read_text().strip().split("\n")) == 4
    # Interruption en pleine écriture : dernière ligne tronquée.
    with raw.open("a", encoding="utf-8") as handle:
        handle.write('{"key": ["gaussian", 5, 8')
    run_smoke(resumed)
    assert (folder / "table.csv").read_bytes() == (direct / "table.csv").read_bytes()
    assert len(raw.read_text().strip().split("\n")) == 9


def test_fingerprint_mismatch_refused(tmp_path):
    raw = tmp_path / "raw.jsonl"
    raw.write_text('{"fingerprint": "autre"}\n')
    with pytest.raises(ValueError, match="autre grille"):
        montecarlo.read_finished(raw, "attendu")


def test_svc_and_ls_fitted_once_per_task(monkeypatch):
    calls = []
    original = ChanceConstrainedClassifier.fit

    def counting(self, X, y):
        calls.append(self.mode)
        return original(self, X, y)

    monkeypatch.setattr(ChanceConstrainedClassifier, "fit", counting)
    grid = {**SMOKE_GRID, "M": 100}
    result = run_task({"grid": grid, "seed": 42, "law": "gaussian", "d": 5, "N": 200, "repetition": 0,
                       "effect": calibrate_effect("gaussian", 5), "delta_target": 2.0, "delta_true": 2.0})
    assert calls.count("svc") == 1 and calls.count("ls") == 1
    assert calls.count("class") == 2 * len(grid["ps"])
    svc_rows = [r for r in result["rows"] if r["modele"] == "svc"]
    assert sorted(r["p"] for r in svc_rows) == sorted(grid["ps"])
    assert len({r["S_minus"] for r in svc_rows}) == 1


def test_shift_rows_only_for_shift_N_and_expected_models():
    grid = {**SMOKE_GRID, "M": 100}
    make = lambda N: run_task({"grid": grid, "seed": 42, "law": "negbin_r2", "d": 5, "N": N, "repetition": 0,  # noqa: E731
                               "effect": calibrate_effect("negbin_r2", 5), "delta_target": 2.0, "delta_true": 2.0})
    assert all(r["scenario"] == "aucun" for r in make(200)["rows"])
    shifted = [r for r in make(833)["rows"] if r["scenario"] != "aucun"]
    assert {r["scenario"] for r in shifted} == {"mean_shift_0.1", "mean_shift_0.2", "overdispersion_1.0"}
    assert {r["modele"] for r in shifted} == {"svc", "class+gaussian", "class+cantelli"}
    assert {r["p"] for r in shifted} == {0.9}


def test_separation_calibration_reaches_target():
    effect = calibrate_separation("gaussian", 5, 2.0)
    assert true_separation("gaussian", 5, effect) == pytest.approx(2.0, abs=1e-5)


def test_saturated_target_is_reported_as_unreachable():
    assert calibrate_separation("negbin_r2", 5, 100.0) is None


def test_degenerate_flag_and_new_columns():
    grid = {**SMOKE_GRID, "M": 100}
    effect = calibrate_separation("gaussian", 5, 0.5)
    rows = run_task({"grid": grid, "seed": 42, "law": "gaussian", "d": 5, "N": 200, "repetition": 0,
                     "effect": effect, "delta_target": 0.5, "delta_true": 0.5})["rows"]
    table = montecarlo.build_table(rows)
    cantelli = table[table["modele"] == "class+cantelli"].iloc[0]
    assert cantelli["ratio"] == pytest.approx(0.25) and cantelli["marque"] == "non faisable ou limite"
    assert cantelli["degenere"] == 1
    assert table[table["modele"] == "svc"].iloc[0]["degenere"] == 0
    assert {"delta_hat", "bonne_classif_minus", "bonne_classif_plus"} <= set(table.columns)
