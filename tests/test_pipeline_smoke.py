import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def smoke_outputs(tmp_path_factory):
    outputs = tmp_path_factory.mktemp("smoke") / "outputs"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "run_all.py"), "--smoke", "--outputs", str(outputs)], check=True, capture_output=True)
    return outputs


def test_pipeline_runs_end_to_end(smoke_outputs):
    assert (smoke_outputs / "results" / "oof_summary_smoke.csv").is_file()
    assert (smoke_outputs / "RESULTATS_INDEX.md").is_file()
    assert (smoke_outputs / "extensions" / "balayage_ridge.csv").is_file()
    assert not (smoke_outputs / "seal_log.jsonl").exists()


def test_traceability_fields(smoke_outputs):
    trace = json.loads((smoke_outputs / "report" / "traceability.json").read_text(encoding="utf-8"))
    for field in ("python", "paquets", "git_hash", "graines", "sha256", "listes_de_fichiers", "modeles_geles", "provenance_adfa_ld", "verrou_present"):
        assert field in trace
    assert trace["graines"]["seed"] == 42
    assert {"config_yaml", "prereg_md", "manifest_modeles"} <= set(trace["sha256"])
    assert "numpy" in trace["paquets"]
    assert set(trace["listes_de_fichiers"]) == {"Attack_Data_Master", "Training_Data_Master", "Validation_Data_Master"}


def test_no_absolute_path_or_key_in_report(smoke_outputs):
    pattern = re.compile(r"(/home/|/tmp/|[A-Z]:\\\\|api[_-]?key|sk-ant-)", re.IGNORECASE)
    for path in (smoke_outputs / "report").rglob("*"):
        if path.suffix in (".json", ".md", ".csv"):
            assert not pattern.search(path.read_text(encoding="utf-8")), path.name


def test_final_mode_guarded_without_running_it():
    # Ne lance jamais le vrai --final : le test scellé a déjà été ouvert. On vérifie la garde et le refus de --smoke --final.
    source = (ROOT / "scripts" / "run_all.py").read_text(encoding="utf-8")
    assert 'if not (ROOT / "docs" / "prereg.lock.json").is_file():' in source
    result = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_all.py"), "--smoke", "--final", "--outputs", "x"], capture_output=True, text=True)
    assert result.returncode != 0 and "--final" in result.stderr
