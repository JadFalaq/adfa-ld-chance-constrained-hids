import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "06d_montecarlo_cal.py"


def run_smoke(outputs, *extra):
    subprocess.run([sys.executable, str(SCRIPT), "--smoke", "--outputs", str(outputs), *extra], check=True, capture_output=True)
    return outputs / "montecarlo_cal_smoke"


def test_smoke_same_table_with_one_and_two_processes(tmp_path):
    one = run_smoke(tmp_path / "one", "--processes", "1")
    two = run_smoke(tmp_path / "two", "--processes", "2")
    assert (one / "table.csv").read_bytes() == (two / "table.csv").read_bytes()


def test_resume_after_interruption(tmp_path):
    direct = run_smoke(tmp_path / "direct")
    resumed = tmp_path / "resumed"
    folder = run_smoke(resumed, "--max-tasks", "1")
    assert not (folder / "table.csv").exists()
    with (folder / "raw.jsonl").open("a", encoding="utf-8") as handle:
        handle.write('{"key": ["gaussian", 50')
    run_smoke(resumed)
    assert (folder / "table.csv").read_bytes() == (direct / "table.csv").read_bytes()
