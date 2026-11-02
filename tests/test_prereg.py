import json
import subprocess
import sys
from pathlib import Path

import pytest

from hids import seal

ROOT = Path(__file__).resolve().parents[1]


def load_freeze():
    import importlib.util

    spec = importlib.util.spec_from_file_location("freeze_module", ROOT / "scripts" / "11_freeze.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def repository(tmp_path):
    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=tmp_path, check=True, capture_output=True)

    for name in load_freeze().FILES:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("[]" if name.endswith("MANIFEST.json") else "contenu")
    git("init")
    git("add", "-A")
    git("commit", "-m", "x")
    return tmp_path, git


def test_freeze_refused_without_approval(repository):
    root, _ = repository
    with pytest.raises(SystemExit, match="USER_APPROVAL"):
        load_freeze().freeze(root)
    assert not (root / "docs" / "prereg.lock.json").exists()


def test_freeze_refused_if_git_dirty(repository):
    root, _ = repository
    (root / "docs" / "USER_APPROVAL.txt").write_text("ok")
    with pytest.raises(SystemExit, match="propre"):
        load_freeze().freeze(root)


def test_final_refused_without_lock_refused_if_changed_accepted_otherwise(repository, monkeypatch):
    root, git = repository
    (root / "docs" / "USER_APPROVAL.txt").write_text("ok")
    git("add", "-A")
    git("commit", "-m", "accord")
    lock = root / "docs" / "prereg.lock.json"
    monkeypatch.setattr(seal, "PREREG_LOCK", lock)
    monkeypatch.setattr(seal, "PREREG_ROOT", root)
    with pytest.raises(PermissionError, match="n'existe pas"):
        seal.check_lock()
    assert load_freeze().freeze(root) == lock
    seal.check_lock()
    (root / "config.yaml").write_text("change")
    with pytest.raises(PermissionError, match="config.yaml"):
        seal.check_lock()


def test_final_refused_logged_without_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(seal, "PREREG_LOCK", tmp_path / "absent.json")
    with pytest.raises(PermissionError):
        seal.load_test(1, "final", outputs=tmp_path, data_root=tmp_path, columns=[1])
    entries = [json.loads(line) for line in (tmp_path / "seal_log.jsonl").read_text().splitlines()]
    assert entries[-1]["purpose"] == "final" and entries[-1]["allowed"] is False


def test_dry_run_final_eval_is_synthetic():
    result = subprocess.run([sys.executable, str(ROOT / "scripts" / "13_final_eval.py"), "--dry-run"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-1500:]
    assert "dry-run terminé" in result.stdout


def test_real_lock_absent():
    assert not (ROOT / "docs" / "prereg.lock.json").exists()


def test_final_eval_requires_explicit_option():
    result = subprocess.run([sys.executable, str(ROOT / "scripts" / "13_final_eval.py")], capture_output=True, text=True)
    assert result.returncode != 0
