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


def test_real_lock_matches_current_files():
    """Depuis le gel (tag prereg-v1), le verrou existe : tout fichier qu'il consigne doit rester inchangé."""
    if not (ROOT / "docs" / "prereg.lock.json").exists():
        pytest.skip("verrou absent : gel non effectué")
    seal.check_lock(ROOT / "docs" / "prereg.lock.json", ROOT)


def test_final_eval_requires_explicit_option():
    result = subprocess.run([sys.executable, str(ROOT / "scripts" / "13_final_eval.py")], capture_output=True, text=True)
    assert result.returncode != 0


def load_final():
    import importlib.util

    spec = importlib.util.spec_from_file_location("final_eval_seq", ROOT / "scripts" / "13_final_eval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def mini(tmp_path, monkeypatch):
    """Mini jeu synthétique placé dans un dépôt git temporaire, comme le vrai projet."""
    monkeypatch.setattr(seal, "PREREG_LOCK", seal.PREREG_LOCK)
    monkeypatch.setattr(seal, "PREREG_ROOT", seal.PREREG_ROOT)
    module = load_final()
    outputs, data, oof, counts = module.build_dry_run(tmp_path)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "prereg.md").write_text("brouillon")
    (outputs / "datasets").mkdir()
    (outputs / "datasets" / "train_meta.csv").write_text("x")
    (outputs / "representation_cv" / "shortlist.json").write_text("{}")
    (tmp_path / ".gitignore").write_text("outputs/\ndata/\n")
    (tmp_path / "prereg.lock.json").unlink()

    def git(*args):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=tmp_path, check=True, capture_output=True, text=True).stdout

    git("init")
    git("add", "-A")
    git("commit", "-m", "base")
    monkeypatch.setattr(seal, "PREREG_LOCK", tmp_path / "docs" / "prereg.lock.json")
    monkeypatch.setattr(seal, "PREREG_ROOT", tmp_path)
    return module, tmp_path, outputs, data, oof, counts, git


def approve_and_freeze(root, git):
    (root / "docs" / "USER_APPROVAL.txt").write_text("approuvé")
    git("add", "docs/USER_APPROVAL.txt")
    git("commit", "-m", "approbation")
    path = load_freeze().freeze(root)
    assert git("status", "--porcelain").strip() == "?? docs/prereg.lock.json"
    git("add", "docs/prereg.lock.json")
    git("commit", "-m", "verrou")
    git("tag", "prereg-v1")
    return path


def test_full_sequence_approval_freeze_commit_final(mini):
    module, root, outputs, data, oof, counts, git = mini
    approve_and_freeze(root, git)
    assert git("status", "--porcelain").strip() == ""
    module.evaluate(outputs, data, root / "docs" / "results_final.md", 0, counts, oof)
    assert (outputs / "final" / "hypotheses.csv").is_file()
    entries = [json.loads(line) for line in (outputs / "seal_log.jsonl").read_text().splitlines()]
    assert [e.get("event") for e in entries] == [None, "cache"] and entries[0]["allowed"] is True
    assert git("status", "--porcelain").strip() == "?? docs/results_final.md"


def test_uncommitted_lock_does_not_block_final(mini):
    module, root, outputs, data, oof, counts, git = mini
    (root / "docs" / "USER_APPROVAL.txt").write_text("ok")
    git("add", "-A")
    git("commit", "-m", "approbation")
    load_freeze().freeze(root)
    module.evaluate(outputs, data, root / "docs" / "results_final.md", 0, counts, oof)
    assert (outputs / "final" / "par_modele.csv").is_file()


@pytest.mark.parametrize("case", ["sans_verrou", "config_change", "modele_altere", "deja_ouvert"])
def test_every_refusal_precedes_any_trace_read(mini, monkeypatch, case):
    module, root, outputs, data, oof, counts, git = mini
    if case != "sans_verrou":
        approve_and_freeze(root, git)
    if case == "config_change":
        (root / "config.yaml").write_text("change")
    if case == "modele_altere":
        next((outputs / "models").glob("svc*.pkl")).write_bytes(b"altere")
    if case == "deja_ouvert":
        (outputs / "seal_log.jsonl").write_text(json.dumps({"allowed": True, "n": 1, "purpose": "final", "grouping": "category"}) + "\n")
    monkeypatch.setattr(seal, "_unigram_from_files", lambda *args: pytest.fail("trace lue avant le refus"))
    with pytest.raises((PermissionError, ValueError, SystemExit)):
        module.evaluate(outputs, data, root / "docs" / "results_final.md", 0, counts, oof)
    assert not (outputs / "final_cache").exists()


def test_posthoc_run_info_reconstruction():
    import importlib.util

    if not (ROOT / "docs" / "prereg.lock.json").exists():
        pytest.skip("verrou absent")
    spec = importlib.util.spec_from_file_location("posthoc", ROOT / "scripts" / "18_posthoc_run_info.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    freeze, final = module.reconstruct(ROOT / "outputs", ROOT / "config.yaml")
    assert final["ouvertures_final"] == 1 and final["date_ouverture_journal"] is not None
    assert "a posteriori" in freeze["statut"] and freeze["duration_s"] is None
    assert freeze["git_hash_commit_du_verrou"] == final["git_hash_au_lancement"]


def test_run_info_written_by_dry_run_final_path(tmp_path):
    result = subprocess.run([sys.executable, str(ROOT / "scripts" / "13_final_eval.py"), "--dry-run", "--dry-run-dir", str(tmp_path / "d"),
                             "--report", str(tmp_path / "r.md")], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-800:]
