import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hids import seal

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "13_final_eval.py"


def load_module():
    spec = importlib.util.spec_from_file_location("final_eval", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def setup(tmp_path, monkeypatch):
    module = load_module()
    monkeypatch.setattr(seal, "PREREG_LOCK", seal.PREREG_LOCK)
    monkeypatch.setattr(seal, "PREREG_ROOT", seal.PREREG_ROOT)

    def build(name):
        root = tmp_path / name
        root.mkdir()
        outputs, data, oof, counts = module.build_dry_run(root)
        return module, root, outputs, data, oof, counts

    return build


def run(module, root, outputs, data, oof, counts, **kwargs):
    return module.evaluate(outputs, data, root / "results_final.md", 0, counts, oof, **kwargs)


def openings(outputs):
    entries = [json.loads(line) for line in (outputs / "seal_log.jsonl").read_text().splitlines()]
    return [e for e in entries if "event" not in e], [e for e in entries if e.get("event") == "cache"]


def test_crash_then_resume_gives_same_outputs_with_one_opening(setup, monkeypatch):
    module, *normal = setup("normal")
    run(module, *normal)
    root_n, outputs_n = normal[0], normal[1]

    module, *crashed = setup("plantage")
    root_c, outputs_c, data_c = crashed[0], crashed[1], crashed[2]
    original = module.compute_results

    def boom(*args, **kwargs):
        raise RuntimeError("plantage simulé")

    monkeypatch.setattr(module, "compute_results", boom)
    with pytest.raises(RuntimeError, match="plantage"):
        run(module, *crashed)
    assert (outputs_c / "final_cache" / "X.npz").is_file()
    assert not (outputs_c / "final").exists()
    # La reprise ne doit pas rouvrir le test : le jeu d'origine est retiré du disque.
    monkeypatch.setattr(module, "compute_results", original)
    monkeypatch.setattr(seal, "load_test", lambda *args, **kwargs: pytest.fail("load_test rappelé"))
    for path in data_c.rglob("*.txt"):
        path.write_text("illisible")
    run(module, *crashed, from_cache=True)

    for name in ("hypotheses.csv", "par_modele.csv", "par_famille.csv", "strates_rares.csv"):
        assert (outputs_c / "final" / name).read_bytes() == (outputs_n / "final" / name).read_bytes()
    assert (root_c / "results_final.md").read_bytes() == (root_n / "results_final.md").read_bytes()
    opened, caches = openings(outputs_c)
    assert len(opened) == 1 and opened[0]["purpose"] == "final" and len(caches) == 1
    assert seal.previous_accesses(1, "final", outputs=outputs_c) == 1


def test_second_run_without_from_cache_refused(setup):
    module, *args = setup("a")
    run(module, *args)
    with pytest.raises(SystemExit, match="--from-cache"):
        run(module, *args)
    assert len(openings(args[1])[0]) == 1


def test_from_cache_refused_if_absent_or_altered(setup):
    module, *args = setup("b")
    with pytest.raises(SystemExit, match="absent"):
        run(module, *args, from_cache=True)
    assert not (args[1] / "seal_log.jsonl").exists()
    run(module, *args)
    (args[1] / "final_cache" / "meta.csv").write_text("altere")
    with pytest.raises(SystemExit, match="SHA-256"):
        run(module, *args, from_cache=True)


def test_cache_holds_units_and_labels(setup):
    module, *args = setup("c")
    run(module, *args)
    meta = pd.read_csv(args[1] / "final_cache" / "meta.csv")
    normal = meta[meta["classe"] == "Normal"]
    attack = meta[meta["classe"] != "Normal"]
    assert (normal["groupe"] == normal["trace_id"]).all() and (normal["y"] == -1).all()
    assert (attack["groupe"] == attack["dossier"]).all() and (attack["y"] == 1).all()
    assert (attack["famille"] == attack["classe"]).all()


def test_s_xi0_column(setup):
    module, *args = setup("d")
    run(module, *args)
    table = pd.read_csv(args[1] / "final" / "par_modele.csv").set_index("modele")
    assert {"S_xi0_normal", "S_xi0_attack"} <= set(table.columns)
    meta = pd.read_csv(args[1] / "final_cache" / "meta.csv")
    from scipy.sparse import load_npz

    from hids.training import load_frozen

    X = load_npz(args[1] / "final_cache" / "X.npz")
    manifest = json.loads((args[1] / "models" / "MANIFEST.json").read_text())
    row = next(r for r in manifest if r["modele"] == "svc")
    frozen = load_frozen(args[1] / "models", row)
    scores = frozen["model"].decision_function(frozen["preprocessor"].transform(X, meta["longueur"].to_numpy()))
    margins = meta["y"].to_numpy() * scores
    assert table.loc["svc", "S_xi0_normal"] == pytest.approx(np.mean(margins[meta["y"] == -1] >= 1))
    assert table.loc["svc", "S_xi0_attack"] == pytest.approx(np.mean(margins[meta["y"] == 1] >= 1))
    source = SCRIPT.read_text(encoding="utf-8")
    hypotheses = source[source.index("def s_hypothesis") : source.index("final_dir = outputs")]
    assert "S_xi0" not in hypotheses


@pytest.mark.parametrize(
    "arguments,message",
    [(["--final", "--dry-run-dir", "x"], "incompatibles"), (["--dry-run", "--from-cache"], "incompatibles"), ([], "exactement"), (["--dry-run-dir", "x"], "demande --dry-run")],
)
def test_invalid_option_combinations(arguments, message):
    result = subprocess.run([sys.executable, str(SCRIPT), *arguments], capture_output=True, text=True)
    assert result.returncode != 0 and message in result.stderr


def test_no_other_script_reads_cache():
    others = [path.name for path in (ROOT / "scripts").glob("*.py") if path != SCRIPT and "final_cache" in path.read_text(encoding="utf-8")]
    assert others == []
    assert "final_cache" not in (ROOT / "src" / "hids" / "seal.py").read_text(encoding="utf-8")


def test_h3_reference_matches_script_source():
    summary = ROOT / "outputs" / "results" / "oof_summary.csv"
    if not summary.is_file():
        pytest.skip("oof_summary.csv absent : partie E non exécutée")
    value = pd.read_csv(summary).set_index("modele").loc["class_cal|p=0.9|gaussian", "S_normal"]
    text = (ROOT / "docs" / "prereg.md").read_text(encoding="utf-8")
    found = re.search(r"Référence de H3 : (\d),(\d+)", text)
    assert found is not None
    assert float(f"{found.group(1)}.{found.group(2)}") == round(float(value), 3)
    assert 'set_index("modele").loc[name, "S_normal"]' in SCRIPT.read_text(encoding="utf-8")
