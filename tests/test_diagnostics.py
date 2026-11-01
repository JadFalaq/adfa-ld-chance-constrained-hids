import ast
import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from hids.data import ATTACK_CLASSES
from hids.diagnostics import jaccard_matrix, nearest_neighbour_similarity, similarity_components, subsample_normals

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "scripts" / "02_build_datasets.py"
DIAG = ROOT / "scripts" / "03d_normal_diagnostics.py"


def test_jaccard_hand_example():
    # Les comptes sont binarisés. Lignes : {0,1}, {1,2}, {0,1} et vide.
    X = csr_matrix([[5, 2, 0], [0, 1, 7], [1, 1, 0], [0, 0, 0]])
    expected = [
        [1, 1 / 3, 1, 0],
        [1 / 3, 1, 1 / 3, 0],
        [1, 1 / 3, 1, 0],
        [0, 0, 0, 0],
    ]
    assert jaccard_matrix(X) == pytest.approx(np.array(expected))


def test_nearest_neighbour_excludes_self():
    similarity = np.array([[1.0, 0.2, 0.5], [0.2, 1.0, 0.1], [0.5, 0.1, 1.0]])
    assert nearest_neighbour_similarity(similarity, ~np.eye(3, dtype=bool)).tolist() == [0.5, 0.2, 0.5]


def test_components_small_graph():
    similarity = np.eye(5)
    similarity[0, 1] = similarity[1, 0] = 0.9
    similarity[1, 2] = similarity[2, 1] = 0.7
    similarity[3, 4] = similarity[4, 3] = 0.69
    # tau = 0,7 : la chaîne 0-1-2 est transitive, 3 et 4 restent seuls.
    labels = similarity_components(similarity, 0.7)
    assert labels[0] == labels[1] == labels[2]
    assert len(set(labels)) == 3
    assert len(set(similarity_components(similarity, 0.9))) == 4


def test_subsample_reproducible_nested_keeps_attacks():
    is_normal = np.array([True] * 20 + [False] * 5)
    train_index = np.arange(25)
    draw = lambda frac: subsample_normals(train_index, is_normal, frac, np.random.default_rng(7))  # noqa: E731
    assert draw(0.5).tolist() == draw(0.5).tolist()
    half, quarter = draw(0.5), draw(0.25)
    assert set(range(20, 25)) <= set(quarter)
    assert int(is_normal[quarter].sum()) == 5 and int(is_normal[half].sum()) == 10
    assert set(quarter) <= set(half)
    assert draw(1.0).tolist() == list(range(25))


def test_script_does_not_import_seal():
    tree = ast.parse(DIAG.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names.add(node.module)
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
    assert "seal" not in names and "hids.seal" not in names


def test_script_leaves_seal_log_unchanged(tmp_path):
    rng = np.random.default_rng(0)
    data = tmp_path / "data"

    def write(folder, name, low, high):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(" ".join(map(str, rng.integers(low, high, size=40))))

    for index in range(15):
        write(data / "Training_Data_Master", f"t{index}.txt", 1, 6)
    write(data / "Validation_Data_Master", "v.txt", 1, 6)
    for offset, attack in enumerate(ATTACK_CLASSES):
        for number in (1, 2, 3, 4, 5, 6, 7, 8):
            for trace in range(2):
                write(data / "Attack_Data_Master" / f"{attack}_{number}", f"a{trace}.txt", 6 + offset, 10 + offset)
    config = tmp_path / "config.yaml"
    config.write_text("data_root: data\nseed: 42\nsplit: first7\nn_values: [3]\ntop_frac: 0.3\n")
    outputs = tmp_path / "outputs"
    common = ["--config", str(config), "--outputs", str(outputs)]
    subprocess.run([sys.executable, str(BUILD), *common, "--n", "3"], check=True, capture_output=True)
    log = outputs / "seal_log.jsonl"
    log.write_text('{"sentinelle": true}\n')
    before = hashlib.sha256(log.read_bytes()).hexdigest()
    report = tmp_path / "report.md"
    report.write_text("# R\n")
    subprocess.run([sys.executable, str(DIAG), *common, "--report", str(report)], check=True, capture_output=True)
    assert hashlib.sha256(log.read_bytes()).hexdigest() == before
    assert "## Diagnostic des normales (train seulement)" in report.read_text(encoding="utf-8")
    assert (outputs / "normal_diag" / "run_info.json").is_file()
