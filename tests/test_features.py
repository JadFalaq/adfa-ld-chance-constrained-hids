import hashlib
import os
import subprocess
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import pandas as pd
import pytest
import yaml
from scipy.sparse import load_npz

from hids import seal
from hids.data import ATTACK_CLASSES, NORMAL_CLASS, list_traces
from hids.features import build_matrix, matrix_from_counters
from hids.ngrams import count_ngrams, document_frequency, select_features, tie_report, top_fraction

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "02_build_datasets.py"
FEATURE_BOUNDS = {3: 6638, 5: 27239, 7: 48536}


def as_counter(pairs):
    return Counter({tuple(map(int, gram)): count for gram, count in pairs})


ADDUSER = as_counter([
    (("240", "102", "221"), 7), (("204", "203", "5"), 2), (("195", "199", "60"), 1),
    (("5", "197", "45"), 1), (("5", "195", "5"), 12), (("6", "220", "4"), 1),
    (("191", "5", "133"), 9), (("13", "45", "5"), 2), (("60", "5", "197"), 4),
    (("3", "142", "7"), 2),
])
HYDRA_FTP = as_counter([
    (("3", "142", "7"), 11), (("219", "311", "240"), 4), (("240", "13", "240"), 1),
    (("33", "168", "146"), 2), (("6", "168", "102"), 3), (("5", "197", "45"), 1),
    (("5", "195", "5"), 2), (("3", "91", "5"), 8), (("42", "120", "197"), 1),
    (("174", "54", "5"), 2), (("6", "63", "6"), 18),
])
NORMAL = as_counter([
    (("195", "10", "41"), 1), (("3", "142", "7"), 3), (("91", "240", "196"), 2),
    (("5", "195", "5"), 2), (("3", "102", "7"), 17), (("3", "195", "195"), 14),
    (("4", "78", "240"), 1), (("33", "195", "192"), 2), (("5", "197", "45"), 15),
    (("199", "45", "192"), 1),
])


def run_script(config, outputs, *n, seed="0", extra=()):
    command = [sys.executable, str(SCRIPT), "--config", str(config), "--outputs", str(outputs), "--n", *map(str, n), *extra]
    env = {**os.environ, "PYTHONHASHSEED": seed}
    subprocess.run(command, check=True, capture_output=True, env=env)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def real_outputs(tmp_path_factory):
    outputs = tmp_path_factory.mktemp("real") / "outputs"
    run_script(ROOT / "config.yaml", outputs, 3, 5, 7)
    return outputs


@pytest.fixture(scope="module")
def real_train():
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    data_root = ROOT / config["data_root"]
    df = list_traces(data_root, split=config["split"])
    return data_root, df[df["split"] == "train"], config["top_frac"]


def test_statement_top_fraction():
    assert top_fraction(ADDUSER, 0.3) == [(5, 195, 5), (191, 5, 133), (240, 102, 221)]
    assert top_fraction(HYDRA_FTP, 0.3) == [(6, 63, 6), (3, 142, 7), (3, 91, 5)]
    assert top_fraction(NORMAL, 0.3) == [(3, 102, 7), (5, 197, 45), (3, 195, 195)]


def test_statement_dataset_rows():
    counters = {"Adduser": ADDUSER, "Hydra_FTP": HYDRA_FTP, "Normal": NORMAL}
    selected = select_features(counters, 0.3, ("Adduser", "Hydra_FTP", "Normal"))
    features = [gram for gram, _, _ in selected]
    assert len(features) == 9
    matrix = matrix_from_counters([ADDUSER, NORMAL], features)
    assert matrix.toarray().tolist() == [
        [12, 9, 7, 0, 2, 0, 0, 1, 0],
        [2, 0, 0, 0, 3, 0, 17, 15, 14],
    ]


def test_floor_and_minimum_of_one():
    assert len(top_fraction(Counter({(i,): 1 for i in range(11)}), 0.3)) == 3
    assert len(top_fraction(Counter({(1,): 1}), 0.3)) == 1
    assert top_fraction(Counter(), 0.3) == []


def test_ties_broken_numerically_and_reported():
    counter = Counter({(10,): 2, (9,): 2, (100,): 2, (1,): 5, (2,): 1, (3,): 1, (4,): 1})
    # 7 distincts donnent 2 retenus : 1 (5 fois) et 9, premier des trois à égalité.
    assert top_fraction(counter, 0.3) == [(1,), (9,)]
    assert tie_report(counter, 0.3) == {
        "ngrammes_distincts": 7,
        "retenus": 2,
        "frequence_dernier_retenu": 2,
        "ngrammes_meme_frequence": 3,
        "coupes_par_departage": 2,
    }


def test_shared_ngram_appears_once_with_first_rank():
    counters = {"A": Counter({(1, 2): 9, (3, 4): 1}), "B": Counter({(1, 2): 4, (5, 6): 7, (7, 8): 1})}
    selected = select_features(counters, 0.5, ("A", "B"))
    assert selected == [((1, 2), "A", 9), ((5, 6), "B", 7)]
    selected = select_features(counters, 1.0, ("A", "B"))
    assert [gram for gram, _, _ in selected] == [(1, 2), (3, 4), (5, 6), (7, 8)]


def test_build_matrix_counts_per_trace(tmp_path):
    first = tmp_path / "a.txt"
    first.write_text("1 2 3 1 2 3\n")
    short = tmp_path / "b.txt"
    short.write_text("1 2\n")
    matrix = build_matrix([first, short], [(2, 3, 1), (1, 2, 3), (9, 9, 9)], 3)
    assert matrix.format == "csr"
    assert matrix.toarray().tolist() == [[1, 2, 0], [0, 0, 0]]


def test_features_same_across_hash_seeds(tmp_path, real_outputs):
    other = tmp_path / "outputs"
    run_script(ROOT / "config.yaml", other, 3, seed="12345")
    assert sha256(other / "datasets" / "features_n3.tsv") == sha256(real_outputs / "datasets" / "features_n3.tsv")


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_no_test_trace_in_train_and_same_columns(real_outputs):
    datasets = real_outputs / "datasets"
    train_meta = pd.read_csv(datasets / "train_meta.csv")
    for n in (3, 5, 7):
        train = load_npz(datasets / f"train_n{n}.npz")
        test, test_meta = seal.load_test(n, "assignment", outputs=real_outputs)
        n_features = sum(1 for _ in (datasets / f"features_n{n}.tsv").open(encoding="utf-8")) - 1
        assert train.shape == (len(train_meta), n_features)
        assert test.shape == (len(test_meta), n_features)
        assert not set(train_meta["trace_id"]) & set(test_meta["trace_id"])
    assert set(train_meta["split"]) == {"train"}
    assert set(test_meta["split"]) == {"test"}


@pytest.mark.parametrize("n", [3, 5, 7])
def test_feature_bounds_and_deduplication(n, real_train, real_outputs):
    data_root, train, frac = real_train
    tops = {}
    for trace_class in (*ATTACK_CLASSES, NORMAL_CLASS):
        paths = [data_root / p for p in train.loc[train["class"] == trace_class, "path"]]
        tops[trace_class] = set(top_fraction(count_ngrams(paths, n), frac))
    assert sum(map(len, tops.values())) == FEATURE_BOUNDS[n]

    tsv = pd.read_csv(real_outputs / "datasets" / f"features_n{n}.tsv", sep="\t")
    assert tsv["ngramme"].is_unique
    assert len(tsv) <= FEATURE_BOUNDS[n]
    if any(a & b for a, b in combinations(tops.values(), 2)):
        assert len(tsv) < FEATURE_BOUNDS[n]


def test_features_ignore_test_traces(tmp_path):
    data = tmp_path / "data"
    for folder, tokens in (("Training_Data_Master", "1 2 3 4"), ("Validation_Data_Master", "7 7 7 7")):
        (data / folder).mkdir(parents=True)
        (data / folder / "t.txt").write_text(tokens)
    for attack in ATTACK_CLASSES:
        for number in (7, 8):
            folder = data / "Attack_Data_Master" / f"{attack}_{number}"
            folder.mkdir(parents=True)
            (folder / "t.txt").write_text("5 6 5 6" if number == 7 else "8 8 8 8")
    config = tmp_path / "config.yaml"
    config.write_text("data_root: data\nseed: 42\nsplit: first7\nn_values: [3]\ntop_frac: 0.3\n")
    before = tmp_path / "before"
    run_script(config, before, 3)
    (data / "Validation_Data_Master" / "t.txt").write_text("9 9 9 9 9")
    after = tmp_path / "after"
    run_script(config, after, 3)
    assert sha256(before / "datasets" / "features_n3.tsv") == sha256(after / "datasets" / "features_n3.tsv")


def test_seal_logs_and_guards(tmp_path, monkeypatch, real_outputs):
    outputs = tmp_path / "outputs"
    (outputs / "datasets").mkdir(parents=True)
    for name in ("test_n3.npz", "test_meta.csv"):
        (outputs / "datasets" / name).write_bytes((real_outputs / "datasets" / name).read_bytes())
    monkeypatch.setattr(seal, "PREREG_LOCK", tmp_path / "absent.json")

    with pytest.raises(PermissionError):
        seal.load_test(3, "final", outputs=outputs)
    with pytest.raises(ValueError):
        seal.load_test(3, "autre", outputs=outputs)
    with pytest.warns(UserWarning, match="assignment"):
        seal.load_test(3, "assignment", outputs=outputs)
    log = pd.read_json(outputs / "seal_log.jsonl", lines=True)
    assert log["purpose"].tolist() == ["final", "autre", "assignment"]
    assert log["allowed"].tolist() == [False, False, True]
    assert log["sha256"].iloc[-1] == sha256(outputs / "datasets" / "test_n3.npz")


def test_document_frequency_counts_traces_not_occurrences(tmp_path):
    first = tmp_path / "a.txt"
    first.write_text("1 2 1 2 1 2")
    second = tmp_path / "b.txt"
    second.write_text("1 2 9")
    assert document_frequency([first, second], 2) == {(1, 2): 2, (2, 1): 1, (2, 9): 1}


def test_support_tie_break_hand_example():
    # 4 distincts à 0,5 : 2 retenus. (1,) passe en tête, puis les trois égalités à 2.
    counter = Counter({(1,): 5, (2,): 2, (3,): 2, (4,): 2})
    assert top_fraction(counter, 0.5) == [(1,), (2,)]
    support = {(1,): 1, (2,): 1, (3,): 2, (4,): 2}
    assert top_fraction(counter, 0.5, support) == [(1,), (3,)]
    assert tie_report(counter, 0.5, support)["coupes_par_departage"] == 2
    selected = select_features({"A": counter}, 0.5, ("A",), {"A": support})
    assert selected == [((1,), "A", 5), ((3,), "A", 2)]


def test_support_variant_deterministic_and_train_only(tmp_path, real_outputs):
    first, second = tmp_path / "first", tmp_path / "second"
    run_script(ROOT / "config.yaml", first, 3, seed="1", extra=("--tie-break", "support"))
    run_script(ROOT / "config.yaml", second, 3, seed="2", extra=("--tie-break", "support"))
    folder = first / "datasets_support"
    assert sha256(folder / "features_n3.tsv") == sha256(second / "datasets_support" / "features_n3.tsv")
    assert not list(folder.glob("test_*"))
    assert not (first / "datasets").exists()
    train = load_npz(folder / "train_n3.npz")
    assert train.shape[0] == 1338


def test_lex_default_unchanged_by_explicit_option(tmp_path, real_outputs):
    explicit = tmp_path / "explicit"
    run_script(ROOT / "config.yaml", explicit, 3, extra=("--tie-break", "lex"))
    for name in ("features_n3.tsv", "train_meta.csv", "test_meta.csv"):
        assert sha256(explicit / "datasets" / name) == sha256(real_outputs / "datasets" / name)
