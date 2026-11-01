import logging
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml

from hids.data import ATTACK_CLASSES, list_traces
from hids.ngrams import brute_force_count, count_ngrams, format_counts, ngrams_of

ROOT = Path(__file__).resolve().parents[1]
STATEMENT_TRACE = [265, 168, 168, 265, 168, 168, 168, 265, 168, 265, 168, 168]
EXPECTED_TRAIN = {
    "Adduser": 56,
    "Hydra_FTP": 115,
    "Hydra_SSH": 117,
    "Java_Meterpreter": 84,
    "Meterpreter": 55,
    "Web_Shell": 78,
    "Normal": 833,
}


def write_trace(folder, name, tokens):
    path = folder / name
    path.write_text(" ".join(map(str, tokens)) + "\n")
    return path


def test_statement_example(tmp_path):
    expected = {
        (265, 168, 168): 3,
        (168, 168, 265): 2,
        (168, 265, 168): 3,
        (168, 168, 168): 1,
        (265, 168, 265): 1,
    }
    assert Counter(ngrams_of(STATEMENT_TRACE, 3)) == expected
    assert brute_force_count(STATEMENT_TRACE, 3) == expected
    assert count_ngrams([write_trace(tmp_path, "t.txt", STATEMENT_TRACE)], 3) == expected


def test_short_trace_gives_empty_counter_and_is_logged(tmp_path, caplog):
    path = write_trace(tmp_path, "short.txt", [1, 2, 3, 4, 5])
    with caplog.at_level(logging.WARNING, logger="hids.ngrams"):
        counts = count_ngrams([path], 7)
    assert counts == Counter()
    assert () not in counts
    assert "short.txt" in caplog.text


def test_empty_file_gives_no_empty_key(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("")
    assert count_ngrams([path], 3) == Counter()


@pytest.mark.parametrize("n", [3, 5, 7])
def test_matches_brute_force_on_random_traces(n):
    rng = np.random.default_rng(42)
    for _ in range(50):
        length = int(rng.integers(0, 200))
        tokens = rng.integers(1, 6, size=length).tolist()
        assert Counter(ngrams_of(tokens, n)) == brute_force_count(tokens, n)


def test_no_ngram_across_two_files(tmp_path):
    paths = [write_trace(tmp_path, "a.txt", [1, 2, 3]), write_trace(tmp_path, "b.txt", [4, 5, 6])]
    assert count_ngrams(paths, 3) == {(1, 2, 3): 1, (4, 5, 6): 1}


def test_independent_of_file_order(tmp_path):
    rng = np.random.default_rng(42)
    paths = [
        write_trace(tmp_path, f"{i}.txt", rng.integers(1, 6, size=40).tolist()) for i in range(10)
    ]
    forward = count_ngrams(paths, 3)
    backward = count_ngrams(paths[::-1], 3)
    assert forward == backward
    assert format_counts(forward) == format_counts(backward)


def test_format_sorted_by_frequency_then_numeric_order():
    counter = Counter({(10, 1): 2, (9, 1): 2, (100, 1): 5})
    assert format_counts(counter) == ["100 1 -->5", "9 1 -->2", "10 1 -->2"]


def test_train_counts_match_audit():
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    df = list_traces(ROOT / config["data_root"], split=config["split"])
    by_class = df[df["split"] == "train"]["class"].value_counts().to_dict()
    assert by_class == EXPECTED_TRAIN
    assert sum(by_class[c] for c in ATTACK_CLASSES) == 505
