import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix, save_npz

from hids import seal
from hids.baselines import attack_score, check_dataset, cross_validate, cv_groups, cv_splits, make_diag_model, make_models
from hids.data import NORMAL_CLASS, list_traces
from hids.evaluate import binary_rates, classification_summary, clopper_pearson, cluster_bootstrap_rate, confusion, dr_at_fpr
from hids.report import upsert_section

ROOT = Path(__file__).resolve().parents[1]


def real_train_meta():
    df = list_traces(ROOT / "ADFA-LD")
    train = df[df["split"] == "train"]
    return train.rename(columns={"class": "classe", "folder": "dossier"}).reset_index(drop=True)


@pytest.mark.parametrize(
    "k,n,low,high",
    [(0, 10, 0.0, 0.30850), (10, 10, 0.69150, 1.0), (5, 10, 0.18709, 0.81291)],
)
def test_clopper_pearson_reference_values(k, n, low, high):
    assert clopper_pearson(k, n) == pytest.approx((low, high), abs=1e-4)


def test_binary_rates_count_any_family_as_detection():
    y_true = ["A", "B", "B", "Normal", "Normal", "Normal", "Normal"]
    y_pred = ["B", "B", "Normal", "A", "Normal", "Normal", "Normal"]
    rates = binary_rates(y_true, y_pred)
    assert (rates["tp"], rates["fn"], rates["fp"], rates["tn"]) == (2, 1, 1, 3)
    assert rates["dr"] == pytest.approx(2 / 3)
    assert rates["fpr"] == pytest.approx(1 / 4)


def test_classification_summary_hand_example():
    y_true = ["A", "A", "B", "Normal", "Normal", "Normal"]
    y_pred = ["A", "B", "B", "Normal", "Normal", "A"]
    summary = classification_summary(y_true, y_pred, ("A", "B", "Normal"))
    assert summary["accuracy"] == pytest.approx(4 / 6)
    assert summary["balanced_accuracy"] == pytest.approx((0.5 + 1 + 2 / 3) / 3)
    assert summary["baseline_always_normal"] == pytest.approx(0.5)
    assert summary["recall_A"] == pytest.approx(0.5)
    assert summary["n_B"] == 1


def test_confusion_keeps_all_labels():
    matrix = confusion(["A"], ["A"], ("A", "B"))
    assert matrix.tolist() == [[1, 0], [0, 0]]


def test_groups_folder_for_attack_trace_for_normal():
    meta = pd.DataFrame(
        {"trace_id": ["a/1", "a/2", "n1"], "classe": ["Adduser", "Adduser", NORMAL_CLASS], "dossier": ["a", "a", "T"]}
    )
    assert cv_groups(meta).tolist() == ["a", "a", "n1"]


def test_no_attack_folder_or_trace_across_a_fold():
    meta = real_train_meta()
    splits = cv_splits(meta, 42)
    assert len(splits) == 5
    attacks = meta["classe"] != NORMAL_CLASS
    for train_index, val_index in splits:
        train, val = meta.iloc[train_index], meta.iloc[val_index]
        assert not set(train.loc[attacks, "dossier"].dropna()) & set(val.loc[attacks, "dossier"].dropna())
        assert not set(train["trace_id"]) & set(val["trace_id"])


def test_cross_validate_is_deterministic():
    rng = np.random.default_rng(0)
    classes = ["Adduser", NORMAL_CLASS]
    meta = pd.DataFrame(
        {
            "trace_id": [f"t{i}" for i in range(50)],
            "classe": [classes[0]] * 25 + [classes[1]] * 25,
            "dossier": [f"d{i % 5}" for i in range(25)] + ["T"] * 25,
        }
    )
    X = csr_matrix(rng.poisson(2, size=(50, 6)))
    make = lambda: make_models(42)["RandomForest"]  # noqa: E731
    assert cross_validate(make, X, meta, 42) == cross_validate(make, X, meta, 42)


def test_all_models_fixed_and_seeded():
    models = make_models(42)
    assert sorted(models) == ["DecisionTree", "LinearSVC", "LogisticRegression", "MultinomialNB", "RandomForest"]
    assert models["RandomForest"].n_estimators == 300


def test_check_dataset_rejects_wrong_counts_and_columns():
    meta = pd.DataFrame({"classe": ["A", "A", "B"]})
    matrix = csr_matrix(np.zeros((3, 4)))
    check_dataset(matrix, meta, {"A": 2, "B": 1}, n_columns=4)
    with pytest.raises(AssertionError):
        check_dataset(matrix, meta, {"A": 3}, n_columns=4)
    with pytest.raises(AssertionError):
        check_dataset(matrix, meta, {"A": 2, "B": 1}, n_columns=5)
    with pytest.raises(AssertionError):
        check_dataset(csr_matrix(np.zeros((2, 4))), meta, {"A": 2, "B": 1})


def test_previous_accesses_counts_allowed_only(tmp_path):
    lines = [
        {"allowed": True, "n": 3, "purpose": "assignment", "grouping": "category"},
        {"allowed": False, "n": 5, "purpose": "assignment", "grouping": "category"},
        {"allowed": True, "n": 5, "purpose": "exploratory", "grouping": "category"},
    ]
    (tmp_path / "seal_log.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    assert seal.previous_accesses(3, "assignment", outputs=tmp_path) == 1
    assert seal.previous_accesses(5, "assignment", outputs=tmp_path) == 0
    assert seal.previous_accesses(7, "assignment", outputs=tmp_path / "absent") == 0


def test_cluster_bootstrap_wider_than_clopper_pearson_on_correlated_clusters():
    # Grappes parfaitement corrélées : toutes les traces d'un dossier ont le même résultat.
    detected, clusters, strata = [], [], []
    for family in range(6):
        for folder in range(3):
            outcome = folder != 0
            detected += [outcome] * 15
            clusters += [f"{family}_{folder}"] * 15
            strata += [family] * 15
    low, high = cluster_bootstrap_rate(detected, clusters, strata, 2000, 42)
    cp_low, cp_high = clopper_pearson(sum(detected), len(detected))
    assert high - low > cp_high - cp_low


def test_cluster_bootstrap_deterministic_and_degenerate_case():
    detected = [True, False, True, True]
    clusters = ["a", "a", "b", "c"]
    strata = ["x", "x", "x", "y"]
    assert cluster_bootstrap_rate(detected, clusters, strata, 200, 1) == cluster_bootstrap_rate(
        detected, clusters, strata, 200, 1
    )
    assert cluster_bootstrap_rate([True] * 4, clusters, strata, 200, 1) == (1.0, 1.0)


def test_dr_at_fpr_hand_example():
    is_attack = [1, 1, 1, 0, 0, 0, 0]
    score = [9, 5, 1, 7, 2, 0, -1]
    # Sans fausse alarme, seule l'attaque 9 passe ; avec une sur quatre, 9 et 5 passent.
    assert dr_at_fpr(is_attack, score, 0.0) == pytest.approx(1 / 3)
    assert dr_at_fpr(is_attack, score, 0.25) == pytest.approx(2 / 3)


def test_attack_score_is_max_attack_minus_normal():
    class Model:
        classes_ = ["A", "B", NORMAL_CLASS]

        def predict_proba(self, X):
            return np.array([[0.1, 0.3, 0.6], [0.5, 0.2, 0.3]])

    assert attack_score(Model(), None) == pytest.approx([-0.3, 0.2])


def test_make_diag_model_only_changes_requested_parameters():
    model = make_diag_model("LinearSVC", 42, None, 5)
    assert model.class_weight is None and model.max_iter == 5
    assert make_models(42)["LinearSVC"].class_weight == "balanced"


def test_load_test_writes_reason(tmp_path):
    folder = tmp_path / "datasets"
    folder.mkdir()
    save_npz(folder / "test_n3.npz", csr_matrix(np.eye(2)))
    pd.DataFrame({"classe": ["A", "B"]}).to_csv(folder / "test_meta.csv", index=False)
    with pytest.warns(UserWarning):
        seal.load_test(3, "assignment", outputs=tmp_path, reason="motif")
    entry = json.loads((tmp_path / "seal_log.jsonl").read_text().splitlines()[-1])
    assert entry["reason"] == "motif"


def test_upsert_section_keeps_other_content(tmp_path):
    path = tmp_path / "r.md"
    path.write_text("# T\n\n## A\n\nun\n\n## B\n\ndeux\n")
    upsert_section(path, "C", "trois")
    upsert_section(path, "A", "nouveau")
    assert path.read_text() == "# T\n\n## A\n\nnouveau\n\n## B\n\ndeux\n\n## C\n\ntrois\n"
