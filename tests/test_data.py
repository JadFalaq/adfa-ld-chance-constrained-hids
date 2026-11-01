import pytest

from hids.data import ATTACK_CLASSES, COLUMNS, list_traces


def make_tree(root):
    (root / "Training_Data_Master").mkdir(parents=True)
    (root / "Validation_Data_Master").mkdir()
    for name in ("UTD-0002", "UTD-0001"):
        (root / "Training_Data_Master" / f"{name}.txt").write_text("1 2 3\n")
    (root / "Validation_Data_Master" / "UVD-0001.txt").write_text("1 2 3\n")
    for attack in ATTACK_CLASSES:
        for number in (1, 2, 7, 8, 10):
            folder = root / "Attack_Data_Master" / f"{attack}_{number}"
            folder.mkdir(parents=True)
            (folder / f"UAD-{attack}-{number}-1.txt").write_text("4 5\n")
    return root


@pytest.fixture
def tree(tmp_path):
    return make_tree(tmp_path / "data")


def test_columns_and_trace_id(tree):
    df = list_traces(tree)
    assert list(df.columns) == COLUMNS
    assert df["trace_id"].is_unique
    row = df[df["trace_id"] == "Adduser_7/UAD-Adduser-7-1"].iloc[0]
    assert row["path"] == "Attack_Data_Master/Adduser_7/UAD-Adduser-7-1.txt"
    assert row["class"] == "Adduser"
    assert row["folder"] == "Adduser_7"
    assert (tree / row["path"]).is_file()


def test_split_boundaries(tree):
    df = list_traces(tree).set_index("folder")
    for number, split in ((1, "train"), (7, "train"), (8, "test"), (10, "test")):
        assert df.loc[f"Web_Shell_{number}", "split"] == split


def test_normal_split(tree):
    df = list_traces(tree)
    normal = df[df["class"] == "Normal"]
    assert normal.set_index("folder")["split"].to_dict() == {
        "Training_Data_Master": "train",
        "Validation_Data_Master": "test",
    }


def test_meterpreter_not_confused_with_java_meterpreter(tree):
    df = list_traces(tree)
    assert set(df.loc[df["class"] == "Meterpreter", "folder"].str[:4]) == {"Mete"}
    assert set(df.loc[df["class"] == "Java_Meterpreter", "folder"].str[:4]) == {"Java"}


def test_deterministic_numeric_folder_order(tree):
    df = list_traces(tree)
    assert df.equals(list_traces(tree))
    adduser = df[df["class"] == "Adduser"]["folder"].tolist()
    assert adduser == [f"Adduser_{n}" for n in (1, 2, 7, 8, 10)]
    normal = df[df["folder"] == "Training_Data_Master"]["trace_id"].tolist()
    assert normal == ["Training_Data_Master/UTD-0001", "Training_Data_Master/UTD-0002"]


def test_hidden_and_macosx_ignored(tree):
    reference = list_traces(tree)
    (tree / "Validation_Data_Master" / ".DS_Store").write_text("x")
    (tree / "Attack_Data_Master" / ".DS_Store").write_text("x")
    (tree / "Attack_Data_Master" / "__MACOSX").mkdir()
    (tree / "Training_Data_Master" / "__MACOSX").mkdir()
    (tree / "Attack_Data_Master" / "Adduser_1" / "._UAD.txt").write_text("x")
    assert list_traces(tree).equals(reference)


def test_does_not_read_files(tree):
    (tree / "Validation_Data_Master" / "UVD-0002.txt").write_bytes(b"\xff\xfe not text")
    assert "Validation_Data_Master/UVD-0002" in set(list_traces(tree)["trace_id"])


def test_missing_root(tmp_path):
    with pytest.raises(FileNotFoundError, match="absent"):
        list_traces(tmp_path / "absent")


@pytest.mark.parametrize(
    "name", ["Training_Data_Master", "Validation_Data_Master", "Attack_Data_Master"]
)
def test_missing_master_folder(tree, name):
    (tree / name).rename(tree / "renamed")
    with pytest.raises(FileNotFoundError, match=name):
        list_traces(tree)


def test_attack_class_without_folder(tree):
    for number in (1, 2, 7, 8, 10):
        folder = tree / "Attack_Data_Master" / f"Web_Shell_{number}"
        (folder / f"UAD-Web_Shell-{number}-1.txt").unlink()
        folder.rmdir()
    with pytest.raises(FileNotFoundError, match="Web_Shell"):
        list_traces(tree)


@pytest.mark.parametrize("name", ["Adduser_11", "Adduser_0", "Unknown_1", "Adduser"])
def test_unexpected_attack_folder(tree, name):
    (tree / "Attack_Data_Master" / name).mkdir()
    with pytest.raises(ValueError, match=name):
        list_traces(tree)


def test_nested_folder_rejected(tree):
    (tree / "Training_Data_Master" / "nested").mkdir()
    with pytest.raises(ValueError, match="nested"):
        list_traces(tree)


def test_unknown_split(tree):
    with pytest.raises(ValueError, match="random"):
        list_traces(tree, split="random")
