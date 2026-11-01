"""Inventaire des traces ADFA-LD : aucun fichier de trace n'est ouvert ici."""
import re
from pathlib import Path

import pandas as pd

ATTACK_CLASSES = (
    "Adduser",
    "Hydra_FTP",
    "Hydra_SSH",
    "Java_Meterpreter",
    "Meterpreter",
    "Web_Shell",
)
NORMAL_CLASS = "Normal"
TRAIN_DIR = "Training_Data_Master"
TEST_DIR = "Validation_Data_Master"
ATTACK_DIR = "Attack_Data_Master"
COLUMNS = ["trace_id", "path", "class", "folder", "split"]

_ATTACK_FOLDER = re.compile(rf"({'|'.join(ATTACK_CLASSES)})_(\d+)")


def _is_ignored(path):
    return path.name.startswith(".") or path.name == "__MACOSX"


def _visible_children(folder):
    return sorted((p for p in folder.iterdir() if not _is_ignored(p)), key=lambda p: p.name)


def _require_dir(path):
    if not path.is_dir():
        raise FileNotFoundError(f"Dossier attendu introuvable : {path}")


def _attack_split(folder_number, folder_name):
    if 1 <= folder_number <= 7:
        return "train"
    if 8 <= folder_number <= 10:
        return "test"
    raise ValueError(f"Numéro de dossier d'attaque hors de 1..10 : {folder_name}")


def _folder_rows(root, folder, trace_class, split):
    rows = []
    for path in _visible_children(folder):
        if not path.is_file():
            raise ValueError(f"Sous-dossier inattendu dans un dossier de traces : {path}")
        rows.append(
            {
                "trace_id": f"{folder.name}/{path.stem}",
                "path": path.relative_to(root).as_posix(),
                "class": trace_class,
                "folder": folder.name,
                "split": split,
            }
        )
    return rows


def list_traces(root, split="first7"):
    """Renvoie un DataFrame d'une ligne par trace, dans un ordre déterministe.

    Colonnes : trace_id, path (relatif à root, séparateurs /), class, folder, split.
    Un dossier maître absent ou une classe d'attaque sans dossier lève
    FileNotFoundError. Le nombre de dossiers par attaque n'est pas imposé ici : il
    est contrôlé par l'audit.
    """
    if split != "first7":
        raise ValueError(f"Split non pris en charge : {split!r} (attendu : 'first7')")

    root = Path(root)
    _require_dir(root)
    for name in (TRAIN_DIR, TEST_DIR, ATTACK_DIR):
        _require_dir(root / name)

    attack_folders = []
    for folder in _visible_children(root / ATTACK_DIR):
        match = _ATTACK_FOLDER.fullmatch(folder.name) if folder.is_dir() else None
        if match is None:
            raise ValueError(f"Élément inattendu dans {ATTACK_DIR} : {folder}")
        attack_folders.append((match.group(1), int(match.group(2)), folder))
    attack_folders.sort(key=lambda item: item[:2])

    missing = sorted(set(ATTACK_CLASSES) - {item[0] for item in attack_folders})
    if missing:
        raise FileNotFoundError(f"Aucun dossier dans {root / ATTACK_DIR} pour : {', '.join(missing)}")

    rows = []
    for trace_class, number, folder in attack_folders:
        rows += _folder_rows(root, folder, trace_class, _attack_split(number, folder.name))
    rows += _folder_rows(root, root / TRAIN_DIR, NORMAL_CLASS, "train")
    rows += _folder_rows(root, root / TEST_DIR, NORMAL_CLASS, "test")
    return pd.DataFrame(rows, columns=COLUMNS)
