"""Tables, figures et traçabilité des exécutions."""
import json
import platform
import subprocess
from importlib.metadata import version
import hashlib
from datetime import datetime, timezone
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def git_hash():
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def write_run_info(path, seed, duration_s, packages=()):
    """Écrit le hash git, les versions, la seed et la durée d'une exécution."""
    run_info = {
        "git_hash": git_hash(),
        "python": platform.python_version(),
        "versions": {name: version(name) for name in packages},
        "seed": seed,
        "duration_s": round(duration_s, 3),
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    Path(path).write_text(json.dumps(run_info, indent=2), encoding="utf-8")


def upsert_section(path, title, body):
    """Ajoute ou remplace une section `## title` sans toucher au reste du document."""
    path = Path(path)
    lines = path.read_text(encoding="utf-8").rstrip("\n").split("\n")
    heading = f"## {title}"
    section = [heading, "", *body.rstrip("\n").split("\n")]
    if heading in lines:
        start = lines.index(heading)
        end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
        tail = ["", *lines[end:]] if end < len(lines) else []
        lines = lines[:start] + section + tail
    else:
        lines += ["", *section]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def markdown_table(frame):
    """Tableau Markdown, sans dépendance supplémentaire."""
    columns = [str(column) for column in frame.columns]
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for row in frame.itertuples(index=False):
        cells = ["" if value is None or value != value else (f"{value:.4f}" if isinstance(value, float) else str(value)) for value in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


RESULTS = (
    ("baselines/results_test.csv", "A (étape 3)", "descriptif, test du devoir"),
    ("baselines/results_cv.csv", "A (étape 3)", "descriptif"),
    ("baselines/cluster_ci.csv", "étape 3b", "descriptif"),
    ("baselines_diag/sensitivity.csv", "étape 3b", "exploratoire"),
    ("normal_diag/cv_similarity.csv", "étape 3c", "exploratoire"),
    ("sim_calibration/calibration_par_type.csv", "étape 5", "descriptif"),
    ("montecarlo_v1/table.csv", "étape 6", "descriptif, non interprétable hors p = 0,80"),
    ("montecarlo/table.csv", "étape 6b", "descriptif"),
    ("montecarlo_hd/table_hd.csv", "étape 6c", "descriptif"),
    ("montecarlo_hd/table_tampon.csv", "étape 6c", "descriptif"),
    ("montecarlo_cal/table.csv", "étape 6d", "descriptif"),
    ("representation/rank_diag.csv", "partie A", "descriptif"),
    ("representation_cv/summary.csv", "partie A", "descriptif"),
    ("representation_cv/top5.csv", "partie A", "descriptif"),
    ("counts/per_call.csv", "partie B", "descriptif"),
    ("scores/normalite.csv", "partie C", "descriptif"),
    ("scores/ellipse.csv", "partie C", "descriptif"),
    ("discrete/gram_spectres.csv", "partie D", "descriptif"),
    ("results/oof_summary.csv", "partie E", "descriptif"),
    ("results/lofo.csv", "partie E", "descriptif"),
    ("results/coherence_etape3.csv", "partie E", "descriptif"),
    ("extensions/risque_couverture.csv", "partie H", "exploratoire"),
    ("extensions/insertion_simulee.csv", "partie H", "exploratoire"),
    ("extensions/insertion_robuste.csv", "partie H", "exploratoire"),
    ("extensions/balayage_ridge.csv", "partie H", "exploratoire"),
    ("final/par_modele.csv", "étape 13", "confirmatoire"),
    ("final/hypotheses.csv", "étape 13", "confirmatoire"),
    ("results_v2/oof_summary.csv", "après étape 13", "descriptif, seuil corrigé"),
    ("strates/strates.csv", "piste 4", "exploratoire, postérieur"),
)
FIGURES = (
    ("montecarlo_v1/S_vs_p.png", "étape 6"), ("montecarlo/S_vs_p.png", "étape 6b"), ("representation/spectres.png", "étape 7a"),
    ("counts/rootogramme.png", "partie B"), ("counts/dispersion_moyenne.png", "partie B"), ("scores/qqplot.png", "partie C"),
    ("final/resultats.png", "étape 13"),
)


def assemble_report(outputs, index_path):
    """Copie tables et figures dans outputs/report/, avec une version Markdown, et écrit l'index des résultats."""
    outputs = Path(outputs)
    target = outputs / "report"
    target.mkdir(parents=True, exist_ok=True)
    lines = ["# Index des résultats", "", "| Résultat | Partie | Statut | Présent |", "| --- | --- | --- | --- |"]
    for relative, part, status in RESULTS:
        source = outputs / relative
        present = source.is_file()
        lines.append(f"| `outputs/{relative}` | {part} | {status} | {'oui' if present else 'non'} |")
        if present:
            flat = relative.replace("/", "__")
            shutil.copyfile(source, target / flat)
            table = pd.read_csv(source)
            head = "" if len(table) <= 500 else f"{len(table)} lignes, 500 premières.\n\n"
            (target / flat.replace(".csv", ".md")).write_text(head + markdown_table(table.head(500)) + "\n", encoding="utf-8", newline="\n")
    for relative, part in FIGURES:
        source = outputs / relative
        present = source.is_file()
        lines.append(f"| `outputs/{relative}` | {part} | figure | {'oui' if present else 'non'} |")
        if present:
            shutil.copyfile(source, target / relative.replace("/", "__"))
    Path(index_path).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return lines


def traceability(root, outputs, config, data_root, requirements):
    """Provenance et hash. Pour le test, seuls les noms de fichiers sont hachés. Tous les chemins sont relatifs."""
    root, outputs, data_root = Path(root), Path(outputs), Path(data_root)

    def file_hash(path):
        return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None

    def names_hash(folder):
        names = sorted(p.relative_to(data_root).as_posix() for p in folder.rglob("*") if p.is_file() and not p.name.startswith("."))
        return {"fichiers": len(names), "sha256_noms": hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()}

    packages = {}
    for line in Path(requirements).read_text(encoding="utf-8").split():
        name = line.split("==")[0]
        packages[name] = version(name)
    manifest_path = outputs / "models" / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else []
    return {
        "python": platform.python_version(),
        "paquets": packages,
        "git_hash": git_hash(),
        "graines": {key: value for key, value in config.items() if "seed" in key},
        "sha256": {
            "config_yaml": file_hash(root / "config.yaml"),
            "prereg_md": file_hash(root / "docs" / "prereg.md"),
            "manifest_modeles": file_hash(manifest_path),
            "train_meta": file_hash(outputs / "datasets" / "train_meta.csv"),
        },
        "listes_de_fichiers": {name: names_hash(data_root / name) for name in ("Attack_Data_Master", "Training_Data_Master", "Validation_Data_Master") if (data_root / name).is_dir()},
        "modeles_geles": {row["modele"]: row["sha256"] for row in manifest},
        "provenance_adfa_ld": "ADFA-LD, Australian Defence Force Academy Linux Dataset (Creech et Hu, UNSW Canberra), reçu dans le dossier du projet ; lecture seule",
        "verrou_present": (root / "docs" / "prereg.lock.json").is_file(),
    }
