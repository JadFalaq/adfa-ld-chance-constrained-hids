"""Tables, figures et traçabilité des exécutions."""
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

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
