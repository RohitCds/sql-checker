"""Where the benchmark questions live, and how to read them.

Three question sets are used:
- BIRD dev (2024-06-27 release): the full 1,534-question dev set from
  dev.zip, with its own copy of the databases. The main data set.
- Mini-Dev 2024: a 500-question subset of the above, from minidev.zip.
  The first pilot ran on it. Question 137 appears twice in it.
- Mini-Dev 2026 ("Mini-Dev 1024"): a newer, much harder 500-question set
  from Hugging Face (birdsql/bird_mini_dev), one JSON object per line.
  Too hard for our free writers (5-12% correct); kept for a side note.

All three use the same 11 databases.
"""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MINIDEV_2024_DIR = PROJECT_ROOT / "data/minidev/minidev/MINIDEV"
DATABASES_DIR = MINIDEV_2024_DIR / "dev_databases"
QUESTIONS_2024 = MINIDEV_2024_DIR / "mini_dev_sqlite.json"
QUESTIONS_2026 = PROJECT_ROOT / "data/minidev_2026/mini_dev_sqlite.jsonl"
BIRD_DEV_DIR = PROJECT_ROOT / "data/bird_dev/dev_20240627"
BIRD_DEV_QUESTIONS = BIRD_DEV_DIR / "dev.json"
BIRD_DEV_DATABASES = BIRD_DEV_DIR / "dev_databases"


def load_questions(path: str | Path) -> list[dict]:
    """Read a question file: a JSON list (.json) or one object per line (.jsonl)."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def database_path(databases_dir: str | Path, db_id: str) -> Path:
    """The SQLite file for one database, e.g. .../superhero/superhero.sqlite."""
    return Path(databases_dir) / db_id / f"{db_id}.sqlite"
