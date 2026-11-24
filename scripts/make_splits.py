"""Fix, once, which databases are held out for testing and which
questions form the pilot. Run before looking at any model result, and
commit the output so the choice can be checked later.

The choice is random with a fixed seed: nobody picks databases by hand,
and anyone rerunning this script gets the same answer.

Usage: uv run python scripts/make_splits.py
"""

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "data/minidev/minidev/MINIDEV/mini_dev_sqlite.json"
OUT = ROOT / "splits/split.json"
SEED = 20261119  # the date the split was fixed
HELD_OUT_COUNT = 3
PILOT_SIZE = 100


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} already exists. The split is fixed; do not redo it.")
    questions = json.loads(QUESTIONS.read_text())
    databases = sorted({q["db_id"] for q in questions})

    rng = random.Random(SEED)
    held_out = sorted(rng.sample(databases, HELD_OUT_COUNT))
    pilot = sorted(rng.sample([q["question_id"] for q in questions], PILOT_SIZE))

    split = {
        "seed": SEED,
        "note": "Databases chosen at random before any model result was seen.",
        "test_databases": held_out,
        "train_databases": [d for d in databases if d not in held_out],
        "pilot_question_ids": pilot,
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(split, indent=2) + "\n")
    print(json.dumps({k: v for k, v in split.items() if k != "pilot_question_ids"}, indent=2))


if __name__ == "__main__":
    main()
