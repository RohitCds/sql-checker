"""Fix, once, which training databases are held back for validation.

Validation data is what the training loop uses to decide when to stop
and which settings work best, so the model never trains on it. Holding
out whole databases (not random questions) copies the test set, where
every database is new to the model: a checker that only memorised one
database's tables would look good on random questions and fail here.

2 of the 8 training databases, chosen at random with a fixed seed. Only
real model-written queries from them are used for validation; their
broken queries are dropped, so these databases stay unseen.

Usage: uv run python scripts/make_validation_split.py
"""

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPLIT = ROOT / "splits/split.json"
OUT = ROOT / "splits/validation.json"
SEED = 20261124  # the date the validation databases were fixed
HELD_BACK = 2


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} already exists. The choice is fixed; do not redo it.")
    train_dbs = sorted(json.loads(SPLIT.read_text())["train_databases"])
    validation = sorted(random.Random(SEED).sample(train_dbs, HELD_BACK))
    result = {
        "seed": SEED,
        "note": "Chosen at random from the 8 training databases, before any checker was trained.",
        "validation_databases": validation,
        "train_databases": [d for d in train_dbs if d not in validation],
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
