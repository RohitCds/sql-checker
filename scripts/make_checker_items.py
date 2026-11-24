"""Collect the queries the checkers will judge, with their outputs.

The checkers judge every query both writers wrote for the 3 test databases
(351 questions x 2 writers = 702 queries). For each one this script runs
the query and records what it returned, as the exact text a checker sees
in the "with output" version (sqlcheck.prompts.describe_output).

The labels (correct / wrong) are deliberately left out of this file, so
nothing about the right answer can reach the checker. Only each query's
text is read from the labels folder, so the writers' own output files
(generations/) work just as well; the Kaggle notebook uses those and checks
its file is byte-for-byte the one made on the Mac.

Writes <out-dir>/items.jsonl and schemas.json.

Usage (from the project folder):
  uv run python scripts/make_checker_items.py
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sqlcheck.harness import run_query  # noqa: E402
from sqlcheck.prompts import describe_output, load_schema  # noqa: E402
from sqlcheck.questions import BIRD_DEV_DATABASES, BIRD_DEV_QUESTIONS, database_path, load_questions  # noqa: E402

LABELS = ROOT / "outputs/bird_dev/labels"
OUT_DIR = ROOT / "outputs/bird_dev/checker"
SPLIT = ROOT / "splits/split.json"
WRITERS = ("qwen_coder_14b", "gemma3_12b")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels-dir", type=Path, default=LABELS, help="folder with one <writer>.jsonl per writer")
    parser.add_argument("--questions", type=Path, default=BIRD_DEV_QUESTIONS)
    parser.add_argument("--databases", type=Path, default=BIRD_DEV_DATABASES)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    test_dbs = json.loads(SPLIT.read_text())["test_databases"]
    questions = {q["question_id"]: q for q in load_questions(args.questions)}
    items, skipped = [], 0
    for writer in WRITERS:
        # Sorted by question, so the file is the same whichever folder it is built from.
        records = sorted(map(json.loads, (args.labels_dir / f"{writer}.jsonl").open()), key=lambda r: r["question_id"])
        for record in records:
            if record["db_id"] not in test_dbs:
                continue
            if record["sql"] is None:  # nothing to judge; counted wrong when scoring
                skipped += 1
                continue
            q = questions[record["question_id"]]
            result = run_query(database_path(args.databases, q["db_id"]), record["sql"])
            items.append({
                "item_id": f"{writer}-{q['question_id']}",
                "writer": writer,
                "question_id": q["question_id"],
                "db_id": q["db_id"],
                "question": q["question"],
                "evidence": q["evidence"],
                "sql": record["sql"],
                "output": describe_output(result),
                "output_status": result.status,
                "rows_returned": len(result.rows),
            })

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "items.jsonl").open("w") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    schemas = {db: load_schema(database_path(args.databases, db)) for db in test_dbs}
    (args.out_dir / "schemas.json").write_text(json.dumps(schemas, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(items)} queries to judge ({skipped} without SQL left out), written to {args.out_dir}")


if __name__ == "__main__":
    main()
