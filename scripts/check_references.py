"""Run every reference query in a question file through the harness.

This is a health check of the data and the harness, not an experiment:
a reference query that errors or times out means that question cannot be
used for labelling.

Usage (from the project folder):
  uv run python scripts/check_references.py \
      data/minidev_2026/mini_dev_sqlite.jsonl \
      data/minidev/minidev/MINIDEV/dev_databases
"""

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlcheck.harness import label_query, run_query  # noqa: E402
from sqlcheck.questions import load_questions  # noqa: E402


def main(questions_file: str, databases_dir: str) -> None:
    questions = load_questions(questions_file)
    statuses = Counter()
    by_db = Counter()
    empty = 0
    slowest = []
    problems = []

    for q in questions:
        db_id = q["db_id"]
        db_path = Path(databases_dir) / db_id / f"{db_id}.sqlite"
        result = run_query(db_path, q["SQL"])
        statuses[result.status] += 1
        by_db[db_id] += 1
        slowest.append((result.seconds, q["question_id"], db_id))
        if result.status != "ok":
            problems.append((q["question_id"], db_id, result.status, result.error))
            continue
        if not result.rows:
            empty += 1
        # A query compared with itself must always be labelled correct.
        label = label_query(db_path, q["SQL"], q["SQL"], reference_result=result)
        if label.verdict != "correct":
            problems.append((q["question_id"], db_id, "self_mismatch", label.reason))

    print(f"questions: {len(questions)}   databases: {len(by_db)}")
    print(f"reference query status: {dict(statuses)}")
    print(f"reference queries returning no rows: {empty}")
    print("slowest five (seconds, question, database):")
    for seconds, qid, db_id in sorted(slowest, reverse=True)[:5]:
        print(f"  {seconds:6.2f}  {qid}  {db_id}")
    print(f"problems: {len(problems)}")
    for problem in problems:
        print("  ", problem)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
