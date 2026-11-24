"""Build the labelled examples for training and testing the small checker.

Three files, one line per example (fields explained in
sqlcheck/training_data.py), plus the schemas they refer to:

  train.jsonl       the 6 training databases:
                      writer queries (both writers, real labels),
                      broken queries (deliberately wrong),
                      their reference queries (correct);
  validation.jsonl  the 2 validation databases: writer queries only;
  test.jsonl        the 3 test databases: writer queries only, the same
                    702 queries the large checkers judged;
  schemas.json      each database's CREATE TABLE statements.

Every query is run again here and its output stored as the text a
checker sees (sqlcheck.prompts.describe_output), exactly as for the large
checkers. The test outputs are checked against the large checkers' items.

Usage (from the project folder):
  uv run python scripts/make_training_data.py
"""

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sqlcheck.harness import run_query  # noqa: E402
from sqlcheck.prompts import describe_output, load_schema  # noqa: E402
from sqlcheck.questions import BIRD_DEV_DATABASES, BIRD_DEV_QUESTIONS, database_path, load_questions  # noqa: E402
from sqlcheck.training_data import TRAINING_DIR  # noqa: E402

LABELS = ROOT / "outputs/bird_dev/labels"
BROKEN = ROOT / "outputs/bird_dev/broken_references.jsonl"
CHECKER_ITEMS = ROOT / "outputs/bird_dev/checker/items.jsonl"
SPLIT = ROOT / "splits/split.json"
VALIDATION = ROOT / "splits/validation.json"
WRITERS = ("qwen_coder_14b", "gemma3_12b")
SOURCE_ORDER = {"writer": 0, "broken": 1, "reference": 2}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=TRAINING_DIR)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    test_dbs = set(json.loads(SPLIT.read_text())["test_databases"])
    v = json.loads(VALIDATION.read_text())
    validation_dbs, train_dbs = set(v["validation_databases"]), set(v["train_databases"])
    split_of = {**{d: "test" for d in test_dbs}, **{d: "validation" for d in validation_dbs}, **{d: "train" for d in train_dbs}}
    questions = {q["question_id"]: q for q in load_questions(BIRD_DEV_QUESTIONS)}

    # 1. What to run: (example fields without the output, sql to run)
    todo = []
    for writer in WRITERS:
        for r in map(json.loads, (LABELS / f"{writer}.jsonl").open()):
            if r["sql"] is None:  # none in BIRD dev; such a query could not be judged
                continue
            todo.append({"example_id": f"{writer}-{r['question_id']}", "source": "writer", "writer": writer,
                         "broken_kind": None, "question_id": r["question_id"], "sql": r["sql"],
                         "label": int(r["verdict"] == "wrong")})
    broken = [b for b in map(json.loads, BROKEN.open()) if b["db_id"] in train_dbs]
    for b in broken:
        todo.append({"example_id": f"broken-{b['kind']}-{b['question_id']}", "source": "broken", "writer": None,
                     "broken_kind": b["kind"], "question_id": b["question_id"], "sql": b["sql"], "label": 1,
                     "expected_rows": b["rows_returned"]})
    references = {b["question_id"]: b["original_sql_normalised"] for b in broken}
    for qid, sql in references.items():
        todo.append({"example_id": f"reference-{qid}", "source": "reference", "writer": None,
                     "broken_kind": None, "question_id": qid, "sql": sql, "label": 0})

    # 2. Run everything and record the output.
    def run(e):
        q = questions[e["question_id"]]
        result = run_query(database_path(BIRD_DEV_DATABASES, q["db_id"]), e["sql"])
        out = {
            "example_id": e["example_id"], "split": split_of[q["db_id"]], "source": e["source"],
            "writer": e["writer"], "broken_kind": e["broken_kind"], "question_id": q["question_id"],
            "db_id": q["db_id"], "question": q["question"], "evidence": q["evidence"], "sql": e["sql"],
            "label": e["label"], "output": describe_output(result), "output_status": result.status,
            "rows_returned": len(result.rows),
        }
        return out, e.get("expected_rows")

    print(f"running {len(todo)} queries ...", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        done = list(pool.map(run, todo))

    # 3. Checks.
    problems = Counter()
    for e, expected_rows in done:
        if e["source"] == "broken" and expected_rows is not None and e["rows_returned"] != expected_rows:
            problems["broken query returned a different number of rows than when it was made"] += 1
        if e["source"] == "reference" and e["output_status"] != "ok":
            problems["reference query did not run"] += 1
    checker_items = {i["item_id"]: i for i in map(json.loads, CHECKER_ITEMS.open())}
    test = [e for e, _ in done if e["split"] == "test"]
    assert len(test) == len(checker_items), f"{len(test)} test examples but {len(checker_items)} checker items"
    for e in test:
        item = checker_items[e["example_id"]]
        assert (e["sql"], e["output"]) == (item["sql"], item["output"]), f"{e['example_id']} differs from the checker items"

    # 4. Write.
    args.out_dir.mkdir(parents=True, exist_ok=True)
    examples = sorted((e for e, _ in done), key=lambda e: (SOURCE_ORDER[e["source"]], e["question_id"], e["example_id"]))
    for split in ("train", "validation", "test"):
        with (args.out_dir / f"{split}.jsonl").open("w") as f:
            for e in examples:
                if e["split"] == split:
                    f.write(json.dumps(e, ensure_ascii=False) + "\n")
    used_dbs = sorted({e["db_id"] for e in examples})
    schemas = {db: load_schema(database_path(BIRD_DEV_DATABASES, db)) for db in used_dbs}
    (args.out_dir / "schemas.json").write_text(json.dumps(schemas, indent=1, ensure_ascii=False) + "\n")

    # 5. Summary.
    print(f"test outputs match the {len(checker_items)} large-checker items")
    for split in ("train", "validation", "test"):
        rows = [e for e in examples if e["split"] == split]
        print(f"\n{split}: {len(rows)} examples from {len({e['db_id'] for e in rows})} databases")
        for source in SOURCE_ORDER:
            sub = [e for e in rows if e["source"] == source]
            if sub:
                wrong = [e for e in sub if e["label"] == 1]
                look = Counter("fails to run" if e["output_status"] != "ok" else "no rows" if e["rows_returned"] == 0
                               else "has rows" for e in wrong)
                print(f"  {source:9s}: {len(sub) - len(wrong):4d} correct, {len(wrong):4d} wrong  (wrong ones: {dict(look)})")
    for problem, n in problems.items():
        print(f"warning: {n} x {problem}")
    print(f"\nwritten to {args.out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
