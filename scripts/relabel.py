"""Redo the labels of model-written queries on this Mac.

Kaggle wrote the SQL and labelled it as it went, but its processors are
slower, so a few reference queries hit the time limit there. This script
re-runs everything here, with two improvements:
- per-question limits (sqlcheck.harness.limits_for): references get up to
  300 s and 2 million rows; a model's query gets at least as much room as
  its question's reference needs;
- BIRD's extra accepted answers for tied results (dev_tied_append.json):
  a query matching either answer counts as correct.

Kaggle's labels are kept in each record as kaggle_verdict / kaggle_reason.

Writes outputs/bird_dev/labels/<model>.jsonl, one line per question.

Usage (from the project folder):
  uv run python scripts/relabel.py
  uv run python scripts/relabel.py --limit 20     (quick look)
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sqlcheck.harness import REFERENCE_RULES, label_against, run_query  # noqa: E402
from sqlcheck.questions import BIRD_DEV_DATABASES, BIRD_DEV_DIR, BIRD_DEV_QUESTIONS, database_path, load_questions  # noqa: E402

GENERATIONS = ROOT / "outputs/bird_dev/generations"
LABELS = ROOT / "outputs/bird_dev/labels"
TIED = BIRD_DEV_DIR / "dev_tied_append.json"
SPLIT = ROOT / "splits/split.json"
MODELS = ("qwen_coder_14b", "gemma3_12b")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    questions = {q["question_id"]: q for q in load_questions(BIRD_DEV_QUESTIONS)}
    tied = {t["question_id"]: t["SQL"] for t in json.loads(TIED.read_text())}
    generations = {m: {r["question_id"]: r for r in map(json.loads, (GENERATIONS / f"{m}.jsonl").open())} for m in MODELS}
    ids = sorted(questions)[: args.limit] if args.limit else sorted(questions)

    def job(qid):
        q = questions[qid]
        db = database_path(BIRD_DEV_DATABASES, q["db_id"])
        references = [("main", run_query(db, q["SQL"], REFERENCE_RULES))]
        alt = tied.get(qid)
        if alt and alt.strip() != q["SQL"].strip():
            references.append(("tied", run_query(db, alt, REFERENCE_RULES)))
        out = {}
        for m in MODELS:
            g = generations[m][qid]
            label, verdict, reason, matched = label_against(db, g["sql"], references)
            out[m] = {
                **{k: g[k] for k in ("question_id", "db_id", "difficulty", "model", "sql", "raw_reply", "input_tokens", "output_tokens")},
                "verdict": verdict,
                "reason": reason,
                "matched_reference": matched,
                "rows_returned": len(label.generated.rows) if label else None,
                "query_seconds": round(label.generated.seconds, 3) if label else None,
                "reference_seconds": round(references[0][1].seconds, 3),
                "kaggle_verdict": g["verdict"],
                "kaggle_reason": g["reason"],
            }
        return out

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(job, ids))

    LABELS.mkdir(parents=True, exist_ok=True)
    for m in MODELS:
        with (LABELS / f"{m}.jsonl").open("w") as f:
            for r in results:
                f.write(json.dumps(r[m], ensure_ascii=False) + "\n")
    summarise([r[m] for r in results for m in MODELS])


def summarise(records: list[dict]) -> None:
    test_dbs = set(json.loads(SPLIT.read_text())["test_databases"])
    by_model = defaultdict(list)
    for r in records:
        by_model[r["model"]].append(r)
    for model, rows in by_model.items():
        print(f"\n=== {model} ({len(rows)} questions)")
        for part, keep in (("all", lambda r: True), ("train dbs", lambda r: r["db_id"] not in test_dbs), ("test dbs", lambda r: r["db_id"] in test_dbs)):
            sub = [r for r in rows if keep(r)]
            v = Counter(r["verdict"] for r in sub)
            usable = v["correct"] + v["wrong"]
            if not usable:
                continue
            print(f"  {part:9s}: {v['correct']} correct, {v['wrong']} wrong, {v['unusable']} unusable"
                  f"  ({v['correct'] / usable:.1%} correct)")
        print(f"  reasons: {dict(Counter(r['reason'] for r in rows))}")
        print(f"  matched the tied answer: {sum(r['matched_reference'] == 'tied' for r in rows)}")
        changes = Counter(f"{r['kaggle_verdict']} -> {r['verdict']}" for r in rows if r["kaggle_verdict"] != r["verdict"])
        print(f"  changed from Kaggle: {dict(changes) or 'none'}")
        wrong = [r for r in rows if r["verdict"] == "wrong"]
        empty = sum(r["rows_returned"] == 0 for r in wrong)
        errors = sum(r["reason"] in ("error", "no_sql", "timeout", "row_limit") for r in wrong)
        print(f"  of {len(wrong)} wrong: {errors} fail to run, {empty} return no rows, {len(wrong) - errors - empty} return a wrong non-empty answer")


if __name__ == "__main__":
    main()
