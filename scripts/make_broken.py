"""Build the deliberately broken queries for the training databases.

For each correct query, make every variant the three breakers can make
(see sqlcheck/breakers.py), run each one, and keep at most one variant per
kind whose result really differs from the original. The choice among
qualifying variants is random but seeded, so reruns give the same file.

Only the 8 training databases are used: the test set holds real model
mistakes only.

Usage (from the project folder):
  uv run python scripts/make_broken.py                  (BIRD dev references)
  uv run python scripts/make_broken.py --limit 20       (quick look)
  uv run python scripts/make_broken.py \\
      --questions data/minidev/minidev/MINIDEV/mini_dev_sqlite.json \\
      --databases data/minidev/minidev/MINIDEV/dev_databases \\
      --out outputs/minidev2024/broken_dry_run.jsonl
"""

import argparse
import json
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sqlcheck.breakers import KINDS, all_variants, normalise  # noqa: E402
from sqlcheck.harness import EqualityRules, label_query, results_equal, run_query  # noqa: E402
from sqlcheck.questions import BIRD_DEV_DATABASES, BIRD_DEV_QUESTIONS, database_path, load_questions  # noqa: E402

SPLIT = ROOT / "splits/split.json"
OUT = ROOT / "outputs/bird_dev/broken_references.jsonl"
SEED = 20261123

# Broken variants that take longer than this are dropped rather than waited
# for; the original queries still get the usual 30 seconds.
VARIANT_RULES = EqualityRules(timeout_seconds=10.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, default=BIRD_DEV_QUESTIONS)
    parser.add_argument("--databases", type=Path, default=BIRD_DEV_DATABASES)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--limit", type=int, help="only the first N training questions")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    train_dbs = set(json.loads(SPLIT.read_text())["train_databases"])
    questions = [q for q in load_questions(args.questions) if q["db_id"] in train_dbs]
    seen, unique = set(), []
    for q in questions:
        if q["question_id"] not in seen:
            seen.add(q["question_id"])
            unique.append(q)
    questions = unique[: args.limit] if args.limit else unique
    print(f"{len(questions)} training questions", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(lambda q: break_one(q, args.databases), questions))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    with args.out.open("w") as out:
        for records, counts in results:
            stats.update(counts)
            for record in records:
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
    print_summary(stats, len(questions), args.out)


def break_one(q: dict, databases: Path) -> tuple[list[dict], Counter]:
    """All kept variants for one question, plus counts for the summary."""
    counts = Counter()
    db = database_path(databases, q["db_id"])
    original = q["SQL"]
    reference = run_query(db, original)
    if reference.status != "ok":
        counts["skipped: reference failed"] += 1
        return [], counts

    # The parser rewrites SQL text slightly. Skip any query whose rewritten
    # form (with nothing broken) already gives a different answer.
    try:
        rewritten = run_query(db, normalise(original))
        variants = all_variants(original, db)
    except Exception:  # sqlglot could not read or rewrite this query
        counts["skipped: could not parse"] += 1
        return [], counts
    if rewritten.status != "ok" or not results_equal(rewritten.rows, reference.rows):
        counts["skipped: rewrite changes result"] += 1
        return [], counts

    qualifying = {kind: [] for kind in KINDS}
    for v in variants:
        counts[f"made: {v.kind}"] += 1
        label = label_query(db, v.sql, original, VARIANT_RULES, reference_result=reference)
        if label.reason == "different_result":
            qualifying[v.kind].append((v, len(label.generated.rows)))
        else:
            counts[f"dropped ({label.reason}): {v.kind}"] += 1

    rng = random.Random(f"{SEED}-{q['question_id']}")
    records = []
    for kind, options in qualifying.items():
        if not options:
            continue
        # Prefer variants that still return rows: an empty answer is caught by
        # the simple "no rows means wrong" rule, so it teaches the checker little.
        with_rows = [o for o in options if o[1] > 0]
        chosen, n_rows = rng.choice(with_rows or options)
        counts[f"kept: {kind}"] += 1
        if n_rows == 0:
            counts[f"kept but returns no rows: {kind}"] += 1
        records.append({
            "question_id": q["question_id"],
            "db_id": q["db_id"],
            "kind": kind,
            "detail": chosen.detail,
            "original_sql": original,
            "original_sql_normalised": normalise(original),
            "sql": chosen.sql,  # already in the parser's style
            "rows_returned": n_rows,
            "verdict": "wrong",
            "reason": "different_result",
            "source": "reference",
        })
    if records:
        counts["questions with a kept variant"] += 1
    return records, counts


def print_summary(stats: Counter, n_questions: int, out: Path) -> None:
    print(f"\n--- summary ({n_questions} questions) ---")
    for key in sorted(stats):
        print(f"  {key}: {stats[key]}")
    kept = sum(stats[f"kept: {k}"] for k in KINDS)
    print(f"broken queries kept: {kept}, written to {out}")


if __name__ == "__main__":
    main()
