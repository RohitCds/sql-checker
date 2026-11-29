"""Collect every wrong test query with what is needed to say what is wrong with it.

For each of the 219 truly wrong queries on the test databases: the
question and hint, the query and its output, and BIRD's reference query
(plus its accepted alternative, if any) and the reference's output. These
are the cases tagged by kind of mistake (outputs/bird_dev/mistakes/tags.jsonl).

Writes outputs/bird_dev/mistakes/cases.jsonl, hard cases first (wrong
queries that run and return rows), then those returning no rows, then
those that fail to run.

Usage (from the project folder):
  uv run python scripts/make_mistake_cases.py
  uv run python scripts/make_mistake_cases.py --show 0:20    (print cases 0-19 compactly)
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from score_checkers import kind, load_truth_and_items  # noqa: E402

from sqlcheck.harness import REFERENCE_RULES, run_query  # noqa: E402
from sqlcheck.prompts import describe_output  # noqa: E402
from sqlcheck.questions import BIRD_DEV_DATABASES, BIRD_DEV_DIR, BIRD_DEV_QUESTIONS, database_path, load_questions  # noqa: E402

OUT = ROOT / "outputs/bird_dev/mistakes/cases.jsonl"
KIND_ORDER = {"has rows": 0, "no rows": 1, "fails to run": 2}


def build() -> list[dict]:
    truth, items = load_truth_and_items()
    questions = {q["question_id"]: q for q in load_questions(BIRD_DEV_QUESTIONS)}
    tied = {t["question_id"]: t["SQL"] for t in json.loads((BIRD_DEV_DIR / "dev_tied_append.json").read_text())}
    cases = []
    for item_id, item in items.items():
        if truth[item_id] != "wrong":
            continue
        q = questions[item["question_id"]]
        db = database_path(BIRD_DEV_DATABASES, item["db_id"])
        reference = run_query(db, q["SQL"], REFERENCE_RULES)
        cases.append({
            "item_id": item_id, "writer": item["writer"], "question_id": item["question_id"],
            "db_id": item["db_id"], "difficulty": q["difficulty"], "kind": kind(item),
            "question": item["question"], "evidence": item["evidence"],
            "sql": item["sql"], "output": describe_output(run_query(db, item["sql"]), max_rows=8),
            "reference_sql": q["SQL"], "alternative_reference_sql": tied.get(item["question_id"]),
            "reference_output": describe_output(reference, max_rows=8),
        })
    cases.sort(key=lambda c: (KIND_ORDER[c["kind"]], c["db_id"], c["question_id"], c["writer"]))
    return cases


def show(cases: list[dict], lo: int, hi: int) -> None:
    for n, c in enumerate(cases[lo:hi], lo):
        print(f"### {n} {c['item_id']} [{c['kind']}, {c['difficulty']}, {c['db_id']}]")
        print(f"Q: {c['question']}\nHint: {c['evidence']}")
        print(f"QUERY:\n{c['sql']}\nOUT: {c['output']}")
        print(f"REF:\n{c['reference_sql']}\nREF OUT: {c['reference_output']}")
        if c["alternative_reference_sql"]:
            print(f"ALT REF:\n{c['alternative_reference_sql']}")
        print()


REVIEW = OUT.parent / "review_sample.md"
# How many cases of each sort go into the owner's check: mostly the
# runs-and-returns-rows cases, where tagging takes judgement.
REVIEW_PLAN = {"has rows, defensible": 12, "has rows, not defensible": 12, "no rows": 3, "fails to run": 3}


def write_review(seed: int = 0) -> None:
    """A random sample of tagged cases for a second person to check."""
    import random

    cases = {c["item_id"]: c for c in map(json.loads, OUT.open())}
    tags = {t["item_id"]: t for t in map(json.loads, (OUT.parent / "tags.jsonl").open())}

    def sort_of(c):
        if c["kind"] != "has rows":
            return c["kind"]
        return "has rows, defensible" if tags[c["item_id"]]["defensible"] else "has rows, not defensible"

    rng = random.Random(seed)
    picked = []
    for sort, n in REVIEW_PLAN.items():
        pool = sorted(i for i, c in cases.items() if sort_of(c) == sort)
        picked += rng.sample(pool, n)
    rng.shuffle(picked)
    out = [
        "# Check Claude's mistake tags",
        "",
        f"{len(picked)} of the 219 tagged wrong queries, picked at random (seed {seed}): "
        + ", ".join(f"{n} {s}" for s, n in REVIEW_PLAN.items()) + ".",
        "For each, read the question, the query and the reference, then fill in the three lines at the end.",
        "The kinds of mistake are explained in README.md in this folder. \"Defensible\" means a careful person",
        "could accept the query as answering the question, even though BIRD counts it wrong.",
        "",
    ]
    for n, item_id in enumerate(picked, 1):
        c, t = cases[item_id], tags[item_id]
        out += [
            f"## {n}. {item_id} ({c['kind']}, {c['db_id']})", "",
            f"**Question:** {c['question']}  ", f"**Hint:** {c['evidence'] or '(none)'}", "",
            "**Query**", "```sql", c["sql"].strip(), "```", "**Its output**", "```", c["output"], "```",
            "**BIRD's reference**", "```sql", c["reference_sql"].strip(), "```",
            *(["**Accepted alternative**", "```sql", c["alternative_reference_sql"].strip(), "```"] if c["alternative_reference_sql"] else []),
            "**Reference output**", "```", c["reference_output"], "```", "",
            f"**Claude's tag:** `{t['tag']}`" + (f" (also {', '.join(t['also'])})" if t["also"] else "")
            + f"; {'defensible' if t['defensible'] else 'not defensible'}  ",
            f"**Claude's note:** {t['note']}", "",
            "- Agree with the tag? (yes / no):",
            "- Agree it is " + ("defensible" if t["defensible"] else "not defensible") + "? (yes / no):",
            "- Comment:", "",
        ]
    REVIEW.write_text("\n".join(out))
    print(f"wrote {REVIEW.relative_to(ROOT)}: {len(picked)} cases")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", help="print cases lo:hi from the saved file instead of rebuilding")
    parser.add_argument("--review", action="store_true", help="write the sample of tags for a person to check")
    args = parser.parse_args()
    if args.review:
        write_review()
        return
    if args.show:
        cases = [json.loads(line) for line in OUT.open()]
        lo, hi = (int(x) for x in args.show.split(":"))
        show(cases, lo, hi)
        return
    cases = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(c) + "\n" for c in cases))
    counts = {k: sum(c["kind"] == k for c in cases) for k in KIND_ORDER}
    print(f"wrote {OUT.relative_to(ROOT)}: {len(cases)} cases {counts}")


if __name__ == "__main__":
    main()
