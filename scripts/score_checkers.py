"""Score the stage 2 checkers: how often do they catch the wrong queries?

Each checker judged all 702 test-database queries (its own and the other
writer's), once seeing only the query and once also seeing its output.
The terms (catch rate, pass rate, AUROC, cut-off, bootstrap) are
explained in sqlcheck/scoring.py.

What is reported, per checker and condition
- the checker's own verdicts: catch and pass rate; AUROC of p_verdict,
  its token probability that the query is correct;
- catch at a cut-off chosen so 90% of correct queries pass;
- the hard cases: wrong queries that run and return rows, against all
  correct ones. A simple rule ("it failed or returned no rows, so it is
  wrong") already catches every other wrong query, so these are where a
  checker has to earn its place;
- rule + checker: call a query WRONG if the rule or the checker does;
- own vs other writer's queries, and what was caught by kind of query.

Intervals are 95%, from 2,000 redraws of the 351 test questions; both
writers' queries for a question are drawn together.

Usage (from the project folder):
  uv run python scripts/score_checkers.py
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sqlcheck.scoring import NAN, auroc, bootstrap, catch_at_pass  # noqa: E402

CHECKER = ROOT / "outputs/bird_dev/checker"
LABELS = ROOT / "outputs/bird_dev/labels"
MODELS = ("qwen_coder_14b", "gemma3_12b")
CONDITIONS = ("without_output", "with_output")
HAS_ROWS = "has rows"  # the hard kind: the rule cannot catch it
TARGET_PASS = 0.9


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f]


def kind(item: dict) -> str:
    """What a query's output looks like, whether or not it is wrong."""
    if item["output_status"] != "ok":
        return "fails to run"
    if item["rows_returned"] == 0:
        return "no rows"
    return HAS_ROWS


# Row helpers. A row is one check: is_wrong (the truth), called_wrong
# (the checker's verdict), p (its probability the query is correct).

def wrong_p(rows):
    return [r["p"] for r in rows if r["is_wrong"]]


def correct_p(rows):
    return [r["p"] for r in rows if not r["is_wrong"]]


def catch(rows):
    wrong = [r for r in rows if r["is_wrong"]]
    return sum(r["called_wrong"] for r in wrong) / len(wrong) if wrong else NAN


def pass_rate(rows):
    right = [r for r in rows if not r["is_wrong"]]
    return sum(not r["called_wrong"] for r in right) / len(right) if right else NAN


def hard(rows):
    """Correct queries plus the wrong ones that run and return rows."""
    return [r for r in rows if not r["is_wrong"] or r["kind"] == HAS_ROWS]


def with_rule(rows):
    """Also call WRONG anything that failed or returned no rows."""
    return [{**r, "called_wrong": r["called_wrong"] or r["kind"] != HAS_ROWS} for r in rows]


METRICS = {
    "catch": catch,
    "pass": pass_rate,
    "auroc": lambda rows: auroc(wrong_p(rows), correct_p(rows)),
    "catch at 90% pass": lambda rows: catch_at_pass(wrong_p(rows), correct_p(rows), TARGET_PASS),
    "hard: catch": lambda rows: catch(hard(rows)),
    "hard: auroc": lambda rows: auroc(wrong_p(hard(rows)), correct_p(hard(rows))),
    "hard: catch at 90% pass": lambda rows: catch_at_pass(wrong_p(hard(rows)), correct_p(hard(rows)), TARGET_PASS),
    "rule + checker: catch": lambda rows: catch(with_rule(rows)),
    "rule + checker: pass": lambda rows: pass_rate(with_rule(rows)),
}
EFFECTS = ("catch", "pass", "auroc", "catch at 90% pass", "hard: auroc", "hard: catch at 90% pass")


def fmt(name: str, value: float) -> str:
    return f"{value:.3f}" if "auroc" in name else f"{value:.1%}"


def load_truth_and_items() -> tuple[dict, dict]:
    """truth: item_id -> "correct" / "wrong"; items: item_id -> checker item."""
    truth = {}
    for m in MODELS:
        for r in read_jsonl(LABELS / f"{m}.jsonl"):
            truth[f"{m}-{r['question_id']}"] = r["verdict"]
    items = {i["item_id"]: i for i in read_jsonl(CHECKER / "items.jsonl")}
    return truth, items


def load_checker_table() -> dict:
    """(checker, condition) -> rows, each list sorted by (writer, question)."""
    truth, items = load_truth_and_items()
    table = {}
    for checker in MODELS:
        records = read_jsonl(CHECKER / "checks" / f"{checker}.jsonl")
        seen = {(r["item_id"], r["condition"]) for r in records}
        assert len(seen) == len(records) == 2 * len(items), f"{checker}: expected {2 * len(items)} unique checks"
        for r in records:
            table.setdefault((checker, r["condition"]), []).append({
                "question_id": r["question_id"],
                "writer": r["writer"],
                "own": r["writer"] == checker,
                "kind": kind(items[r["item_id"]]),
                "is_wrong": truth[r["item_id"]] == "wrong",
                "called_wrong": r["verdict"] != "correct",  # no verdict counts as WRONG
                "p": r["p_verdict"],
            })
    for rows in table.values():  # same order everywhere, so conditions pair up
        rows.sort(key=lambda r: (r["writer"], r["question_id"]))
    return table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=CHECKER / "scores.json")
    args = parser.parse_args()

    table = load_checker_table()
    some_rows = table[(MODELS[0], CONDITIONS[0])]
    n_wrong = sum(r["is_wrong"] for r in some_rows)
    kinds = Counter(r["kind"] for r in some_rows if r["is_wrong"])
    print(f"{len(some_rows)} queries on the test databases, {n_wrong} truly wrong, {len(some_rows) - n_wrong} truly correct")
    print("the wrong ones:", dict(kinds))
    print("the correct ones:", dict(Counter(r["kind"] for r in some_rows if not r["is_wrong"])))

    results = {"target_pass": TARGET_PASS, "baselines": {}, "checkers": {}, "output_effect": {}}
    print("\n== Baselines (no model)")
    baselines = {
        "always pass": [{**r, "called_wrong": False} for r in some_rows],
        "error or no rows = wrong": [{**r, "called_wrong": r["kind"] != HAS_ROWS} for r in some_rows],
    }
    for name, rows in baselines.items():
        results["baselines"][name] = {"catch": catch(rows), "pass": pass_rate(rows)}
        print(f"  {name:26s} catch {catch(rows):6.1%}   pass {pass_rate(rows):6.1%}")

    print(f"\n== Checkers (95% intervals from {args.resamples} redraws of questions)")
    for checker in MODELS:
        for condition in CONDITIONS:
            rows = table[(checker, condition)]
            intervals = bootstrap(rows, METRICS, args.resamples, args.seed)
            s = {name: {"value": stat(rows), "interval": intervals[name]} for name, stat in METRICS.items()}
            for part, keep in (("own", True), ("other", False)):
                sub = [r for r in rows if r["own"] is keep]
                s[f"{part} writer"] = {"catch": catch(sub), "pass": pass_rate(sub), "auroc": METRICS["auroc"](sub),
                                       "n_wrong": len(wrong_p(sub)), "n_correct": len(correct_p(sub))}
            s["caught by kind"] = {k: [sum(r["called_wrong"] for r in rows if r["is_wrong"] and r["kind"] == k), n]
                                   for k, n in kinds.items()}
            results["checkers"][f"{checker} / {condition}"] = s

            print(f"\n  {checker} / {condition}")
            for name in METRICS:
                lo, hi = s[name]["interval"]
                print(f"    {name:24s} {fmt(name, s[name]['value']):>7s}  [{fmt(name, lo)}, {fmt(name, hi)}]")
            for part in ("own", "other"):
                p = s[f"{part} writer"]
                print(f"    {part:5s} writer's queries: catch {p['catch']:6.1%} of {p['n_wrong']:3d}"
                      f"   pass {p['pass']:6.1%} of {p['n_correct']:3d}   AUROC {p['auroc']:.3f}")
            print("    caught, by kind of wrong query:",
                  ", ".join(f"{k} {c}/{n}" for k, (c, n) in s["caught by kind"].items()))

    print("\n== Does seeing the output help? (with minus without, 95% interval)")
    for checker in MODELS:
        paired = [{**a, "with": b} for a, b in zip(table[(checker, "without_output")], table[(checker, "with_output")])]
        assert all((a["writer"], a["question_id"]) == (a["with"]["writer"], a["with"]["question_id"]) for a in paired)
        diffs = {name: (lambda rows, f=METRICS[name]: f([r["with"] for r in rows]) - f(rows)) for name in EFFECTS}
        intervals = bootstrap(paired, diffs, args.resamples, args.seed)
        results["output_effect"][checker] = {name: {"value": d(paired), "interval": intervals[name]} for name, d in diffs.items()}
        print(f"  {checker}")
        for name, e in results["output_effect"][checker].items():
            # AUROC as a plain difference; rates in percentage points
            show = (lambda v: f"{v:+.3f}") if "auroc" in name else (lambda v: f"{v * 100:+.1f} pts")
            lo, hi = e["interval"]
            print(f"    {name:24s} {show(e['value']):>9s}  [{show(lo)}, {show(hi)}]")

    args.out.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {args.out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
