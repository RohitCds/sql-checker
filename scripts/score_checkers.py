"""Score the stage 2 checkers: how often do they catch the wrong queries?

Each checker judged all 702 test-database queries (its own and the other
writer's), once seeing only the query and once also seeing its output.

Vocabulary
- "catch rate": of the truly wrong queries, the share the checker called
  WRONG. Higher is better.
- "pass rate": of the truly correct queries, the share it called CORRECT.
  Higher is better. A checker that calls everything WRONG catches all the
  wrong ones but passes nothing, so the two numbers go together.
- "AUROC": pick one wrong and one correct query at random; the chance the
  checker gave the wrong one the lower probability of being correct
  (ties count half). 0.5 is guessing, 1.0 is perfect ranking. It uses
  p_verdict, the model's token probability for its verdict.
- "95% interval": from a bootstrap: redraw the 351 questions with
  replacement 2,000 times, recompute, and keep the middle 95%. Both
  writers' queries for a question are drawn together, since they share
  the question.

Usage (from the project folder):
  uv run python scripts/score_checkers.py
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHECKER = ROOT / "outputs/bird_dev/checker"
LABELS = ROOT / "outputs/bird_dev/labels"
MODELS = ("qwen_coder_14b", "gemma3_12b")
CONDITIONS = ("without_output", "with_output")


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f]


def auroc(wrong_scores: list[float], correct_scores: list[float]) -> float:
    """Chance a wrong query gets a lower P(correct) than a correct one.

    Computed from ranks (the Mann-Whitney U statistic), with ties
    sharing their average rank, so it is exact and fast.
    """
    if not wrong_scores or not correct_scores:
        return float("nan")
    pooled = sorted([(s, 1) for s in wrong_scores] + [(s, 0) for s in correct_scores])
    rank_sum_correct, i = 0.0, 0
    while i < len(pooled):
        j = i
        while j < len(pooled) and pooled[j][0] == pooled[i][0]:
            j += 1
        average_rank = (i + 1 + j) / 2  # ranks i+1 .. j
        rank_sum_correct += average_rank * sum(1 - flag for _, flag in pooled[i:j])
        i = j
    n_c, n_w = len(correct_scores), len(wrong_scores)
    u = rank_sum_correct - n_c * (n_c + 1) / 2
    return u / (n_c * n_w)


def scores(rows: list[dict]) -> dict:
    """rows: dicts with is_wrong (truth), called_wrong (bool), p (P(correct))."""
    wrong = [r for r in rows if r["is_wrong"]]
    right = [r for r in rows if not r["is_wrong"]]
    out = {
        "n_wrong": len(wrong),
        "n_correct": len(right),
        "catch": sum(r["called_wrong"] for r in wrong) / len(wrong) if wrong else float("nan"),
        "pass": sum(not r["called_wrong"] for r in right) / len(right) if right else float("nan"),
    }
    if all(r["p"] is not None for r in rows):
        out["auroc"] = auroc([r["p"] for r in wrong], [r["p"] for r in right])
    out["accuracy"] = sum(r["called_wrong"] == r["is_wrong"] for r in rows) / len(rows)
    return out


def bootstrap(rows: list[dict], stat, n: int, seed: int) -> tuple[float, float]:
    """95% interval of stat(rows), redrawing whole questions."""
    by_q = defaultdict(list)
    for r in rows:
        by_q[r["question_id"]].append(r)
    qids = sorted(by_q)
    rng = random.Random(seed)
    values = []
    for _ in range(n):
        sample = [r for q in rng.choices(qids, k=len(qids)) for r in by_q[q]]
        v = stat(sample)
        if v == v:  # skip nan
            values.append(v)
    values.sort()
    return values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=CHECKER / "scores.json")
    args = parser.parse_args()

    truth = {}
    for m in MODELS:
        for r in read_jsonl(LABELS / f"{m}.jsonl"):
            truth[f"{m}-{r['question_id']}"] = r["verdict"]
    items = {i["item_id"]: i for i in read_jsonl(CHECKER / "items.jsonl")}

    def kind(item: dict) -> str:
        """What a wrong query looks like from its output."""
        if item["output_status"] != "ok":
            return "fails to run"
        if item["rows_returned"] == 0:
            return "no rows"
        return "wrong answer, has rows"

    table = {}  # (checker, condition) -> rows
    for checker in MODELS:
        records = read_jsonl(CHECKER / "checks" / f"{checker}.jsonl")
        seen = {(r["item_id"], r["condition"]) for r in records}
        assert len(seen) == len(records) == 2 * len(items), f"{checker}: expected {2 * len(items)} unique checks"
        for r in records:
            item = items[r["item_id"]]
            table.setdefault((checker, r["condition"]), []).append({
                "question_id": r["question_id"],
                "writer": r["writer"],
                "own": r["writer"] == checker,
                "kind": kind(item),
                "is_wrong": truth[r["item_id"]] == "wrong",
                "called_wrong": r["verdict"] != "correct",  # no verdict counts as WRONG
                "p": r["p_verdict"],
            })

    # Baselines use the same 702 queries; no model involved.
    some_rows = table[(MODELS[0], CONDITIONS[0])]
    baselines = {
        "always pass": [{**r, "called_wrong": False, "p": None} for r in some_rows],
        "error or no rows = wrong": [{**r, "called_wrong": r["kind"] != "wrong answer, has rows", "p": None} for r in some_rows],
    }

    n_items = len(some_rows)
    n_wrong = sum(r["is_wrong"] for r in some_rows)
    print(f"{n_items} queries on the test databases, {n_wrong} truly wrong, {n_items - n_wrong} truly correct")
    kinds = defaultdict(int)
    for r in some_rows:
        if r["is_wrong"]:
            kinds[r["kind"]] += 1
    print("the wrong ones:", dict(kinds))

    results = {"baselines": {}, "checkers": {}}
    print("\n== Baselines")
    for name, rows in baselines.items():
        s = scores(rows)
        results["baselines"][name] = s
        print(f"  {name:26s} catch {s['catch']:6.1%}   pass {s['pass']:6.1%}")

    print(f"\n== Checkers (95% intervals from {args.resamples} resamples of questions)")
    ci = lambda rows, key: bootstrap(rows, lambda x: scores(x).get(key, float("nan")), args.resamples, args.seed)
    for (checker, condition), rows in sorted(table.items(), key=lambda kv: (MODELS.index(kv[0][0]), CONDITIONS.index(kv[0][1]))):
        s = scores(rows)
        s["intervals"] = {k: ci(rows, k) for k in ("catch", "pass", "auroc")}
        s["own"] = scores([r for r in rows if r["own"]])
        s["other"] = scores([r for r in rows if not r["own"]])
        s["catch_by_kind"] = {
            k: (sum(r["called_wrong"] for r in rows if r["is_wrong"] and r["kind"] == k), kinds[k]) for k in kinds
        }
        results["checkers"][f"{checker} / {condition}"] = s
        iv = s["intervals"]
        print(f"\n  {checker} / {condition}")
        print(f"    catch {s['catch']:6.1%} [{iv['catch'][0]:.1%}, {iv['catch'][1]:.1%}]"
              f"   pass {s['pass']:6.1%} [{iv['pass'][0]:.1%}, {iv['pass'][1]:.1%}]"
              f"   AUROC {s['auroc']:.3f} [{iv['auroc'][0]:.3f}, {iv['auroc'][1]:.3f}]")
        for part in ("own", "other"):
            p = s[part]
            print(f"    {part:5s} writer's queries: catch {p['catch']:6.1%} of {p['n_wrong']:3d}"
                  f"   pass {p['pass']:6.1%} of {p['n_correct']:3d}   AUROC {p['auroc']:.3f}")
        print("    caught, by kind of wrong query:",
              ", ".join(f"{k} {c}/{n}" for k, (c, n) in s["catch_by_kind"].items()))

    print("\n== Does seeing the output help? (with minus without, 95% interval)")
    results["output_effect"] = {}
    for checker in MODELS:
        a, b = table[(checker, "without_output")], table[(checker, "with_output")]
        paired = [{**x, "with": y} for x, y in zip(
            sorted(a, key=lambda r: (r["writer"], r["question_id"])),
            sorted(b, key=lambda r: (r["writer"], r["question_id"])))]
        effect = {}
        for key in ("catch", "pass", "auroc"):
            diff = lambda rows: scores([r["with"] for r in rows]).get(key, float("nan")) - scores(rows).get(key, float("nan"))
            effect[key] = (diff(paired), *bootstrap(paired, diff, args.resamples, args.seed))
        results["output_effect"][checker] = effect
        print(f"  {checker:15s} " + "   ".join(
            f"{k} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for k, v in effect.items()))

    args.out.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {args.out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
