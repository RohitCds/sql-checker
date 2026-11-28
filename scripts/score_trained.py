"""Score the trained ModernBERT checkers on the test set, next to the large ones.

Every number is computed exactly as for the large checkers
(scripts/score_checkers.py), on the same 702 test queries, so the rows
of the final table can be compared directly. For a trained model:
  p (probability correct) = 1 - p_wrong;   its verdict is WRONG when p_wrong > 0.5.

Then paired comparisons, each a difference with a 95% bootstrap interval
over questions (an interval that excludes 0 is a difference the test set
can actually detect):
  - does showing the output help the trained model?
  - does adding deliberately broken queries to training help?
  - the best trained model against each large checker.

Also reported: how the "90% of correct queries pass" cut-off chosen on the
validation databases fares on the test databases (from each run's summary).

Usage (from the project folder):
  uv run python scripts/score_trained.py
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from score_checkers import METRICS, fmt, kind, load_checker_table, load_truth_and_items, read_jsonl  # noqa: E402

from sqlcheck.scoring import bootstrap  # noqa: E402

TRAINED = ROOT / "outputs/bird_dev/trained"
COMPARE = ("auroc", "hard: auroc", "catch at 90% pass", "hard: catch at 90% pass")


def load_trained(directory: Path = TRAINED) -> dict:
    """run folder name -> rows (same fields and order as the large checkers' rows)."""
    truth, items = load_truth_and_items()
    runs = {}
    for path in sorted(directory.glob("*/predictions_test.jsonl")):
        rows = []
        for p in read_jsonl(path):
            item = items[p["example_id"]]
            is_wrong = truth[p["example_id"]] == "wrong"
            assert is_wrong == bool(p["label"]), f"{path}: label differs for {p['example_id']}"
            rows.append({
                "question_id": item["question_id"], "writer": item["writer"], "own": False,
                "kind": kind(item), "is_wrong": is_wrong,
                "called_wrong": p["p_wrong"] > 0.5, "p": 1 - p["p_wrong"],
            })
        assert len(rows) == len(items), f"{path}: {len(rows)} predictions for {len(items)} test queries"
        rows.sort(key=lambda r: (r["writer"], r["question_id"]))
        runs[path.parent.name] = rows
    return runs


def difference(a: list[dict], b: list[dict], resamples: int, seed: int) -> dict:
    """b minus a for each metric in COMPARE, with 95% intervals (same queries, paired)."""
    paired = [{**x, "other": y} for x, y in zip(a, b)]
    assert all((x["writer"], x["question_id"]) == (x["other"]["writer"], x["other"]["question_id"]) for x in paired)
    diffs = {m: (lambda rows, f=METRICS[m]: f([r["other"] for r in rows]) - f(rows)) for m in COMPARE}
    intervals = bootstrap(paired, diffs, resamples, seed)
    return {m: {"value": d(paired), "interval": intervals[m]} for m, d in diffs.items()}


def show_diff(name: str, d: dict) -> str:
    out = []
    for m, e in d.items():
        f = (lambda v: f"{v:+.3f}") if "auroc" in m else (lambda v: f"{v * 100:+.1f}")
        lo, hi = e["interval"]
        out.append(f"{m} {f(e['value'])} [{f(lo)}, {f(hi)}]")
    return f"  {name}\n    " + "\n    ".join(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=TRAINED / "scores.json")
    args = parser.parse_args()

    big = load_checker_table()
    trained = {run.removesuffix("-seed0"): rows for run, rows in load_trained().items()}
    everyone = {**{f"{c} / {cond}": rows for (c, cond), rows in big.items()},
                **{f"ModernBERT {run}": rows for run, rows in trained.items()}}
    results = {"checkers": {}, "comparisons": {}, "validation_cut_off_on_test": {}}

    print(f"== Every checker on the same 702 test queries (95% intervals, {args.resamples} redraws of questions)")
    print(f"  {'checker':40s} {'AUROC':>22s} {'hard AUROC':>22s} {'catch @90% pass':>22s} {'hard catch @90%':>22s} {'rule+checker catch / pass':>27s}")
    for name, rows in everyone.items():
        iv = bootstrap(rows, {m: METRICS[m] for m in COMPARE}, args.resamples, args.seed)
        s = {m: {"value": METRICS[m](rows), "interval": iv[m]} for m in COMPARE}
        s["rule + checker"] = {"catch": METRICS["rule + checker: catch"](rows), "pass": METRICS["rule + checker: pass"](rows)}
        s["verdict"] = {"catch": METRICS["catch"](rows), "pass": METRICS["pass"](rows)}
        results["checkers"][name] = s
        cells = [f"{fmt(m, s[m]['value'])} [{fmt(m, s[m]['interval'][0])}, {fmt(m, s[m]['interval'][1])}]" for m in COMPARE]
        rc = s["rule + checker"]
        print(f"  {name:40s} " + " ".join(f"{c:>22s}" for c in cells) + f" {rc['catch']:>13.1%} / {rc['pass']:.1%}")

    print("\n== Paired differences (second minus first; AUROC as a difference, catch in points)")
    pairs = {
        "trained, real: does showing the output help?": (trained["real-without_output"], trained["real-with_output"]),
        "trained, real+broken: does showing the output help?": (trained["real+broken-without_output"], trained["real+broken-with_output"]),
        "query only: does adding broken queries help?": (trained["real-without_output"], trained["real+broken-without_output"]),
        "with output: does adding broken queries help?": (trained["real-with_output"], trained["real+broken-with_output"]),
        "Qwen 14B (with output) -> ModernBERT real, with output": (big[("qwen_coder_14b", "with_output")], trained["real-with_output"]),
        "Gemma 12B (with output) -> ModernBERT real, with output": (big[("gemma3_12b", "with_output")], trained["real-with_output"]),
        "Gemma 12B (query only) -> ModernBERT real, with output": (big[("gemma3_12b", "without_output")], trained["real-with_output"]),
    }
    for name, (a, b) in pairs.items():
        d = difference(a, b, args.resamples, args.seed)
        results["comparisons"][name] = d
        print(show_diff(name, d))

    print("\n== The validation cut-off (set so 90% of correct validation queries pass), applied to test")
    for path in sorted(TRAINED.glob("*/summary.json")):
        s = json.loads(path.read_text())
        v, t = s["results"]["validation"], s["results"]["test"]
        results["validation_cut_off_on_test"][s["run"]] = {"validation_pass": v["cut_off_pass"], "test_pass": t["cut_off_pass"], "test_catch": t["cut_off_catch"]}
        print(f"  {s['run']:34s} pass on validation {v['cut_off_pass']:.1%}, on test {t['cut_off_pass']:.1%} (catch {t['cut_off_catch']:.1%}); best epoch {s['best_epoch']} of {s['args']['epochs']}")

    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nwrote {args.out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
