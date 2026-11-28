"""Score the seed runs: how much do results move between trainings, and do they hold up?

outputs/bird_dev/trained_seeds holds two settings, both seeing the query's
output and trained for 5 epochs:
  real          trained on the writers' real queries (plus reference queries)
  real+broken   the same plus deliberately broken queries
Each was trained three times with different seeds. The seed fixes the
random parts of training (the new classifier layer's starting weights,
the order of the examples), so the spread between seeds shows how much a
result depends on luck rather than on the setting.

Reported, on the same 702 test queries and with the same metrics as
scripts/score_checkers.py:
  - every run, and per setting the mean over its seeds and the spread
    (standard deviation) between them;
  - a 95% interval for each mean: test questions are redrawn 2,000 times
    and every redraw rescores all three seeds and averages them, so the
    interval is about the test set, the sd about training luck;
  - paired differences (second minus first, means over seeds where there
    are seeds): broken queries or not; each setting against the large
    checkers; 3 against 5 epochs (seed 0 only, as the first run had one
    seed);
  - how the validation cut-off fares on test, run by run.

Usage (from the project folder):
  uv run python scripts/score_seeds.py
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from score_checkers import METRICS, fmt, load_checker_table  # noqa: E402
from score_trained import COMPARE, load_trained, show_diff  # noqa: E402

from sqlcheck.scoring import bootstrap  # noqa: E402

SEEDS_DIR = ROOT / "outputs/bird_dev/trained_seeds"
SETTINGS = ("real-with_output", "real+broken-with_output")


def combine(models: dict[str, list[list[dict]]]) -> list[dict]:
    """One row per test query holding, for every model, its rows from each run."""
    first = next(iter(models.values()))[0]
    combined = []
    for i, base in enumerate(first):
        row = {"question_id": base["question_id"], "writer": base["writer"]}
        for name, runs in models.items():
            row[name] = [run[i] for run in runs]
            assert all((r["writer"], r["question_id"]) == (row["writer"], row["question_id"]) for r in row[name])
        combined.append(row)
    return combined


def mean_over_runs(metric: str, name: str):
    """The metric for model `name`, computed for each of its runs and averaged."""
    f = METRICS[metric]
    return lambda rows: statistics.fmean(f([r[name][k] for r in rows]) for k in range(len(rows[0][name])))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=SEEDS_DIR / "scores.json")
    args = parser.parse_args()

    big = load_checker_table()
    first_run = load_trained()  # 3 epochs, seed 0
    seed_runs = load_trained(SEEDS_DIR)
    runs_of = {s: sorted(r for r in seed_runs if r.rsplit("-seed", 1)[0] == s) for s in SETTINGS}
    assert all(len(r) == 3 for r in runs_of.values()), runs_of

    models = {
        **{f"{s}, 5 epochs": [seed_runs[r] for r in runs_of[s]] for s in SETTINGS},
        "Qwen 14B, with output": [big[("qwen_coder_14b", "with_output")]],
        "Gemma 12B, with output": [big[("gemma3_12b", "with_output")]],
        **{f"{s}, 3 epochs, seed 0": [first_run[f"{s}-seed0"]] for s in SETTINGS},
        **{f"{s}, 5 epochs, seed 0": [seed_runs[f"{s}-seed0"]] for s in SETTINGS},
    }
    rows = combine(models)
    real, broken = (f"{s}, 5 epochs" for s in SETTINGS)
    pairs = {
        "5 epochs: does adding broken queries help?": (real, broken),
        "Qwen 14B (with output) -> ModernBERT real, 5 epochs": ("Qwen 14B, with output", real),
        "Gemma 12B (with output) -> ModernBERT real, 5 epochs": ("Gemma 12B, with output", real),
        "Qwen 14B (with output) -> ModernBERT real+broken, 5 epochs": ("Qwen 14B, with output", broken),
        "Gemma 12B (with output) -> ModernBERT real+broken, 5 epochs": ("Gemma 12B, with output", broken),
        **{f"{s}, seed 0: 3 -> 5 epochs": (f"{s}, 3 epochs, seed 0", f"{s}, 5 epochs, seed 0") for s in SETTINGS},
    }

    # Every interval comes from the same redraws of questions.
    stats = {(name, m): mean_over_runs(m, name) for name in models for m in COMPARE}
    diffs = {(pair, m): (lambda r, a=mean_over_runs(m, a), b=mean_over_runs(m, b): b(r) - a(r))
             for pair, (a, b) in pairs.items() for m in COMPARE}
    intervals = bootstrap(rows, {**stats, **diffs}, args.resamples, args.seed)
    results = {"runs": {}, "settings": {}, "comparisons": {}, "validation_cut_off_on_test": {}}

    print("== Each run on the 702 test queries")
    print(f"  {'run':34s} " + " ".join(f"{m:>24s}" for m in COMPARE) + "   verdict catch / pass")
    for s in SETTINGS:
        for run in runs_of[s]:
            r = seed_runs[run]
            results["runs"][run] = {m: METRICS[m](r) for m in (*COMPARE, "catch", "pass")}
            print(f"  {run:34s} " + " ".join(f"{fmt(m, METRICS[m](r)):>24s}" for m in COMPARE)
                  + f"   {METRICS['catch'](r):6.1%} / {METRICS['pass'](r):.1%}")

    print(f"\n== Mean over runs [95% interval, {args.resamples} redraws of questions]  (sd between seeds)")
    for name, runs in models.items():
        out = {}
        for m in COMPARE:
            per_run = [METRICS[m](r) for r in runs]
            out[m] = {"mean": statistics.fmean(per_run), "interval": intervals[(name, m)],
                      "sd": statistics.stdev(per_run) if len(per_run) > 1 else None, "runs": len(per_run)}
        results["settings"][name] = out
        cells = []
        for m in COMPARE:
            e = out[m]
            sd = f" ({fmt(m, e['sd'])})" if e["sd"] is not None else ""
            cells.append(f"{fmt(m, e['mean'])} [{fmt(m, e['interval'][0])}, {fmt(m, e['interval'][1])}]{sd}")
        print(f"  {name}\n    " + "\n    ".join(f"{m:24s} {c}" for m, c in zip(COMPARE, cells)))

    print("\n== Paired differences (second minus first; AUROC as a difference, catch in points)")
    for pair, (a, b) in pairs.items():
        d = {m: {"value": mean_over_runs(m, b)(rows) - mean_over_runs(m, a)(rows), "interval": intervals[(pair, m)]}
             for m in COMPARE}
        results["comparisons"][pair] = d
        print(show_diff(pair, d))

    print("\n== The validation cut-off (set so 90% of correct validation queries pass), applied to test")
    for path in sorted(SEEDS_DIR.glob("*/summary.json")):
        s = json.loads(path.read_text())
        v, t = s["results"]["validation"], s["results"]["test"]
        results["validation_cut_off_on_test"][s["run"]] = {
            "validation_pass": v["cut_off_pass"], "test_pass": t["cut_off_pass"], "test_catch": t["cut_off_catch"],
            "test_hard_catch": t["hard_cut_off_catch"], "best_epoch": s["best_epoch"]}
        print(f"  {s['run']:34s} pass on validation {v['cut_off_pass']:.1%}, on test {t['cut_off_pass']:.1%} "
              f"(catch {t['cut_off_catch']:.1%}, hard catch {t['hard_cut_off_catch']:.1%}); "
              f"best epoch {s['best_epoch']} of {s['args']['epochs']}")

    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nwrote {args.out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
