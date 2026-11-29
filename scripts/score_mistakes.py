"""Which kinds of mistake does each checker catch?

Uses the mistake tags in outputs/bird_dev/mistakes/tags.jsonl (one per
wrong test query; see the README there). For every checker, a query is
called WRONG when its probability of being correct is below the cut-off
that lets 90% of correct test queries pass (as in "catch at 90% pass"
elsewhere). Trained models are averaged over their three seeds (5 epochs).

Reported
  1. catch rate per kind of query and per mistake tag, with how many
     queries each holds (small groups move a lot: read them as a sketch);
  2. the hard cases again with the defensible queries removed (wrong
     queries that run, return rows, and that a careful reader would also
     call wrong), with 95% intervals, and how often each checker flags
     the defensible queries;
  3. paired differences on those cleaned hard cases.

Usage (from the project folder):
  uv run python scripts/score_mistakes.py
"""

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from score_checkers import HAS_ROWS, TARGET_PASS, correct_p, load_checker_table, read_jsonl  # noqa: E402
from score_seeds import SEEDS_DIR, SETTINGS, combine  # noqa: E402
from score_trained import load_trained, show_diff  # noqa: E402

from sqlcheck.scoring import auroc, bootstrap, catch_at_pass  # noqa: E402

MISTAKES = ROOT / "outputs/bird_dev/mistakes"
KINDS = ("fails to run", "no rows", "has rows")


def load_tags() -> dict:
    return {t["item_id"]: t for t in read_jsonl(MISTAKES / "tags.jsonl")}


def attach(rows: list[dict], tags: dict) -> list[dict]:
    """Add each wrong query's tag and defensible flag to its row."""
    out = []
    for r in rows:
        t = tags.get(f"{r['writer']}-{r['question_id']}")
        assert (t is not None) == r["is_wrong"], f"tag missing or extra for {r['writer']}-{r['question_id']}"
        out.append({**r, "tag": t["tag"] if t else None, "defensible": bool(t and t["defensible"])})
    return out


def catch_where(pred):
    """Catch at 90% pass among the wrong queries matching pred (cut-off from all correct ones)."""
    return lambda rows: catch_at_pass([r["p"] for r in rows if r["is_wrong"] and pred(r)], correct_p(rows), TARGET_PASS)


def clean_hard(rows):
    """Correct queries, plus wrong ones that return rows and are not defensible."""
    return [r for r in rows if not r["is_wrong"] or (r["kind"] == HAS_ROWS and not r["defensible"])]


CLEAN = {
    "clean hard: auroc": lambda rows: auroc([r["p"] for r in clean_hard(rows) if r["is_wrong"]], correct_p(rows)),
    "clean hard: catch at 90% pass": catch_where(lambda r: r["kind"] == HAS_ROWS and not r["defensible"]),
    "defensible: flagged at 90% pass": catch_where(lambda r: r["defensible"]),
}


def mean_over(f, name):
    return lambda rows: statistics.fmean(f([r[name][k] for r in rows]) for k in range(len(rows[0][name])))


def flagged_below_cut(rows: list[dict]) -> callable:
    """The 90%-pass cut-off from these rows' correct queries, as a test p < cut."""
    ranked = sorted(r["p"] for r in rows if not r["is_wrong"])
    cut = ranked[min(int(round((1 - TARGET_PASS) * len(ranked), 9)), len(ranked) - 1)]  # as in catch_at_pass
    return lambda r: r["p"] < cut


def second_opinion(passer: str, second: str, keep):
    """Share of the queries `passer` called CORRECT and `keep` selects that `second` flags.

    The second checker's cut-off is set on all correct queries in the
    (redrawn) rows; trained models are averaged over their runs.
    """
    def stat(rows):
        values = []
        for k in range(len(rows[0][second])):
            own = [r[second][k] for r in rows]
            flagged = flagged_below_cut(own)
            chosen = [r[second][k] for r in rows if not r[passer][0]["called_wrong"] and keep(r[second][k])]
            values.append(sum(map(flagged, chosen)) / len(chosen) if chosen else float("nan"))
        return statistics.fmean(values)
    return stat


def fmt(m: str, v: float) -> str:
    return f"{v:.3f}" if "auroc" in m else f"{v:.1%}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    tags = load_tags()
    big = load_checker_table()
    seeds = load_trained(SEEDS_DIR)
    models = {
        "Qwen 14B, query only": [big[("qwen_coder_14b", "without_output")]],
        "Qwen 14B, with output": [big[("qwen_coder_14b", "with_output")]],
        "Gemma 12B, query only": [big[("gemma3_12b", "without_output")]],
        "Gemma 12B, with output": [big[("gemma3_12b", "with_output")]],
        **{f"ModernBERT {s.removesuffix('-with_output')}": [seeds[f"{s}-seed{k}"] for k in range(3)] for s in SETTINGS},
    }
    models = {name: [attach(run, tags) for run in runs] for name, runs in models.items()}
    rows = combine(models)
    first = models["Qwen 14B, with output"][0]
    results = {"groups": {}, "clean_hard": {}, "comparisons": {}}

    groups = {"all wrong queries": lambda r: True}
    groups.update({f"kind: {k}": (lambda r, k=k: r["kind"] == k) for k in KINDS if k != HAS_ROWS})
    groups["kind: has rows, defensible"] = lambda r: r["kind"] == HAS_ROWS and r["defensible"]
    groups["kind: has rows, not defensible"] = lambda r: r["kind"] == HAS_ROWS and not r["defensible"]
    tag_counts = Counter(r["tag"] for r in first if r["is_wrong"])
    groups.update({f"tag: {t}": (lambda r, t=t: r["tag"] == t) for t, _ in tag_counts.most_common()})
    hard_tags = Counter(r["tag"] for r in first if r["is_wrong"] and r["kind"] == HAS_ROWS and not r["defensible"])
    groups.update({f"has rows, not defensible, tag: {t}": (lambda r, t=t: r["kind"] == HAS_ROWS and not r["defensible"] and r["tag"] == t)
                   for t, _ in hard_tags.most_common()})

    short = list(models)
    print(f"== Share of wrong queries caught at the 90%-pass cut-off (trained models: mean of 3 seeds)")
    print(f"  {'group':48s} {'n':>4s} " + " ".join(f"{s.replace(', ', ' ')[:15]:>15s}" for s in short))
    for g, pred in groups.items():
        n = sum(1 for r in first if r["is_wrong"] and pred(r))
        vals = {name: mean_over(catch_where(pred), name)(rows) for name in models}
        results["groups"][g] = {"n": n, **vals}
        print(f"  {g:48s} {n:4d} " + " ".join(f"{v:15.0%}" for v in vals.values()))

    stats = {(name, m): mean_over(f, name) for name in models for m, f in CLEAN.items()}
    pairs = {
        "Qwen 14B (with output) -> ModernBERT real": ("Qwen 14B, with output", "ModernBERT real"),
        "Gemma 12B (with output) -> ModernBERT real": ("Gemma 12B, with output", "ModernBERT real"),
        "ModernBERT real -> ModernBERT real+broken": ("ModernBERT real", "ModernBERT real+broken"),
        "Qwen 14B: query only -> with output": ("Qwen 14B, query only", "Qwen 14B, with output"),
        "Gemma 12B: query only -> with output": ("Gemma 12B, query only", "Gemma 12B, with output"),
    }
    diffs = {(p, m): (lambda r, a=mean_over(CLEAN[m], a), b=mean_over(CLEAN[m], b): b(r) - a(r))
             for p, (a, b) in pairs.items() for m in CLEAN}
    intervals = bootstrap(rows, {**stats, **diffs}, args.resamples, args.seed)

    n_clean = sum(1 for r in first if r["is_wrong"] and r["kind"] == HAS_ROWS and not r["defensible"])
    n_def = sum(1 for r in first if r["defensible"])
    print(f"\n== Hard cases without the defensible queries ({n_clean} wrong vs {sum(not r['is_wrong'] for r in first)} correct),"
          f" and how often the {n_def} defensible queries are flagged [95% intervals]")
    for name in models:
        out = {m: {"value": mean_over(f, name)(rows), "interval": intervals[(name, m)]} for m, f in CLEAN.items()}
        results["clean_hard"][name] = out
        print(f"  {name:26s} " + "   ".join(
            f"{m.split(': ')[1]} {fmt(m, e['value'])} [{fmt(m, e['interval'][0])}, {fmt(m, e['interval'][1])}]"
            for m, e in out.items()))

    print("\n== Paired differences on the cleaned hard cases (second minus first)")
    for p, (a, b) in pairs.items():
        d = {m: {"value": mean_over(CLEAN[m], b)(rows) - mean_over(CLEAN[m], a)(rows), "interval": intervals[(p, m)]}
             for m in CLEAN}
        results["comparisons"][p] = d
        print(show_diff(p, d))

    # The plan's headline: of the wrong queries a large checker passed
    # (its own verdict CORRECT), how many does a second checker catch, and
    # how many of the correct queries it passed does that second checker
    # wrongly flag? The second checker uses its 90%-pass cut-off.
    results["after_large_checker_passed"] = {}
    passers = ("Qwen 14B, with output", "Gemma 12B, with output")
    seconds = ("ModernBERT real", "ModernBERT real+broken", "Qwen 14B, with output", "Gemma 12B, with output")
    head_stats = {}
    for passer in passers:
        for second in seconds:
            if second == passer:
                continue
            for part, keep in (("wrong caught", lambda r: r["is_wrong"]),
                               ("wrong caught, not defensible", lambda r: r["is_wrong"] and not r["defensible"]),
                               ("correct flagged", lambda r: not r["is_wrong"])):
                head_stats[(passer, second, part)] = second_opinion(passer, second, keep)
    other = {"Qwen 14B, with output": "Gemma 12B, with output", "Gemma 12B, with output": "Qwen 14B, with output"}
    head_diffs = {(passer, "ModernBERT real minus " + other[passer], part):
                  (lambda r, a=head_stats[(passer, other[passer], part)], b=head_stats[(passer, "ModernBERT real", part)]: b(r) - a(r))
                  for passer in passers for part in ("wrong caught", "wrong caught, not defensible", "correct flagged")}
    head_iv = bootstrap(rows, {**head_stats, **head_diffs}, args.resamples, args.seed)
    print("\n== Queries the large checker passed: what a second checker adds (at its 90%-pass cut-off) [95% intervals]")
    for passer in passers:
        passed = [r for r in rows if not r[passer][0]["called_wrong"]]
        nw = sum(r[passer][0]["is_wrong"] for r in passed)
        nd = sum(r[passer][0]["is_wrong"] and not r[passer][0]["defensible"] for r in passed)
        print(f"  {passer} passed {len(passed)} queries: {nw} wrong ({nd} not defensible), {len(passed) - nw} correct")
        out = results["after_large_checker_passed"][passer] = {"passed": len(passed), "wrong": nw, "wrong_not_defensible": nd}
        for second in seconds:
            if second == passer:
                continue
            cells = {part: {"value": head_stats[(passer, second, part)](rows), "interval": head_iv[(passer, second, part)]}
                     for part in ("wrong caught", "wrong caught, not defensible", "correct flagged")}
            out[second] = cells
            print(f"    second opinion {second:24s} " + "   ".join(
                f"{p} {e['value']:.0%} [{e['interval'][0]:.0%}, {e['interval'][1]:.0%}]" for p, e in cells.items()))
        name = "ModernBERT real minus " + other[passer]
        d = {part: {"value": head_diffs[(passer, name, part)](rows), "interval": head_iv[(passer, name, part)]}
             for part in ("wrong caught", "wrong caught, not defensible", "correct flagged")}
        out[name] = d
        print(f"    {name:39s} " + "   ".join(
            f"{p} {e['value'] * 100:+.1f} [{e['interval'][0] * 100:+.1f}, {e['interval'][1] * 100:+.1f}] pts" for p, e in d.items()))

    out = MISTAKES / "scores.json"
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
