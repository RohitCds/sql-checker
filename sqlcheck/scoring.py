"""The arithmetic behind scoring a checker.

Vocabulary used in this file
- "catch rate": of the truly wrong queries, the share called WRONG.
- "pass rate": of the truly correct queries, the share called CORRECT.
- "AUROC": pick one wrong and one correct query at random; the chance
  the wrong one got the lower probability of being correct (ties count
  half). 0.5 is guessing, 1.0 is perfect ranking.
- "cut-off": instead of the checker's own verdict, call a query WRONG
  when its probability of being correct is below a chosen number. Picking
  the number so a set share of correct queries passes lets checkers that
  lean towards "correct" be compared fairly with ones that do not.
- "bootstrap": redraw the questions with replacement many times,
  recompute, and keep the middle 95% of the results as the interval.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Callable

NAN = float("nan")


def auroc(wrong_scores: list[float], correct_scores: list[float]) -> float:
    """Chance a wrong query gets a lower P(correct) than a correct one.

    Computed from ranks (the Mann-Whitney U statistic), with tied scores
    sharing their average rank, so it is exact and fast.
    """
    if not wrong_scores or not correct_scores:
        return NAN
    pooled = sorted([(s, 1) for s in wrong_scores] + [(s, 0) for s in correct_scores])
    rank_sum_correct, i = 0.0, 0
    while i < len(pooled):
        j = i
        while j < len(pooled) and pooled[j][0] == pooled[i][0]:
            j += 1
        average_rank = (i + 1 + j) / 2  # the tied block holds ranks i+1 .. j
        rank_sum_correct += average_rank * sum(1 - is_wrong for _, is_wrong in pooled[i:j])
        i = j
    n_correct, n_wrong = len(correct_scores), len(wrong_scores)
    u = rank_sum_correct - n_correct * (n_correct + 1) / 2
    return u / (n_correct * n_wrong)


def catch_at_pass(
    wrong_scores: list[float], correct_scores: list[float], target_pass: float = 0.9
) -> float:
    """Catch rate when a cut-off lets target_pass of correct queries through.

    Queries scoring below the cut-off are called WRONG. The cut-off is the
    correct-query score at the (1 - target_pass) point, so at most
    1 - target_pass of correct queries fall below it; ties can make the
    real pass rate a little higher, never lower.
    """
    if not wrong_scores or not correct_scores:
        return NAN
    ranked = sorted(correct_scores)
    # How many correct queries may fail. round() first, because 1 - 0.9 is
    # 0.0999...98 in floating point and would otherwise round 1 down to 0.
    may_fail = int(round((1 - target_pass) * len(ranked), 9))
    cut = ranked[min(may_fail, len(ranked) - 1)]
    return sum(s < cut for s in wrong_scores) / len(wrong_scores)


def bootstrap(
    rows: list[dict],
    stats: dict[str, Callable[[list[dict]], float]],
    n: int = 2000,
    seed: int = 0,
    group: str = "question_id",
) -> dict[str, tuple[float, float]]:
    """95% interval of each stat, redrawing whole groups of rows.

    Rows sharing a group (by default the question) are drawn together,
    because two queries for the same question are not independent.
    Every stat sees the same redraws. Redraws where a stat is undefined
    (nan, e.g. no wrong queries drawn) are skipped for that stat.
    """
    groups = defaultdict(list)
    for r in rows:
        groups[r[group]].append(r)
    keys = sorted(groups)
    rng = random.Random(seed)
    values = {name: [] for name in stats}
    for _ in range(n):
        sample = [r for k in rng.choices(keys, k=len(keys)) for r in groups[k]]
        for name, stat in stats.items():
            v = stat(sample)
            if v == v:  # nan is the only value not equal to itself
                values[name].append(v)
    intervals = {}
    for name, vs in values.items():
        vs.sort()
        intervals[name] = (vs[int(0.025 * len(vs))], vs[int(0.975 * len(vs)) - 1]) if vs else (NAN, NAN)
    return intervals
