"""Pieces of the training loop that do not need PyTorch, so they are easy to test.

Vocabulary used in this file
- "batch": a few examples processed together in one step. Texts in a
  batch are padded to the length of the longest one, so mixing a short
  text with a long one wastes work on padding.
- "length-grouped batches": batches whose texts have similar lengths,
  which cuts the padding. The batches themselves are still shuffled,
  so the model does not see short texts first and long ones last.
- "class weights": the training set has more wrong examples than
  correct ones. Weighting each class by the inverse of its share makes
  both count equally in the loss, so the model is not pushed towards
  always answering "wrong".
- "p_wrong": the model's probability that a query is wrong.
"""

from __future__ import annotations

import random
from collections import Counter

from sqlcheck.scoring import auroc, catch_at_pass

NAN = float("nan")


def length_grouped_batches(
    lengths: list[int], batch_size: int, rng: random.Random, pool: int = 50
) -> list[list[int]]:
    """Split example indices into batches of similar length, in random order.

    Shuffle all indices, cut them into pools of pool * batch_size, sort
    each pool by length, cut it into batches, then shuffle the batches.
    Every index appears exactly once.
    """
    order = list(range(len(lengths)))
    rng.shuffle(order)
    batches = []
    chunk = pool * batch_size
    for start in range(0, len(order), chunk):
        group = sorted(order[start : start + chunk], key=lambda i: lengths[i])
        batches += [group[i : i + batch_size] for i in range(0, len(group), batch_size)]
    rng.shuffle(batches)
    return batches


def class_weights(labels: list[int]) -> list[float]:
    """Weight per class (0 = correct, 1 = wrong) so both count equally.

    weight = total / (2 * count), so a balanced set gets weights of 1.0.
    """
    counts = Counter(labels)
    if counts[0] == 0 or counts[1] == 0:
        raise ValueError("training data needs both correct and wrong examples")
    return [len(labels) / (2 * counts[c]) for c in (0, 1)]


def output_kind(example: dict) -> str:
    """What a query's output looks like: "fails to run", "no rows" or "has rows"."""
    if example["output_status"] != "ok":
        return "fails to run"
    if example["rows_returned"] == 0:
        return "no rows"
    return "has rows"


def pass_cut_off(p_wrong: list[float], labels: list[int], target_pass: float = 0.9) -> float:
    """The p_wrong above which a query is called WRONG, so that target_pass
    of the correct queries here pass.

    Chosen on validation data and then used unchanged on test data, so
    the test set plays no part in setting it.
    """
    correct = sorted((p for p, y in zip(p_wrong, labels) if y == 0), reverse=True)
    if not correct:
        return NAN
    may_fail = int(round((1 - target_pass) * len(correct), 9))
    return correct[min(may_fail, len(correct) - 1)]


def evaluate(p_wrong: list[float], examples: list[dict], cut_off: float | None = None) -> dict:
    """Scores for one set of predictions, matching the large checkers' report.

    - auroc, catch at 90% pass (the cut-off set on these same examples,
      as was done for the large checkers), each also on the hard cases
      (wrong queries that run and return rows, against all correct ones);
    - with cut_off (chosen on validation data): the catch and pass rate
      that cut-off gives here;
    - "verdict" catch and pass: calling WRONG when p_wrong > 0.5.
    """
    labels = [e["label"] for e in examples]
    hard = [i for i, e in enumerate(examples) if e["label"] == 0 or output_kind(e) == "has rows"]

    def scores_of(idx):
        p_correct_wrong = [1 - p_wrong[i] for i in idx if labels[i] == 1]
        p_correct_right = [1 - p_wrong[i] for i in idx if labels[i] == 0]
        return auroc(p_correct_wrong, p_correct_right), catch_at_pass(p_correct_wrong, p_correct_right, 0.9)

    everything = list(range(len(examples)))
    out = {}
    out["auroc"], out["catch_at_90_pass"] = scores_of(everything)
    out["hard_auroc"], out["hard_catch_at_90_pass"] = scores_of(hard)
    n_wrong, n_right = sum(labels), len(labels) - sum(labels)
    out["verdict_catch"] = sum(p > 0.5 for p, y in zip(p_wrong, labels) if y == 1) / n_wrong if n_wrong else NAN
    out["verdict_pass"] = sum(p <= 0.5 for p, y in zip(p_wrong, labels) if y == 0) / n_right if n_right else NAN
    if cut_off is not None:
        out["cut_off"] = cut_off
        out["cut_off_catch"] = sum(p > cut_off for p, y in zip(p_wrong, labels) if y == 1) / n_wrong if n_wrong else NAN
        out["cut_off_pass"] = sum(p <= cut_off for p, y in zip(p_wrong, labels) if y == 0) / n_right if n_right else NAN
        hard_wrong = [p_wrong[i] for i in hard if labels[i] == 1]
        out["hard_cut_off_catch"] = sum(p > cut_off for p in hard_wrong) / len(hard_wrong) if hard_wrong else NAN
    return out
