import math
import random

import pytest

from sqlcheck.training import class_weights, evaluate, length_grouped_batches, output_kind, pass_cut_off


def test_length_grouped_batches_use_every_index_once_and_group_lengths():
    lengths = [random.Random(0).randint(1, 3000) for _ in range(1003)]
    batches = length_grouped_batches(lengths, 4, random.Random(1), pool=10)
    flat = [i for b in batches for i in b]
    assert sorted(flat) == list(range(1003))
    assert all(1 <= len(b) <= 4 for b in batches)
    # within a batch, lengths are close compared with the whole range
    spread = sum(max(lengths[i] for i in b) - min(lengths[i] for i in b) for b in batches) / len(batches)
    assert spread < 300


def test_length_grouped_batches_repeatable_with_the_same_seed():
    lengths = list(range(100))
    assert length_grouped_batches(lengths, 8, random.Random(5)) == length_grouped_batches(lengths, 8, random.Random(5))


def test_class_weights_balance_the_classes():
    assert class_weights([0, 1]) == [1.0, 1.0]
    w = class_weights([0, 1, 1, 1])
    assert w == [2.0, 2 / 3]
    assert math.isclose(1 * w[0], 3 * w[1])  # both classes add up to the same total weight
    with pytest.raises(ValueError):
        class_weights([1, 1])


def ex(label, status="ok", rows=3):
    return {"label": label, "output_status": status, "rows_returned": rows}


def test_output_kind():
    assert output_kind(ex(1, "error", 0)) == "fails to run"
    assert output_kind(ex(1, "ok", 0)) == "no rows"
    assert output_kind(ex(0)) == "has rows"


def test_pass_cut_off_lets_the_target_share_of_correct_queries_pass():
    p = [i / 10 for i in range(10)] + [0.95]  # ten correct (0.0 .. 0.9), one wrong
    labels = [0] * 10 + [1]
    cut = pass_cut_off(p, labels, 0.9)
    assert cut == 0.8
    assert sum(x > cut for x, y in zip(p, labels) if y == 0) == 1  # one of ten correct fails


def test_evaluate_perfect_model():
    examples = [ex(0), ex(0), ex(1), ex(1, "error", 0)]
    p_wrong = [0.1, 0.2, 0.9, 0.8]
    r = evaluate(p_wrong, examples, cut_off=0.5)
    assert r["auroc"] == 1.0 and r["hard_auroc"] == 1.0
    assert r["verdict_catch"] == 1.0 and r["verdict_pass"] == 1.0
    assert r["cut_off_catch"] == 1.0 and r["cut_off_pass"] == 1.0 and r["hard_cut_off_catch"] == 1.0


def test_evaluate_hard_cases_exclude_easy_wrong_queries():
    # the model only spots the query that failed to run, not the one with rows
    examples = [ex(0), ex(0), ex(1), ex(1, "error", 0)]
    p_wrong = [0.1, 0.2, 0.05, 0.99]
    r = evaluate(p_wrong, examples)
    assert r["auroc"] == 0.5
    assert r["hard_auroc"] == 0.0
