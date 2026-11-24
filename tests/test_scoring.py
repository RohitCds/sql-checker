import math

from sqlcheck.scoring import auroc, bootstrap, catch_at_pass


def test_auroc_perfect_reversed_and_tied():
    assert auroc([0.1, 0.2], [0.8, 0.9]) == 1.0  # every wrong query ranked below every correct one
    assert auroc([0.8, 0.9], [0.1, 0.2]) == 0.0
    assert auroc([0.5], [0.5]) == 0.5  # a tie counts half


def test_auroc_matches_counting_pairs():
    wrong, correct = [0.1, 0.5, 0.5, 1.0], [0.5, 0.9, 1.0]
    pairs = [(w, c) for w in wrong for c in correct]
    expected = sum(1.0 if w < c else 0.5 if w == c else 0.0 for w, c in pairs) / len(pairs)
    assert math.isclose(auroc(wrong, correct), expected)


def test_auroc_needs_both_classes():
    assert math.isnan(auroc([], [0.5]))
    assert math.isnan(auroc([0.5], []))


def test_catch_at_pass_cut_off():
    correct = [i / 10 for i in range(1, 11)]  # 0.1 .. 1.0
    # 90% pass: the cut-off is 0.2, so only the correct query at 0.1 fails
    assert catch_at_pass([0.05, 0.15, 0.5], correct, 0.9) == 2 / 3
    assert catch_at_pass([0.05, 0.15, 0.5], correct, 1.0) == 1 / 3  # cut-off 0.1


def test_catch_at_pass_never_fails_more_correct_than_allowed_with_ties():
    correct = [1.0] * 10
    assert catch_at_pass([0.5, 1.0], correct, 0.9) == 0.5  # ties at the cut-off all pass


def test_bootstrap_keeps_groups_together_and_is_repeatable():
    rows = [{"question_id": q, "x": q % 2} for q in range(50) for _ in range(2)]
    def mean(rs):
        return sum(r["x"] for r in rs) / len(rs)
    def even_group_sizes(rs):
        sizes = {}
        for r in rs:
            sizes[r["question_id"]] = sizes.get(r["question_id"], 0) + 1
        return float(all(n % 2 == 0 for n in sizes.values()))
    a = bootstrap(rows, {"mean": mean, "pairs": even_group_sizes}, n=200, seed=1)
    b = bootstrap(rows, {"mean": mean, "pairs": even_group_sizes}, n=200, seed=1)
    assert a == b
    assert a["pairs"] == (1.0, 1.0)  # a question's two rows are always drawn together
    lo, hi = a["mean"]
    assert lo < 0.5 < hi
