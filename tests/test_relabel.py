import sqlite3

import pytest

from sqlcheck.harness import DEFAULT_RULES, QueryResult, label_against, limits_for, run_query


@pytest.fixture()
def db(tmp_path):
    path = tmp_path / "t.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("CREATE TABLE s (name TEXT, score INTEGER); INSERT INTO s VALUES ('a', 3), ('b', 3), ('c', 1);")
    conn.close()
    return path


def refs(db, *named_sql):
    return [(name, run_query(db, sql)) for name, sql in named_sql]


def test_matches_the_main_answer(db):
    r = refs(db, ("main", "SELECT name FROM s WHERE score = 3"))
    _, verdict, reason, matched = label_against(db, "SELECT name FROM s WHERE score > 2", r)
    assert (verdict, reason, matched) == ("correct", "match", "main")


def test_a_tied_answer_also_counts(db):
    # Main answer keeps one of the tied top scorers; the tied answer keeps both.
    r = refs(db, ("main", "SELECT name FROM s ORDER BY score DESC, name LIMIT 1"),
                 ("tied", "SELECT name FROM s WHERE score = (SELECT MAX(score) FROM s)"))
    _, verdict, _, matched = label_against(db, "SELECT name FROM s WHERE score = 3", r)
    assert (verdict, matched) == ("correct", "tied")


def test_wrong_and_no_sql(db):
    r = refs(db, ("main", "SELECT name FROM s WHERE score = 3"))
    assert label_against(db, "SELECT name FROM s", r)[1:3] == ("wrong", "different_result")
    assert label_against(db, "SELECT nope FROM s", r)[1:3] == ("wrong", "error")
    assert label_against(db, None, r)[1:3] == ("wrong", "no_sql")


def test_failed_reference_makes_question_unusable(db):
    r = refs(db, ("main", "SELECT nope FROM s"))
    assert label_against(db, "SELECT 1", r)[1:3] == ("unusable", "reference_error")


def test_limits_scale_with_a_slow_or_large_reference():
    fast_small = QueryResult("ok", ((1,),), seconds=0.5)
    assert limits_for(fast_small) == DEFAULT_RULES
    slow_big = QueryResult("ok", tuple((i,) for i in range(300_000)), seconds=150.0)
    rules = limits_for(slow_big)
    assert rules.timeout_seconds == 300.0 and rules.max_rows == 600_000
    assert limits_for(QueryResult("ok", (), seconds=20.0)).timeout_seconds == 60.0
