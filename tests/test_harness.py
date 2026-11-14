"""Tests for the harness. Each test builds a tiny throwaway database,
so no benchmark download is needed. Run with:  uv run pytest
"""

import sqlite3
from dataclasses import replace

import pytest

from sqlcheck.harness import (
    DEFAULT_RULES,
    label_query,
    results_equal,
    run_query,
)


@pytest.fixture
def db(tmp_path):
    """A small shop database inside a folder whose name has a space,
    because the real project folder ("SQL Checker") has one too."""
    folder = tmp_path / "with space"
    folder.mkdir()
    path = folder / "shop.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, city TEXT);
        CREATE TABLE orders (
            id INTEGER PRIMARY KEY, customer_id INTEGER, amount REAL
        );
        INSERT INTO customers VALUES
            (1, 'Asha', 'Pune'), (2, 'Ben', 'Leeds'), (3, 'Chen', 'Pune');
        INSERT INTO orders VALUES
            (1, 1, 10.0), (2, 1, 20.5), (3, 2, 5.0), (4, 3, 0.1), (5, 3, 0.2);
        """
    )
    conn.commit()
    conn.close()
    return path


# --- run_query -------------------------------------------------------------


def test_runs_a_query_and_returns_rows_and_columns(db):
    result = run_query(db, "SELECT name FROM customers WHERE city = 'Leeds'")
    assert result.status == "ok"
    assert result.rows == (("Ben",),)
    assert result.columns == ("name",)


def test_bad_sql_is_an_error_not_a_crash(db):
    result = run_query(db, "SELECT nope FROM customers")
    assert result.status == "error"
    assert "nope" in result.error


def test_two_statements_in_one_string_is_an_error(db):
    result = run_query(db, "SELECT 1; SELECT 2")
    assert result.status == "error"


def test_database_cannot_be_changed(db):
    result = run_query(db, "DELETE FROM customers")
    assert result.status == "error"
    assert run_query(db, "SELECT COUNT(*) FROM customers").rows == ((3,),)


def test_cannot_open_another_file(db, tmp_path):
    other = tmp_path / "other.sqlite"
    result = run_query(db, f"ATTACH DATABASE '{other}' AS other")
    assert result.status == "error"
    assert not other.exists()


def test_endless_query_is_stopped(db):
    endless = (
        "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) "
        "SELECT COUNT(*) FROM n"
    )
    result = run_query(db, endless, replace(DEFAULT_RULES, timeout_seconds=0.2))
    assert result.status == "timeout"
    assert result.seconds < 5


def test_huge_output_is_stopped(db):
    many = (
        "WITH RECURSIVE n(x) AS "
        "(SELECT 1 UNION ALL SELECT x + 1 FROM n WHERE x < 1000) "
        "SELECT x FROM n"
    )
    result = run_query(db, many, replace(DEFAULT_RULES, max_rows=100))
    assert result.status == "row_limit"


def test_missing_database_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        run_query(tmp_path / "missing.sqlite", "SELECT 1")


# --- results_equal ---------------------------------------------------------


def test_row_order_is_ignored_by_default():
    assert results_equal([(1,), (2,)], [(2,), (1,)])


def test_row_order_can_be_made_to_matter():
    strict = replace(DEFAULT_RULES, ignore_row_order=False)
    assert not results_equal([(1,), (2,)], [(2,), (1,)], strict)


def test_duplicates_are_ignored_by_default_like_official_bird():
    assert results_equal([(1,), (1,)], [(1,)])


def test_duplicates_can_be_made_to_matter():
    strict = replace(DEFAULT_RULES, ignore_duplicates=False)
    assert not results_equal([(1,), (1,)], [(1,)], strict)
    assert results_equal([(1,), (2,), (1,)], [(1,), (1,), (2,)], strict)


def test_tiny_decimal_differences_are_ignored():
    assert results_equal([(0.1 + 0.2,)], [(0.3,)])


def test_real_decimal_differences_are_not_ignored():
    assert not results_equal([(0.31,)], [(0.3,)])


def test_whole_number_float_equals_integer():
    assert results_equal([(2.0,)], [(2,)])


def test_column_order_matters():
    assert not results_equal([("Asha", 1)], [(1, "Asha")])


def test_missing_values_match_each_other():
    assert results_equal([(None, 1)], [(None, 1)])
    assert not results_equal([(None,)], [(0,)])


def test_two_empty_results_are_equal():
    assert results_equal([], [])


# --- label_query -----------------------------------------------------------

REFERENCE = (
    "SELECT c.name, SUM(o.amount) FROM customers c "
    "JOIN orders o ON o.customer_id = c.id WHERE c.city = 'Pune' "
    "GROUP BY c.name"
)


def test_differently_written_but_equivalent_query_is_correct(db):
    generated = (
        "SELECT name, (SELECT SUM(amount) FROM orders WHERE customer_id = "
        "customers.id) FROM customers WHERE city = 'Pune' ORDER BY name DESC"
    )
    label = label_query(db, generated, REFERENCE)
    assert (label.verdict, label.reason) == ("correct", "match")


def test_missing_filter_is_wrong(db):
    generated = (
        "SELECT c.name, SUM(o.amount) FROM customers c "
        "JOIN orders o ON o.customer_id = c.id GROUP BY c.name"
    )
    label = label_query(db, generated, REFERENCE)
    assert (label.verdict, label.reason) == ("wrong", "different_result")


def test_query_that_errors_is_wrong(db):
    label = label_query(db, "SELECT oops", REFERENCE)
    assert (label.verdict, label.reason) == ("wrong", "error")


def test_broken_reference_makes_the_question_unusable(db):
    label = label_query(db, "SELECT 1", "SELECT oops")
    assert (label.verdict, label.reason) == ("unusable", "reference_error")


def test_reference_run_can_be_reused(db):
    reference_result = run_query(db, REFERENCE)
    label = label_query(
        db, REFERENCE, "ignored", reference_result=reference_result
    )
    assert label.verdict == "correct"
