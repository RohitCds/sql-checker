import sqlite3

import pytest

from sqlcheck.breakers import all_variants, drop_filter, normalise, table_columns, wrong_aggregation, wrong_join
from sqlcheck.harness import run_query


@pytest.fixture()
def db(tmp_path):
    path = tmp_path / "town.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE city (id INTEGER, name TEXT);
        CREATE TABLE person (id INTEGER, name TEXT, city_id INTEGER, birth_city_id INTEGER, team TEXT);
        INSERT INTO city VALUES (1, 'Oslo'), (2, 'Lima'), (3, 'Pune');
        INSERT INTO person VALUES
          (1, 'Ann', 1, 2, 'red'), (2, 'Bo', 1, 1, 'blue'), (3, 'Cy', 2, 3, 'blue'),
          (4, 'Di', NULL, 1, 'blue'), (5, 'Ed', 3, 3, 'red'), (6, 'Fa', 3, 2, 'red');
        """
    )
    conn.close()
    return path


def rows(db, sql):
    result = run_query(db, sql)
    assert result.status == "ok", (sql, result.error)
    return set(result.rows)


def test_drop_filter_removes_each_condition_in_turn(db):
    sql = "SELECT name FROM person WHERE city_id = 1 AND team = 'red'"
    variants = drop_filter(sql)
    assert [v.detail for v in variants] == ["removed: city_id = 1", "removed: team = 'red'"]
    for v in variants:
        assert rows(db, v.sql) != rows(db, sql)


def test_drop_filter_removes_a_lone_where_entirely(db):
    (variant,) = drop_filter("SELECT name FROM person WHERE team = 'blue'")
    assert "WHERE" not in variant.sql
    assert len(rows(db, variant.sql)) == 6


def test_drop_filter_keeps_bracketed_or_together():
    (variant,) = drop_filter("SELECT 1 FROM person WHERE (team = 'red' OR team = 'blue')")
    assert variant.detail == "removed: (team = 'red' OR team = 'blue')"


def test_drop_filter_reaches_subqueries(db):
    sql = "SELECT name FROM person WHERE city_id IN (SELECT id FROM city WHERE name = 'Oslo')"
    details = [v.detail for v in drop_filter(sql)]
    assert "removed: name = 'Oslo'" in details


def test_inner_join_becomes_left_join(db):
    sql = "SELECT p.name, c.name FROM person AS p INNER JOIN city AS c ON p.city_id = c.id"
    (variant,) = [v for v in wrong_join(sql) if "left join" in v.detail]
    assert "LEFT JOIN" in variant.sql
    assert ("Di", None) in rows(db, variant.sql)  # Di has no city, so only the left join shows her


def test_join_on_another_key_column(db):
    sql = "SELECT p.name, c.name FROM person AS p JOIN city AS c ON p.city_id = c.id"
    variants = wrong_join(sql, table_columns(db))
    details = {v.detail for v in variants}
    assert "joined on p.birth_city_id instead of p.city_id" in details
    assert "joined on p.id instead of p.city_id" in details
    birth = next(v for v in variants if "birth_city_id" in v.detail)
    assert rows(db, birth.sql) != rows(db, sql)


def test_left_joins_are_not_made_left_again():
    sql = "SELECT 1 FROM person AS p LEFT JOIN city AS c ON p.city_id = c.id"
    assert not [v for v in wrong_join(sql) if "left join" in v.detail]


def test_group_by_level_changes(db):
    sql = "SELECT team, city_id, COUNT(*) FROM person GROUP BY team, city_id"
    variants = [v for v in wrong_aggregation(sql) if "GROUP BY" in v.detail]
    assert len(variants) == 2
    for v in variants:
        assert rows(db, v.sql) != rows(db, sql)


def test_count_distinct_swap(db):
    sql = "SELECT COUNT(DISTINCT team) FROM person"
    (variant,) = wrong_aggregation(sql)
    assert variant.detail == "COUNT(DISTINCT x) made COUNT(x)"
    assert rows(db, variant.sql) == {(6,)} and rows(db, sql) == {(2,)}
    (back,) = wrong_aggregation("SELECT COUNT(team) FROM person")
    assert rows(db, back.sql) == {(2,)}


def test_count_star_is_left_alone():
    assert wrong_aggregation("SELECT COUNT(*) FROM person") == []


def test_every_variant_is_valid_sql(db):
    sql = (
        "SELECT c.name, COUNT(DISTINCT p.team) FROM person AS p "
        "INNER JOIN city AS c ON p.city_id = c.id WHERE p.id > 1 AND c.id < 3 GROUP BY c.name"
    )
    variants = all_variants(sql, db)
    assert {v.kind for v in variants} == {"drop_filter", "wrong_join", "wrong_aggregation"}
    for v in variants:
        rows(db, v.sql)


def test_normalise_gives_correct_and_broken_queries_the_same_style():
    original = "SELECT `name`  FROM person WHERE team = 'red' AND city_id = 1"
    (broken, _) = drop_filter(original)
    assert normalise(original) == 'SELECT "name" FROM person WHERE team = \'red\' AND city_id = 1'
    assert broken.sql == 'SELECT "name" FROM person WHERE city_id = 1'
