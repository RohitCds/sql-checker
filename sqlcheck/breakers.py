"""Break correct SQL queries on purpose, in three realistic ways.

Why: the checker learns from examples of right and wrong queries. Real
mistakes from the writer models are the main source of wrong examples;
these deliberately broken queries add more, of known kinds, so we can
test whether they help (the "real only vs real plus broken" comparison).

The three kinds, matching common mistakes models make:
- drop_filter:        a condition is missing from a WHERE clause.
- wrong_join:         tables are joined on the wrong column, or an inner
                      join becomes a left join, so unmatched rows come back.
- wrong_aggregation:  results are grouped at the wrong level (a GROUP BY
                      column dropped), or COUNT(DISTINCT x) and COUNT(x)
                      are swapped.

Vocabulary used in this file
- "parse tree": the query turned into a tree of parts (SELECT, FROM,
  WHERE, ...) that code can edit. The sqlglot library builds it and turns
  the edited tree back into SQL text.
- "variant": one broken version of a query. One query can give several.

A variant only counts as a wrong query if running it gives a different
result from the original. That check is done by the caller with the
harness (see scripts/make_broken.py), not here.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

import sqlglot
from sqlglot import exp

DIALECT = "sqlite"
KINDS = ("drop_filter", "wrong_join", "wrong_aggregation")


@dataclass(frozen=True)
class Variant:
    """One deliberately broken version of a query."""

    kind: str  # one of KINDS
    detail: str  # what was changed, in words
    sql: str


def parse(sql: str) -> exp.Expression:
    return sqlglot.parse_one(sql, read=DIALECT)


def to_sql(tree: exp.Expression) -> str:
    return tree.sql(dialect=DIALECT)


def normalise(sql: str) -> str:
    """Rewrite any query in the parser's house style.

    Broken queries come out of the parser, so they are always in its style
    (double quotes, tidy spacing, upper-case function names). If correct
    queries kept their original style, a checker could learn "tidy style
    means broken" instead of judging the SQL. So every query shown to a
    checker, correct or wrong, real or broken, goes through this first.
    """
    return to_sql(parse(sql))


def all_variants(sql: str, db_path: str | Path | None = None) -> list[Variant]:
    """Every variant the three breakers can make from one query.

    db_path is needed only for wrong-column joins (to know which other
    columns a table has). Without it, only join-type changes are made.
    """
    columns = table_columns(db_path) if db_path else {}
    return drop_filter(sql) + wrong_join(sql, columns) + wrong_aggregation(sql)


# ---------------------------------------------------------------------------
# 1. Missing filter
# ---------------------------------------------------------------------------


def _conjuncts(condition: exp.Expression) -> list[exp.Expression]:
    """Split 'a AND b AND c' into [a, b, c]. Brackets keep their contents whole."""
    if isinstance(condition, exp.And):
        return _conjuncts(condition.left) + _conjuncts(condition.right)
    return [condition]


def drop_filter(sql: str) -> list[Variant]:
    """Remove one condition from one WHERE clause (anywhere in the query)."""
    tree = parse(sql)
    variants = []
    for w, where in enumerate(tree.find_all(exp.Where)):
        for c, condition in enumerate(_conjuncts(where.this)):
            copy = tree.copy()
            target = list(copy.find_all(exp.Where))[w]
            parts = _conjuncts(target.this)
            keep = [p for i, p in enumerate(parts) if i != c]
            if keep:
                target.set("this", exp.and_(*keep, copy=False))
            else:
                target.pop()  # it was the only condition: no WHERE at all
            variants.append(Variant("drop_filter", f"removed: {condition.sql(dialect=DIALECT)}", to_sql(copy)))
    return variants


# ---------------------------------------------------------------------------
# 2. Wrong join
# ---------------------------------------------------------------------------


@lru_cache(maxsize=32)
def _table_columns_cached(db_path: str) -> dict[str, tuple[str, ...]]:
    uri = f"file:{quote(str(Path(db_path).resolve()))}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        return {
            t.lower(): tuple(r[1] for r in conn.execute(f'PRAGMA table_info("{t}")'))
            for t in tables
        }
    finally:
        conn.close()


def table_columns(db_path: str | Path) -> dict[str, tuple[str, ...]]:
    """Map each table name (lower case) to its column names."""
    return _table_columns_cached(str(Path(db_path).resolve()))


def _alias_to_table(tree: exp.Expression) -> dict[str, str]:
    """Map each alias used in the query (e.g. T1) to its real table name."""
    return {t.alias_or_name.lower(): t.name.lower() for t in tree.find_all(exp.Table)}


def _looks_like_key(column: str) -> bool:
    name = column.lower()
    return name == "id" or name.endswith("id") or name.endswith("_id") or name.endswith("code")


def wrong_join(sql: str, columns: dict[str, tuple[str, ...]] | None = None) -> list[Variant]:
    """Make each join an outer join, or join it on a different key column."""
    tree = parse(sql)
    columns = columns or {}
    variants = []
    for j, join in enumerate(tree.find_all(exp.Join)):
        # (a) INNER (or plain) JOIN -> LEFT JOIN: unmatched rows now come back.
        if not join.args.get("side") and join.args.get("on") is not None:
            copy = tree.copy()
            target = list(copy.find_all(exp.Join))[j]
            target.set("kind", None)
            target.set("side", "LEFT")
            variants.append(Variant("wrong_join", "inner join made a left join", to_sql(copy)))

        # (b) ON a.x = b.y  ->  ON a.x = b.z, where z is another key-like column of b.
        on = join.args.get("on")
        if not isinstance(on, exp.EQ) or not columns:
            continue
        aliases = _alias_to_table(tree)
        for side in ("this", "expression"):
            column = on.args.get(side)
            if not isinstance(column, exp.Column) or not column.table:
                continue
            table = aliases.get(column.table.lower())
            for other in columns.get(table, ()):
                if other.lower() == column.name.lower() or not _looks_like_key(other):
                    continue
                copy = tree.copy()
                target_on = list(copy.find_all(exp.Join))[j].args["on"]
                target_on.set(side, exp.column(other, table=column.table, quoted=_needs_quotes(other)))
                variants.append(
                    Variant("wrong_join", f"joined on {column.table}.{other} instead of {column.table}.{column.name}", to_sql(copy))
                )
    return variants


def _needs_quotes(name: str) -> bool:
    return not name.replace("_", "").isalnum() or name[0].isdigit()


# ---------------------------------------------------------------------------
# 3. Wrong aggregation level
# ---------------------------------------------------------------------------


def wrong_aggregation(sql: str) -> list[Variant]:
    """Drop a GROUP BY column, or swap COUNT(DISTINCT x) and COUNT(x)."""
    tree = parse(sql)
    variants = []
    for g, group in enumerate(tree.find_all(exp.Group)):
        items = group.expressions
        for i, item in enumerate(items):
            copy = tree.copy()
            target = list(copy.find_all(exp.Group))[g]
            if len(items) > 1:
                target.set("expressions", [e for k, e in enumerate(target.expressions) if k != i])
                detail = f"GROUP BY without {item.sql(dialect=DIALECT)}"
            else:
                target.pop()
                detail = f"GROUP BY {item.sql(dialect=DIALECT)} removed"
            variants.append(Variant("wrong_aggregation", detail, to_sql(copy)))

    for c, count in enumerate(tree.find_all(exp.Count)):
        inner = count.this
        copy = tree.copy()
        target = list(copy.find_all(exp.Count))[c]
        if isinstance(inner, exp.Distinct) and len(inner.expressions) == 1:
            target.set("this", target.this.expressions[0])
            detail = "COUNT(DISTINCT x) made COUNT(x)"
        elif inner is not None and not isinstance(inner, (exp.Star, exp.Distinct)):
            target.set("this", exp.Distinct(expressions=[target.this]))
            detail = "COUNT(x) made COUNT(DISTINCT x)"
        else:
            continue
        variants.append(Variant("wrong_aggregation", detail, to_sql(copy)))
    return variants
