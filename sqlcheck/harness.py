"""The harness: run SQL queries against a SQLite database and decide
whether a generated query gives the same answer as the reference query.

Vocabulary used in this file
- "reference query": the human-written, known-good SQL that ships with
  the benchmark (BIRD calls it the gold query).
- "generated query": SQL written by a model, which may be wrong.
- "label": our verdict on a generated query: correct, wrong, or unusable.

Everything about "what counts as the same answer" lives in one place,
the EqualityRules class below, so the whole project uses one definition.
"""

from __future__ import annotations

import sqlite3
import time
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import quote

# ---------------------------------------------------------------------------
# The single definition of result equality
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EqualityRules:
    """How two query results are compared. Change defaults here only.

    ignore_row_order:  rows may come back in any order and still match.
    ignore_duplicates: [(1,), (1,)] matches [(1,)]. True copies the
                       official BIRD scoring, which compares sets of rows.
    float_decimals:    decimals are rounded to this many places first, so
                       0.1 + 0.2 matches 0.3.
    timeout_seconds:   a query running longer than this is stopped.
    max_rows:          a query returning more rows than this is stopped,
                       to protect the computer's memory.

    Column order always matters: (name, age) does not match (age, name).
    """

    ignore_row_order: bool = True
    ignore_duplicates: bool = True
    float_decimals: int = 6
    timeout_seconds: float = 30.0
    max_rows: int = 200_000


DEFAULT_RULES = EqualityRules()

# ---------------------------------------------------------------------------
# Running one query
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QueryResult:
    """What happened when a query was run.

    status is one of:
      "ok"        the query ran; rows holds its output
      "error"     SQLite rejected it (bad syntax, missing column, ...)
      "timeout"   it ran longer than the time limit
      "row_limit" it returned more rows than max_rows
    """

    status: str
    rows: tuple[tuple, ...] = ()
    columns: tuple[str, ...] = ()
    error: str | None = None
    seconds: float = 0.0


def _refuse_attach(action, *_):
    """Block ATTACH/DETACH, the one way a query could reach another file."""
    if action in (sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH):
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def run_query(
    db_path: str | Path, sql: str, rules: EqualityRules = DEFAULT_RULES
) -> QueryResult:
    """Run one SQL statement against a database file, safely.

    Safe means: the database is opened read-only (a generated query can
    never change the data), it cannot open other files, and it is stopped
    if it runs too long or returns too much.
    """
    db_path = Path(db_path)
    if not db_path.is_file():
        raise FileNotFoundError(f"No database file at {db_path}")

    # "mode=ro" = read-only. quote() makes paths with spaces work.
    uri = f"file:{quote(str(db_path.resolve()))}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    # Some benchmark databases contain text that is not valid UTF-8;
    # replace the broken characters instead of crashing.
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    conn.set_authorizer(_refuse_attach)

    start = time.monotonic()
    deadline = start + rules.timeout_seconds
    timed_out = False

    def check_clock() -> int:
        # SQLite calls this regularly while working. Returning 1 stops it.
        nonlocal timed_out
        if time.monotonic() > deadline:
            timed_out = True
            return 1
        return 0

    conn.set_progress_handler(check_clock, 10_000)

    try:
        cursor = conn.execute(sql)
        columns = tuple(d[0] for d in cursor.description or ())
        rows: list[tuple] = []
        while True:
            chunk = cursor.fetchmany(10_000)
            if not chunk:
                break
            rows.extend(chunk)
            if len(rows) > rules.max_rows:
                return QueryResult(
                    "row_limit",
                    error=f"more than {rules.max_rows} rows",
                    seconds=time.monotonic() - start,
                )
        return QueryResult(
            "ok", tuple(rows), columns, seconds=time.monotonic() - start
        )
    except (sqlite3.Error, sqlite3.Warning) as exc:
        elapsed = time.monotonic() - start
        if timed_out:
            return QueryResult(
                "timeout",
                error=f"stopped after {rules.timeout_seconds}s",
                seconds=elapsed,
            )
        return QueryResult("error", error=str(exc), seconds=elapsed)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Comparing two results
# ---------------------------------------------------------------------------


def _normalise_value(value, rules: EqualityRules):
    """Make values that mean the same thing compare as equal."""
    if isinstance(value, float):
        value = round(value, rules.float_decimals)
        if value.is_integer():
            return int(value)  # 2.0 and 2 are the same answer
    return value


def _normalise_rows(rows, rules: EqualityRules) -> list[tuple]:
    return [tuple(_normalise_value(v, rules) for v in row) for row in rows]


def results_equal(
    rows_a, rows_b, rules: EqualityRules = DEFAULT_RULES
) -> bool:
    """True if two lists of rows count as the same answer under the rules."""
    a = _normalise_rows(rows_a, rules)
    b = _normalise_rows(rows_b, rules)
    if rules.ignore_duplicates:
        if rules.ignore_row_order:
            return set(a) == set(b)
        # Order matters but repeats do not: drop repeats, keep first seen.
        return list(dict.fromkeys(a)) == list(dict.fromkeys(b))
    if rules.ignore_row_order:
        # Counter counts how many times each row appears.
        return Counter(a) == Counter(b)
    return a == b


# ---------------------------------------------------------------------------
# Labelling a generated query
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Label:
    """The verdict on one generated query.

    verdict is "correct", "wrong", or "unusable". Unusable means the
    reference query itself failed, so the question cannot be scored and
    should be left out of the data.
    reason says why, e.g. "match", "different_result", "error", "timeout".
    """

    verdict: str
    reason: str
    generated: QueryResult
    reference: QueryResult


def label_query(
    db_path: str | Path,
    generated_sql: str,
    reference_sql: str,
    rules: EqualityRules = DEFAULT_RULES,
    reference_result: QueryResult | None = None,
) -> Label:
    """Run both queries and label the generated one by its actual output.

    Pass reference_result to reuse a reference run instead of repeating it
    (useful when many generated queries answer the same question).
    """
    reference = reference_result or run_query(db_path, reference_sql, rules)
    generated = run_query(db_path, generated_sql, rules)

    if reference.status != "ok":
        return Label(
            "unusable", f"reference_{reference.status}", generated, reference
        )
    if generated.status != "ok":
        return Label("wrong", generated.status, generated, reference)
    if results_equal(generated.rows, reference.rows, rules):
        return Label("correct", "match", generated, reference)
    return Label("wrong", "different_result", generated, reference)


# ---------------------------------------------------------------------------
# Labelling against several accepted answers, with per-question limits
# ---------------------------------------------------------------------------

# Reference queries are known to be good, so they get generous limits: the
# limits exist to stop runaway model queries, not to throw away questions
# whose correct answer is simply large or slow.
REFERENCE_RULES = replace(DEFAULT_RULES, timeout_seconds=300.0, max_rows=2_000_000)


def limits_for(reference: QueryResult, rules: EqualityRules = DEFAULT_RULES) -> EqualityRules:
    """Limits for a generated query, scaled to its question's reference.

    Time: the usual 30 s, or 3x the reference's time if longer (max 300 s).
    Rows: the usual 200,000, or 2x the reference's row count if larger.
    So a correct query that is as slow or as big as the reference is not
    marked wrong for that alone.
    """
    return replace(
        rules,
        timeout_seconds=min(300.0, max(rules.timeout_seconds, 3 * reference.seconds)),
        max_rows=max(rules.max_rows, 2 * len(reference.rows)),
    )


def label_against(
    db_path: str | Path,
    generated_sql: str | None,
    references: list[tuple[str, QueryResult]],
    rules: EqualityRules = DEFAULT_RULES,
) -> tuple[Label | None, str, str, str | None]:
    """Label a generated query against one or more accepted answers.

    references is [(name, result), ...], the main reference first, e.g.
    [("main", ...), ("tied", ...)]. BIRD supplies a second accepted answer
    for some questions where rows tie. A query is correct if it matches any.

    Returns (label or None, verdict, reason, name of the matched reference).
    """
    main = references[0][1]
    if main.status != "ok":
        return None, "unusable", f"reference_{main.status}", None
    if generated_sql is None:
        return None, "wrong", "no_sql", None
    generated = run_query(db_path, generated_sql, limits_for(main, rules))
    if generated.status != "ok":
        return Label("wrong", generated.status, generated, main), "wrong", generated.status, None
    for name, reference in references:
        if reference.status == "ok" and results_equal(generated.rows, reference.rows, rules):
            return Label("correct", "match", generated, reference), "correct", "match", name
    return Label("wrong", "different_result", generated, main), "wrong", "different_result", None
