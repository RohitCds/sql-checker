"""What we send to the query-writing models, and how we read their answers.

Vocabulary used in this file
- "schema": the description of a database's tables and columns. We use
  the CREATE TABLE statements stored inside each SQLite file.
- "evidence": BIRD's hint for each question, e.g. "ratio = count(A) /
  count(B)". BIRD's own scoring includes it, so we do too.
- "prompt": the full text sent to a model.
"""

from __future__ import annotations

import re
import sqlite3
from functools import lru_cache
from math import exp
from pathlib import Path
from urllib.parse import quote

WRITER_INSTRUCTIONS = (
    "You are an expert SQLite developer. Given a database schema, a question "
    "and a hint, write one SQLite query that answers the question. "
    "You may reason briefly first. End your answer with the final query in a "
    "single ```sql code block."
)


@lru_cache(maxsize=32)
def load_schema(db_path: str | Path) -> str:
    """Return the CREATE TABLE statements of a database as one text block."""
    uri = f"file:{quote(str(Path(db_path).resolve()))}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        rows = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' "
            "AND sql IS NOT NULL AND name NOT LIKE 'sqlite_%' ORDER BY rowid"
        ).fetchall()
    finally:
        conn.close()
    return "\n\n".join(row[0].strip() for row in rows)


def writer_messages(schema: str, question: str, evidence: str) -> list[dict]:
    """Build the conversation that asks a model to write a query."""
    hint = evidence.strip() or "(none)"
    user = (
        f"Database schema:\n{schema}\n\n"
        f"Question: {question.strip()}\n"
        f"Hint: {hint}"
    )
    return [
        {"role": "system", "content": WRITER_INSTRUCTIONS},
        {"role": "user", "content": user},
    ]


_FENCED = re.compile(r"```[ \t]*(\w*)[^\n]*\n(.*?)```", re.DOTALL)
_STARTS_LIKE_SQL = re.compile(r"^\s*(SELECT|WITH)\b", re.IGNORECASE)


def extract_sql(text: str) -> str | None:
    """Pull the final SQL query out of a model's answer.

    Prefers the last ```sql block, then the last code block of any kind,
    then the whole answer if it is bare SQL. Returns None if there is no SQL.
    """
    blocks = _FENCED.findall(text)
    sql_blocks = [body for lang, body in blocks if lang.lower() in ("sql", "sqlite")]
    for candidates in (sql_blocks, [body for _, body in blocks]):
        for body in reversed(candidates):
            if body.strip():
                return _clean(body)
    if _STARTS_LIKE_SQL.match(text):
        return _clean(text)
    return None


def _clean(sql: str) -> str:
    """Trim whitespace and a trailing semicolon."""
    return sql.strip().rstrip(";").strip()


# ---------------------------------------------------------------------------
# Checkers: a model judges whether someone else's query is right
# ---------------------------------------------------------------------------
#
# Two versions of the same prompt. "without output" shows only the query;
# "with output" also shows what the query returned when it was run. They
# differ in nothing else, so any change in the checker's accuracy comes
# from seeing the output.

CONDITIONS = ("without_output", "with_output")

_CHECKER_RULES = (
    "A query counts as correct only if its result is exactly the intended "
    "answer: the same rows and the same columns, in the same column order. "
    "Extra or missing columns, or extra or missing rows, make it wrong. The "
    "order of rows and repeated rows do not matter. The hint is reliable.\n\n"
    "Think it through briefly, in a few sentences. Then finish with exactly "
    "these two lines:\n"
    "Verdict: CORRECT or WRONG\n"
    "Probability correct: a whole number from 0 to 100"
)


def checker_instructions(with_output: bool) -> str:
    shown = (
        "a SQLite query that someone wrote to answer the question, and what "
        "the query returned when it was run"
        if with_output
        else "a SQLite query that someone wrote to answer the question"
    )
    return (
        "You are an expert SQLite reviewer. You will see a database schema, "
        f"a question, a hint, and {shown}. Decide whether the query answers "
        "the question correctly.\n\n" + _CHECKER_RULES
    )


def checker_messages(
    schema: str, question: str, evidence: str, sql: str, output: str | None = None
) -> list[dict]:
    """Build the conversation that asks a model to judge a query.

    output is the text from describe_output(), or None for the version
    that shows the query only.
    """
    hint = evidence.strip() or "(none)"
    user = (
        f"Database schema:\n{schema}\n\n"
        f"Question: {question.strip()}\n"
        f"Hint: {hint}\n\n"
        f"Query:\n```sql\n{sql.strip()}\n```"
    )
    if output is not None:
        user += f"\n\nWhat the query returned:\n{output}"
    return [
        {"role": "system", "content": checker_instructions(output is not None)},
        {"role": "user", "content": user},
    ]


def describe_output(result, max_rows: int = 20, max_chars: int = 80) -> str:
    """Turn a harness QueryResult into the text a checker sees.

    Shows the column names and the first max_rows rows; long values are
    cut to max_chars characters so one huge cell cannot fill the prompt.
    """
    if result.status == "error":
        return f"The query failed with this SQLite error: {result.error}"
    if result.status == "timeout":
        return f"The query did not finish in time ({result.error})."
    if result.status == "row_limit":
        return f"The query returned too many rows ({result.error})."
    columns = " | ".join(result.columns)
    if not result.rows:
        return f"Columns: {columns}\nThe query returned no rows."
    n = len(result.rows)
    lines = [f"Columns: {columns}", f"{n} row{'s' if n != 1 else ''}:"]
    lines += [" | ".join(_show(v, max_chars) for v in row) for row in result.rows[:max_rows]]
    if n > max_rows:
        lines.append(f"... and {n - max_rows} more rows")
    return "\n".join(lines)


def _show(value, max_chars: int) -> str:
    if value is None:
        return "NULL"
    text = str(value).replace("\n", " ")
    return text if len(text) <= max_chars else text[: max_chars - 3] + "..."


_VERDICT = re.compile(r"verdict\W{0,5}(correct|incorrect|wrong)\b", re.IGNORECASE)
_PROBABILITY = re.compile(r"probability\s+correct\W{0,5}(\d{1,3}(?:\.\d+)?)", re.IGNORECASE)


def parse_check(text: str) -> tuple[str | None, float | None]:
    """Read a checker's reply: ("correct" | "wrong" | None, probability 0-1 | None).

    Uses the last "Verdict:" and "Probability correct:" lines, so a model
    that changes its mind while reasoning is read at its final answer.
    """
    verdicts = _VERDICT.findall(text)
    verdict = None
    if verdicts:
        verdict = "correct" if verdicts[-1].lower() == "correct" else "wrong"
    numbers = _PROBABILITY.findall(text)
    probability = min(float(numbers[-1]), 100.0) / 100 if numbers else None
    return verdict, probability


def verdict_probability(token_logprobs: list | None) -> float | None:
    """The model's own probability that its final verdict is CORRECT.

    Finds the first word after the last "Verdict:" in the reply and, at
    that position, adds up the probability the model gave to tokens that
    start "CORRECT" against tokens that start "WRONG" or "INCORRECT".
    Returns P(correct) / (P(correct) + P(wrong)), or None if the reply has
    no verdict or no token probabilities.

    This is finer-grained than the number the model writes itself, which
    is nearly always 100 or 0 and so ranks queries poorly.
    """
    if not token_logprobs:
        return None
    text, position = "", None
    after_verdict = False
    for i, t in enumerate(token_logprobs):
        if after_verdict and t["token"].strip(" *:_`'\"\n\t"):
            position, after_verdict = i, False
        text += t["token"]
        if re.search(r"verdict\W{0,5}$", text, re.IGNORECASE):
            after_verdict = True
    if position is None:
        return None
    p_correct = p_wrong = 0.0
    for alt in token_logprobs[position]["top_logprobs"] or [token_logprobs[position]]:
        word = alt["token"].strip(" *:_`'\"\n\t").upper()
        if not word:
            continue
        if "CORRECT".startswith(word):
            p_correct += exp(alt["logprob"])
        elif "WRONG".startswith(word) or "INCORRECT".startswith(word):
            p_wrong += exp(alt["logprob"])
    if p_correct + p_wrong == 0:
        return None
    return p_correct / (p_correct + p_wrong)
