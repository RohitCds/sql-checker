import sqlite3

from sqlcheck.prompts import extract_sql, load_schema, writer_messages


def test_takes_the_last_sql_block():
    text = (
        "First idea:\n```sql\nSELECT 1\n```\nBetter:\n"
        "```sql\nSELECT name FROM t;\n```\nDone."
    )
    assert extract_sql(text) == "SELECT name FROM t"


def test_prefers_sql_block_over_other_code_blocks():
    text = "```sql\nSELECT a FROM t\n```\n```text\nnote\n```"
    assert extract_sql(text) == "SELECT a FROM t"


def test_falls_back_to_unlabelled_block():
    assert extract_sql("```\nSELECT 2\n```") == "SELECT 2"


def test_accepts_bare_sql():
    assert extract_sql("  WITH x AS (SELECT 1) SELECT * FROM x;") == (
        "WITH x AS (SELECT 1) SELECT * FROM x"
    )


def test_no_sql_gives_none():
    assert extract_sql("I cannot answer that.") is None
    assert extract_sql("```sql\n\n```") is None


def test_schema_is_read_from_the_database(tmp_path):
    path = tmp_path / "x.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("CREATE TABLE a (id INTEGER); CREATE TABLE b (n TEXT);")
    conn.close()
    schema = load_schema(path)
    assert "CREATE TABLE a" in schema and "CREATE TABLE b" in schema


def test_messages_include_question_hint_and_schema():
    messages = writer_messages("CREATE TABLE t (x)", "How many?", "")
    assert messages[0]["role"] == "system"
    user = messages[1]["content"]
    assert "CREATE TABLE t (x)" in user
    assert "Question: How many?" in user
    assert "Hint: (none)" in user


# --- checker prompts -------------------------------------------------------

from sqlcheck.harness import QueryResult  # noqa: E402
from math import log  # noqa: E402

from sqlcheck.prompts import checker_messages, describe_output, parse_check, verdict_probability  # noqa: E402


def test_the_two_checker_prompts_differ_only_in_the_output():
    without = checker_messages("CREATE TABLE t (a)", "How many?", "", "SELECT 1")
    with_out = checker_messages("CREATE TABLE t (a)", "How many?", "", "SELECT 1", "1 row:\n1")
    assert "returned" not in without[1]["content"]
    assert with_out[1]["content"].startswith(without[1]["content"])
    assert with_out[1]["content"].endswith("What the query returned:\n1 row:\n1")
    assert "what the query returned" in with_out[0]["content"]
    assert "Hint: (none)" in without[1]["content"]


def test_output_shows_columns_rows_and_how_many_are_hidden():
    result = QueryResult("ok", tuple((i, None, "x" * 100) for i in range(25)), ("id", "n", "s"))
    text = describe_output(result, max_rows=20, max_chars=10)
    lines = text.splitlines()
    assert lines[0] == "Columns: id | n | s"
    assert lines[1] == "25 rows:"
    assert lines[2] == "0 | NULL | xxxxxxx..."
    assert lines[-1] == "... and 5 more rows"
    assert len(lines) == 2 + 20 + 1


def test_output_for_errors_and_empty_results():
    assert "no such column: b" in describe_output(QueryResult("error", error="no such column: b"))
    empty = describe_output(QueryResult("ok", (), ("a",)))
    assert empty == "Columns: a\nThe query returned no rows."
    assert describe_output(QueryResult("ok", ((1,),), ("a",))).splitlines()[1] == "1 row:"


def test_reads_the_final_verdict_and_probability():
    text = (
        "At first the verdict: WRONG seemed likely, but the join is fine.\n"
        "Verdict: **CORRECT**\nProbability correct: 85"
    )
    assert parse_check(text) == ("correct", 0.85)
    assert parse_check("Verdict: Incorrect\nProbability correct: 10%") == ("wrong", 0.10)
    assert parse_check("Verdict: wrong") == ("wrong", None)
    assert parse_check("I am not sure.") == (None, None)


def _tok(token, alternatives=None):
    """One token of a reply; alternatives are (token, probability) pairs."""
    alternatives = alternatives or [(token, 1.0)]
    return {"token": token, "logprob": log(alternatives[0][1]),
            "top_logprobs": [{"token": a, "logprob": log(p)} for a, p in alternatives]}


def test_verdict_probability_reads_the_last_verdict_word():
    tokens = [
        _tok("The verdict"), _tok(" is"), _tok(" WR", [(" WR", 0.9), (" COR", 0.1)]), _tok("ONG"), _tok(".\n"),
        _tok("Ver"), _tok("dict"), _tok(":"), _tok(" **"),
        _tok("COR", [("COR", 0.6), ("WR", 0.3), ("IN", 0.05), ("The", 0.05)]),
        _tok("RECT"), _tok("**\nProbability correct: 70"),
    ]
    assert abs(verdict_probability(tokens) - 0.6 / 0.95) < 1e-9


def test_verdict_probability_is_none_without_a_verdict():
    assert verdict_probability(None) is None
    assert verdict_probability([_tok("I"), _tok(" am"), _tok(" unsure")]) is None
