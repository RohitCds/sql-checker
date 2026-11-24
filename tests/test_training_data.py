import json

import pytest

from sqlcheck.training_data import checker_input, load_examples


def test_checker_input_puts_schema_last_and_output_only_when_given():
    without = checker_input("CREATE TABLE t (a INT)", " How many? ", "", "SELECT COUNT(*) FROM t")
    with_out = checker_input("CREATE TABLE t (a INT)", "How many?", "count rows", "SELECT COUNT(*) FROM t", "Columns: n\n1 row:\n3")
    assert without == (
        "Question: How many?\n\nHint: (none)\n\nQuery:\nSELECT COUNT(*) FROM t\n\nSchema:\nCREATE TABLE t (a INT)"
    )
    assert "Output:\nColumns: n\n1 row:\n3\n\nSchema:" in with_out
    assert with_out.endswith("CREATE TABLE t (a INT)")


@pytest.fixture()
def folder(tmp_path):
    (tmp_path / "schemas.json").write_text(json.dumps({"db": "CREATE TABLE t (a INT)"}))

    def example(i, source, label):
        return {"example_id": f"{source}-{i}", "source": source, "db_id": "db", "question": "Q?",
                "evidence": "", "sql": "SELECT a FROM t", "label": label, "output": "Columns: a\n1 row:\n1"}

    rows = [example(1, "writer", 0), example(2, "writer", 1), example(3, "broken", 1), example(4, "reference", 0)]
    (tmp_path / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "test.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return tmp_path


def test_load_examples_data_choice_only_changes_train(folder):
    assert [e["source"] for e in load_examples("train", "real", directory=folder)] == ["writer", "writer"]
    assert len(load_examples("train", "real+broken", directory=folder)) == 4
    assert [e["source"] for e in load_examples("test", "real+broken", directory=folder)] == ["writer", "writer"]


def test_load_examples_output_switch(folder):
    assert "Output:" not in load_examples("train", directory=folder)[0]["text"]
    assert "Output:" in load_examples("train", with_output=True, directory=folder)[0]["text"]


def test_load_examples_rejects_unknown_choices(folder):
    with pytest.raises(ValueError):
        load_examples("dev", directory=folder)
    with pytest.raises(ValueError):
        load_examples("train", "broken", directory=folder)
