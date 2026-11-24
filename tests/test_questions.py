import json

from sqlcheck.questions import database_path, load_questions


def test_reads_a_json_list(tmp_path):
    path = tmp_path / "q.json"
    path.write_text(json.dumps([{"question_id": 1}, {"question_id": 2}]))
    assert [q["question_id"] for q in load_questions(path)] == [1, 2]


def test_reads_one_object_per_line_and_skips_blank_lines(tmp_path):
    path = tmp_path / "q.jsonl"
    path.write_text('{"question_id": 0}\n\n{"question_id": 1}\n')
    assert [q["question_id"] for q in load_questions(path)] == [0, 1]


def test_database_path(tmp_path):
    assert database_path(tmp_path, "superhero") == tmp_path / "superhero" / "superhero.sqlite"
