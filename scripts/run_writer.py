"""Ask one model to write SQL for a set of questions, then label each
query correct or wrong by running it against the reference.

Writes one line of JSON per question to <out-dir>/<model>.jsonl.
Safe to stop and rerun: questions already in the output file are skipped,
and every model reply is cached on disk.

Usage (from the project folder):
  uv run python scripts/run_writer.py qwen_coder_14b                (all 500, corrected 2026 questions)
  uv run python scripts/run_writer.py gemma3_12b --limit 3
  uv run python scripts/run_writer.py qwen_coder_14b --workers 4    (4 questions at a time)

The old 2024 pilot (kept to compare the Mac with Kaggle):
  uv run python scripts/run_writer.py qwen_coder_14b --pilot \\
      --questions data/minidev/minidev/MINIDEV/mini_dev_sqlite.json \\
      --out-dir outputs/generations
"""

import argparse
import dataclasses
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sqlcheck.harness import label_query, run_query  # noqa: E402
from sqlcheck.llm import DEFAULT_CACHE_DIR, complete, load_models  # noqa: E402
from sqlcheck.prompts import extract_sql, load_schema, writer_messages  # noqa: E402
from sqlcheck.questions import (  # noqa: E402
    DATABASES_DIR,
    QUESTIONS_2026,
    database_path,
    load_questions,
)

SPLIT = ROOT / "splits/split.json"
OUT_DIR = ROOT / "outputs/minidev2026/generations"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="a name from models.toml")
    parser.add_argument("--questions", type=Path, default=QUESTIONS_2026, help="question file (.json or .jsonl)")
    parser.add_argument("--databases", type=Path, default=DATABASES_DIR, help="folder holding the SQLite databases")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="where the results file goes")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="where model replies are saved")
    parser.add_argument("--base-url", help="reach the model at this address instead of the one in models.toml")
    parser.add_argument("--pilot", action="store_true", help="only the pilot questions (IDs from the 2024 file)")
    parser.add_argument("--limit", type=int, help="stop after this many questions")
    parser.add_argument("--workers", type=int, default=1, help="questions sent to the model at the same time")
    parser.add_argument("--allow-paid", action="store_true", help="permit a paid model")
    args = parser.parse_args()

    config = load_models()[args.model]
    if args.base_url:
        config = dataclasses.replace(config, base_url=args.base_url)

    questions = unique_by_id(load_questions(args.questions))
    if args.pilot:
        pilot_ids = set(json.loads(SPLIT.read_text())["pilot_question_ids"])
        questions = [q for q in questions if q["question_id"] in pilot_ids]
    if args.limit:
        questions = questions[: args.limit]

    out_file = args.out_dir / f"{args.model}.jsonl"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_file.exists():
        done = {json.loads(line)["question_id"] for line in out_file.open()}

    todo = [q for q in questions if q["question_id"] not in done]
    print(f"{args.model}: {len(todo)} to run, {len(questions) - len(todo)} already done", flush=True)

    def job(q):
        return run_one(config, q, args.databases, args.cache_dir, args.allow_paid)

    # Threads let several questions wait on the model at once. Ollama
    # answers them together, which is much faster on a GPU. Results are
    # written by this one thread only, so lines never get mixed up.
    with out_file.open("a") as out, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(job, q) for q in todo]
        for n, future in enumerate(as_completed(futures), 1):
            record = future.result()
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(
                f"[{n}/{len(todo)}] q{record['question_id']} {record['verdict']:8s} "
                f"{record['reason']:16s} in={record['input_tokens']} "
                f"out={record['output_tokens']} {record['seconds']:.1f}s",
                flush=True,
            )

    summarise(out_file, {q["question_id"] for q in questions})


def unique_by_id(questions: list[dict]) -> list[dict]:
    """Keep the first question for each ID (the 2024 file repeats one)."""
    seen, kept = set(), []
    for q in questions:
        if q["question_id"] in seen:
            print(f"note: question {q['question_id']} appears twice; using the first", flush=True)
            continue
        seen.add(q["question_id"])
        kept.append(q)
    return kept


def run_one(config, q: dict, databases: Path, cache_dir: Path, allow_paid: bool) -> dict:
    db_path = database_path(databases, q["db_id"])
    messages = writer_messages(load_schema(db_path), q["question"], q["evidence"])

    start = time.monotonic()
    reply = complete(config, messages, max_tokens=1024, allow_paid=allow_paid, cache_dir=cache_dir)
    seconds = time.monotonic() - start

    sql = extract_sql(reply.text)
    if sql is None:
        verdict, reason = "wrong", "no_sql"
    else:
        reference = run_query(db_path, q["SQL"])
        label = label_query(db_path, sql, q["SQL"], reference_result=reference)
        verdict, reason = label.verdict, label.reason

    return {
        "question_id": q["question_id"],
        "db_id": q["db_id"],
        "difficulty": q["difficulty"],
        "model": config.model,
        "sql": sql,
        "verdict": verdict,
        "reason": reason,
        "input_tokens": reply.input_tokens,
        "output_tokens": reply.output_tokens,
        "seconds": round(seconds, 2),
        "from_cache": reply.from_cache,
        "raw_reply": reply.text,
    }


def summarise(out_file: Path, wanted_ids: set) -> None:
    rows = [json.loads(line) for line in out_file.open()]
    rows = [r for r in rows if r["question_id"] in wanted_ids]
    usable = [r for r in rows if r["verdict"] != "unusable"]
    if not usable:
        return
    correct = sum(r["verdict"] == "correct" for r in usable)
    reasons = {}
    for r in rows:
        reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    fresh = [r for r in rows if not r["from_cache"]]
    print("\n--- summary ---")
    print(f"questions: {len(rows)}  usable: {len(usable)}")
    print(f"correct: {correct}/{len(usable)} = {correct / len(usable):.1%}")
    print(f"outcomes: {reasons}")
    for key in ("input_tokens", "output_tokens"):
        values = [r[key] for r in rows]
        print(f"{key}: mean {statistics.mean(values):.0f}, max {max(values)}")
    if fresh:
        secs = [r["seconds"] for r in fresh]
        print(f"seconds per question (uncached): mean {statistics.mean(secs):.1f}, max {max(secs):.1f}")


if __name__ == "__main__":
    main()
