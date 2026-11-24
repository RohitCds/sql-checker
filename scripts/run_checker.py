"""Ask one model to judge every test query, with and without its output.

Reads outputs/bird_dev/checker/items.jsonl (made by make_checker_items.py)
and asks the checker about each query twice: once seeing only the query,
once also seeing what it returned. Each checker judges both writers'
queries, so we see how it does on its own mistakes and on the other's.

Writes one line of JSON per (query, version) to <out-dir>/<checker>.jsonl.
Safe to stop and rerun: finished lines are skipped, replies are cached.

Usage (from the project folder):
  uv run python scripts/run_checker.py qwen_coder_14b --limit 10      (quick look)
  uv run python scripts/run_checker.py gemma3_12b --workers 4
"""

import argparse
import dataclasses
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sqlcheck.llm import DEFAULT_CACHE_DIR, complete, load_models  # noqa: E402
from sqlcheck.prompts import CONDITIONS, checker_messages, parse_check, verdict_probability  # noqa: E402

ITEMS_DIR = ROOT / "outputs/bird_dev/checker"
OUT_DIR = ROOT / "outputs/bird_dev/checker/checks"
LABELS = ROOT / "outputs/bird_dev/labels"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="a name from models.toml")
    parser.add_argument("--items-dir", type=Path, default=ITEMS_DIR, help="folder with items.jsonl and schemas.json")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--base-url", help="reach the model at this address instead of the one in models.toml")
    parser.add_argument("--limit", type=int, help="only the first N queries")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--allow-paid", action="store_true")
    args = parser.parse_args()

    config = load_models()[args.model]
    if args.base_url:
        config = dataclasses.replace(config, base_url=args.base_url)
    items = [json.loads(line) for line in (args.items_dir / "items.jsonl").open()]
    items = items[: args.limit] if args.limit else items
    schemas = json.loads((args.items_dir / "schemas.json").read_text())

    out_file = args.out_dir / f"{args.model}.jsonl"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_file.exists():
        done = {(r["item_id"], r["condition"]) for r in map(json.loads, out_file.open())}
    # Both versions of one query are sent one after the other.
    todo = [(item, c) for item in items for c in CONDITIONS if (item["item_id"], c) not in done]
    print(f"{args.model}: {len(todo)} checks to run, {len(done)} already done", flush=True)

    def job(item, condition):
        return check_one(config, item, condition, schemas, args.cache_dir, args.allow_paid)

    with out_file.open("a") as out, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(job, item, c) for item, c in todo]
        for n, future in enumerate(as_completed(futures), 1):
            r = future.result()
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
            out.flush()
            print(f"[{n}/{len(todo)}] {r['item_id']:22s} {r['condition']:14s} {str(r['verdict']):8s} "
                  f"p={r['p_correct']} p_tok={r['p_verdict'] if r['p_verdict'] is None else round(r['p_verdict'], 3)} out={r['output_tokens']} {r['seconds']:.1f}s", flush=True)

    summarise(out_file, {item["item_id"] for item in items})


def check_one(config, item: dict, condition: str, schemas: dict, cache_dir: Path, allow_paid: bool) -> dict:
    output = item["output"] if condition == "with_output" else None
    messages = checker_messages(schemas[item["db_id"]], item["question"], item["evidence"], item["sql"], output)
    start = time.monotonic()
    reply = complete(config, messages, max_tokens=1024, top_logprobs=10, allow_paid=allow_paid, cache_dir=cache_dir)
    seconds = time.monotonic() - start
    verdict, p_correct = parse_check(reply.text)
    return {
        "item_id": item["item_id"],
        "question_id": item["question_id"],
        "db_id": item["db_id"],
        "writer": item["writer"],
        "checker": config.name,
        "condition": condition,
        "verdict": verdict,          # "correct", "wrong", or None if unreadable
        "p_correct": p_correct,      # the probability the checker wrote down (0-1), or None
        "p_verdict": verdict_probability(reply.token_logprobs),  # its token probability of CORRECT; the main score
        "input_tokens": reply.input_tokens,
        "output_tokens": reply.output_tokens,
        "seconds": round(seconds, 2),
        "from_cache": reply.from_cache,
        "raw_reply": reply.text,
    }


def summarise(out_file: Path, wanted: set) -> None:
    """Counts per version; accuracy too when the labels are on this machine."""
    rows = [r for r in map(json.loads, out_file.open()) if r["item_id"] in wanted]
    truth = {}
    for path in LABELS.glob("*.jsonl"):
        for r in map(json.loads, path.open()):
            truth[f"{path.stem}-{r['question_id']}"] = r["verdict"]
    print("\n--- summary ---")
    for condition in CONDITIONS:
        sub = [r for r in rows if r["condition"] == condition]
        if not sub:
            continue
        print(f"{condition}: {len(sub)} checks, verdicts {dict(Counter(r['verdict'] for r in sub))}, "
              f"no probability written: {sum(r['p_correct'] is None for r in sub)}, "
              f"no token probability: {sum(r['p_verdict'] is None for r in sub)}")
        judged = [r for r in sub if r["item_id"] in truth and r["verdict"]]
        wrong = [r for r in judged if truth[r["item_id"]] == "wrong"]
        right = [r for r in judged if truth[r["item_id"]] == "correct"]
        if wrong and right:
            caught = sum(r["verdict"] == "wrong" for r in wrong)
            passed = sum(r["verdict"] == "correct" for r in right)
            print(f"  wrong queries caught: {caught}/{len(wrong)}   correct queries passed: {passed}/{len(right)}")
    if rows:
        print(f"output tokens: mean {sum(r['output_tokens'] for r in rows) / len(rows):.0f}, "
              f"max {max(r['output_tokens'] for r in rows)}")


if __name__ == "__main__":
    main()
