"""The examples a small checker model (ModernBERT) learns from.

Vocabulary used in this file
- "example": one query to judge, with its label. label 1 means the query
  is WRONG, 0 means it is correct: wrong queries are what the checker
  is meant to find, so they are the "positive" class.
- "source": where an example came from:
    writer     a query one of the two writer models wrote (a real mistake
               or a real correct answer);
    broken     a correct reference query deliberately broken, whose
               result really changed (always label 1);
    reference  the same reference query, unbroken (always label 0). It is
               stored in the same rewritten style as the broken ones, so
               the model cannot tell them apart by formatting alone.
- "input text": the single piece of text the model reads. Two versions:
  query only, or query plus what it returned (see checker_input).

The four planned training runs choose from the same files:
  data  = "real"         writer examples only
          "real+broken"  writer, broken and reference examples
  input = with_output False or True
Validation and test examples are always real (writer) queries only.
"""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = PROJECT_ROOT / "outputs/bird_dev/training"
SPLITS = ("train", "validation", "test")
DATA_CHOICES = {"real": {"writer"}, "real+broken": {"writer", "broken", "reference"}}


def checker_input(schema: str, question: str, evidence: str, sql: str, output: str | None = None) -> str:
    """The text the small checker reads for one query.

    The same facts the large checkers saw, without their instructions.
    The schema comes last on purpose: if the text is longer than the model
    can read, the end is cut off, and losing part of the schema hurts less
    than losing the query or its output.
    """
    parts = [
        f"Question: {question.strip()}",
        f"Hint: {evidence.strip() or '(none)'}",
        f"Query:\n{sql.strip()}",
    ]
    if output is not None:
        parts.append(f"Output:\n{output}")
    parts.append(f"Schema:\n{schema}")
    return "\n\n".join(parts)


def load_examples(
    split: str,
    data: str = "real",
    with_output: bool = False,
    directory: str | Path = TRAINING_DIR,
) -> list[dict]:
    """Read one split as a list of {"text", "label", ...} dictionaries.

    split:       "train", "validation" or "test"
    data:        "real" or "real+broken"; only changes the train split
    with_output: whether the text includes what the query returned

    Each dictionary keeps the example's other fields (example_id, source,
    db_id, kind of output, ...) so results can be broken down later.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, not {split!r}")
    if data not in DATA_CHOICES:
        raise ValueError(f"data must be one of {sorted(DATA_CHOICES)}, not {data!r}")
    directory = Path(directory)
    schemas = json.loads((directory / "schemas.json").read_text())
    keep = DATA_CHOICES[data] if split == "train" else {"writer"}
    examples = []
    with (directory / f"{split}.jsonl").open() as f:
        for line in f:
            e = json.loads(line)
            if e["source"] not in keep:
                continue
            e["text"] = checker_input(
                schemas[e["db_id"]], e["question"], e["evidence"], e["sql"],
                e["output"] if with_output else None,
            )
            examples.append(e)
    return examples
