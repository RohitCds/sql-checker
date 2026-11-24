"""How long are the checker inputs, in ModernBERT's tokens?

ModernBERT reads at most 8,192 tokens, and training time grows with
length, so this decides the max_length setting for training: long enough
that almost nothing is cut, no longer than needed.

Needs ModernBERT's tokenizer file (2 MB, git-ignored):
  mkdir -p data/modernbert_tokenizer
  curl -L -o data/modernbert_tokenizer/tokenizer.json \\
    https://huggingface.co/answerdotai/ModernBERT-base/resolve/main/tokenizer.json

Usage (from the project folder):
  uv run python scripts/token_lengths.py
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tokenizers import Tokenizer  # noqa: E402

from sqlcheck.training_data import SPLITS, load_examples  # noqa: E402

TOKENIZER = ROOT / "data/modernbert_tokenizer/tokenizer.json"
LIMITS = (512, 1024, 2048, 4096, 8192)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))

    print(f"{'split':10s} {'input':12s} {'n':>5s} {'median':>7s} {'95%':>6s} {'99%':>6s} {'max':>6s}   "
          + "  ".join(f"over {n}" for n in LIMITS))
    longest = []
    for split in SPLITS:
        for with_output in (False, True):
            examples = load_examples(split, "real+broken", with_output)
            lengths = [len(enc.ids) for enc in tokenizer.encode_batch([e["text"] for e in examples])]
            ranked = sorted(lengths)
            at = lambda share: ranked[min(int(share * len(ranked)), len(ranked) - 1)]
            print(f"{split:10s} {'with output' if with_output else 'query only':12s} {len(ranked):5d} "
                  f"{at(0.5):7d} {at(0.95):6d} {at(0.99):6d} {ranked[-1]:6d}   "
                  + "  ".join(f"{sum(n > limit for n in lengths):>{len(f'over {limit}')}d}" for limit in LIMITS))
            longest += [(n, split, with_output, e["example_id"], e["db_id"]) for n, e in zip(lengths, examples)]

    print("\nlongest inputs:")
    for n, split, with_output, example_id, db in sorted(longest, reverse=True)[:5]:
        print(f"  {n:6d} tokens  {split} / {'with output' if with_output else 'query only'} / {example_id} ({db})")


if __name__ == "__main__":
    main()
