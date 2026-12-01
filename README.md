# SQL checker

Can a small fine-tuned model catch the wrong SQL that larger models pass?
Does it help to show the checker what the query returned? Does training on
deliberately broken queries help?

ModernBERT-base (150M parameters) is tested against Qwen2.5-Coder 14B and
Gemma 3 12B. They judge 702 model-written SQLite queries on three BIRD
databases that none of them trained on. The full write-up is
**[docs/report.md](docs/report.md)**.

## Results

| checker (test set, 702 queries) | AUROC | catch at 90% pass |
|---|---|---|
| rule: error or no rows = wrong | – | 44.3% *(at 100% pass)* |
| Qwen 14B, query only | 0.760 | 45.2% |
| Qwen 14B, seeing the output | 0.855 | 68.9% |
| Gemma 12B, seeing the output | 0.857 | 61.2% |
| ModernBERT, query only | 0.705 | 36.5% |
| **ModernBERT, seeing the output** *(mean of 3 seeds)* | **0.881** [0.843, 0.915] | **74.9%** |

- **Seeing the output matters most.** It adds +0.146 AUROC for the trained
  model [+0.105, +0.190].
- **With the output, the 150M model ties the 12–14B models on AUROC.**
- **As a second opinion after Qwen passes a query, it catches 58% of the
  wrong ones.** That is 27 points more than asking Gemma [+10, +38], for 2
  points more false alarms.
- **Deliberately broken training queries do not help.** Catch at 90% pass
  falls by 5.6 points [−10.5, −0.9].
- **42% of the hardest "wrong" queries are defensible.** They return the
  right answer in a different shape, or the BIRD reference is questionable.
  Part of the small model's edge comes from learning to flag exactly
  those. On the rest, it ties Qwen.

Brackets are 95% intervals from redrawing test questions. The mistake tags
behind the last point are a first pass by Claude, and the owner's check of
a sample is pending.

**Terms used above**

- **AUROC**: the chance a wrong query is scored as less likely correct than
  a correct one. 0.5 is guessing.
- **Catch at 90% pass**: the share of wrong queries flagged when the
  threshold lets 90% of correct queries through.

## Who wrote what

The owner chose the question and design and made the decisions. Claude
(Anthropic's AI model, in Claude Code) wrote the code, the training loop
included, at the owner's request. It also drafted the mistake tags and the
report. Details are in §9 of the report.

## Layout

```
sqlcheck/          library: query harness, model calls, prompts, query breakers,
                   training data, training helpers, scoring (AUROC, bootstrap)
scripts/           one script per step (below)
kaggle/            notebooks and driver used on Kaggle's free GPUs
splits/            database splits, fixed by seed before any result
outputs/bird_dev/  labels, checker verdicts, training data, predictions, scores,
                   mistake tags (each folder's scores.json holds the numbers)
docs/              report, original plan, prior-work notes
tests/             pytest tests (uv run pytest)
```

## Reproducing

You need Python 3.12+ and [uv](https://docs.astral.sh/uv/). Then:

```bash
uv sync
```

Download BIRD dev (`dev.zip` from https://bird-bench.github.io) and unzip it
to `data/bird_dev/dev_20240627/`, so that `dev.json`, `dev_databases/` and
`dev_tied_append.json` sit there.

Every step has its own script, run with `uv run python scripts/<name>.py`.
Each script's docstring explains it.

| step | scripts | notes |
|---|---|---|
| 1. split and write | `make_splits.py`, `build_kaggle_notebook.py`, `relabel.py` | the notebook does the writing on Kaggle; `relabel.py` relabels on the Mac |
| 2. large checkers | `make_checker_items.py`, the Kaggle checkers notebook, `score_checkers.py` | |
| 3. training data | `make_broken.py`, `make_validation_split.py`, `make_training_data.py` | |
| 4. training | `build_training_bundle.py`, the Kaggle training notebooks (`kaggle/`) | needs `uv sync --group train` |
| 5. scoring | `score_trained.py`, `score_seeds.py`, `make_mistake_cases.py`, `score_mistakes.py` | |

The saved outputs let step 5 run without any model or GPU.

## Credits and licences

- [BIRD](https://bird-bench.github.io) (Li et al., 2023) is CC BY-SA 4.0.
  The files under `outputs/` contain BIRD questions, hints and queries, so
  they are shared under CC BY-SA 4.0.
- ModernBERT-base (Answer.AI and LightOn), Qwen2.5-Coder (Alibaba) and
  Gemma 3 (Google) are used under their own licences.
- Closest prior work: Richardson, *What Predicts Correctness in Text-to-SQL?*,
  arXiv 2607.06799 (2026).
- The code is MIT-licensed (see [LICENSE](LICENSE)). If you use it, please
  cite it: GitHub's "Cite this repository" button reads
  [CITATION.cff](CITATION.cff).
