# SQL checker project: handoff

Written 2026-11-11. Status: design agreed, nothing built, no money spent.

## Question

Can a small fine-tuned model catch the wrong SQL that large models pass,
and what helps more: better training data, or showing the checker the
query's output?

## Purpose

- Portfolio evidence for ML engineer roles: training, evaluation on
  unseen data, experiment tracking, serving.
- A citable research result with a stated question and limits.
- Practice in SQL and pandas throughout.

## Constraints

- Finish within one week.
- Budget: about $30-35 in API calls, hard cap $50. GPU must be free.
- Do not add scope or cost. If something slips, cut scale, not rigour.

## Working agreements

- The owner is a beginner: explain every term on first use.
- The owner writes the training loop himself. Help debug, do not write it.
- Ask before any call that spends money.
- Keep API keys in a git-ignored .env file. The repo will be public.

## Design

Data
- BIRD text-to-SQL benchmark, cleaned dev split (bird-sql-dev-1106):
  1,534 questions over 11 databases (confirm the database count).
- Mini-Dev (500 questions, annotations corrected in 2026) for the pilot.
- Split by database: 8 for training and validation, 3 held out for test.
  Fix the split before looking at any result.

Models
- Two mid-tier models write the queries and also act as checkers:
  Claude Sonnet 5.5 and GPT-6.1 Sol, at batch prices.
- Optional: swap one for a Gemini Flash model on the free tier.
- Small model: ModernBERT-base is the proposed candidate. Unverified.

Stages
1. Harness: run generated and reference queries in SQLite and compare
   results. Pilot on 100 questions.
2. Large-model checkers: each model checks its own and the other's
   queries, with and without the query's output. Run this on the 3
   held-out databases so it is scored on the same queries as stage 4.
3. Labelled set: real model mistakes, plus correct queries broken on
   purpose (missing filter, wrong join, wrong aggregation level).
   Test set contains real mistakes only.
4. Fine-tune the small model to predict right or wrong, with a
   hand-written training loop.
5. Two-by-two comparison, four training runs:
   data (real only vs real plus broken) x input (query only vs query
   plus output).
6. Stretch: serve the best checker behind a small endpoint, no Docker,
   and report latency.
7. README plus a 3-4 page report, reproducible, limits stated.

## Evaluation rules

- Define result equality once: row order, duplicates, decimal rounding,
  timeouts.
- Label by execution: a broken query counts as wrong only if its result
  actually changes.
- Baselines: always-pass; a no-ML rule (errors or returns nothing =
  wrong); the stage 2 large checkers.
- Report precision and recall on wrong queries, not accuracy.
- Headline number: the small model's score on only the queries the
  large checkers passed.
- False-pass rate by error type, from about 150 hand-tagged mistakes.
- Confidence intervals by resampling the test set.
- Log every training run in MLflow (local).
- Cache every API response to disk so no call is paid for twice.

## Schedule

Day 1: environment, keys, harness with tests, 100-question pilot,
       measure token counts and input lengths, prior-work search.
Day 2: launch full query generation as an overnight batch; write the
       three query-breaking functions.
Day 3: run and label every query; split databases; hand-tag error
       types; launch the checker batch on held-out databases.
Day 4: training loop with MLflow; debug locally; one full run on a
       free GPU.
Day 5: two-by-two runs, all baselines, results tables.
Day 6: README and report; one command reruns the analysis.
Day 7: buffer; endpoint and latency if time allows.

## Cost estimate

Prices looked up 2026-11-11, per million tokens (input / output):
- Claude Sonnet 5.5: $2 / $10, batch $1 / $5
- GPT-6.1 Sol: $2 / $10, batch $1 / $5
- Claude Haiku 5.5 and GPT-6 Luna: $0.10 / $0.50
- Gemini 3.8 Flash: $0.75 / $3.75 until 31 Dec 2026, free tier exists

Estimate at batch prices:
- Query generation, 1,534 questions x 2 models: about $14
- Checker runs on held-out databases, about 3,200 calls: about $15
- Pilot, not batched: under $9
Total about $30-35. GPU $0 on Kaggle or Colab free tiers.

Assumptions: about 3,000 input tokens and 200-300 output tokens per
call, no extended thinking. Real numbers could be double. Day 1
measures them; rescale before launching any batch.

## Machine state (checked 2026-11-11)

- Apple M4, 16 GB RAM, 54 GB disk free.
- Installed: Python 3.14, uv, sqlite3, git.
- Missing: all ML packages in system Python (install per project with
  uv), Docker, any provider API key in the shell.
- Python 3.14 may be too new for torch; pin an older version with uv
  if so.
- Only system Python and the shell were checked.

## Unverified, settle on day 1

- Whether the question is new (prior-work search).
- Whether question + schema + query (+ output) fits the small model's
  input limit.
- Whether ModernBERT-base trains comfortably on a free GPU.
- Real token counts and therefore real cost.
- Free GPU quotas: Kaggle is reported at about 30 hours a week but
  does not publish the figure.

## Decisions already made

- One project only; no further portfolio projects.
- Dev split only, to avoid the large training-set download and keep
  cost down.
- Mid-tier models, because the claim is about large models.
- Batch pricing, launched overnight, because jobs can take up to a day.
- Known limit to state in the report: three held-out databases give a
  few hundred wrong queries at most, so ranges will be wide, and one
  small model on one task does not generalise.

## If time or money runs short

1. Drop the endpoint (stage 6).
2. Cut stage 5 to one comparison.
3. Swap one model for the Gemini free tier.
4. Reduce the held-out checker runs to a sample.

## Sources

- https://bird-bench.github.io
- https://github.com/bird-bench/mini_dev
- https://platform.claude.com/docs/en/about-claude/pricing
- https://developers.openai.com/api/docs/pricing
- https://aistudio.google.com/docs/pricing
