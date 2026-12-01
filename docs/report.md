# Can a small checker catch the wrong SQL that larger models pass?

A fine-tuned ModernBERT-base (150M parameters) against two 12–14B open
models as checkers of model-written SQL on the BIRD benchmark. The report
also asks whether showing the checker the query's output helps, and whether
training on deliberately broken queries helps.

*Written November 2026. Every number below is reproduced by the scripts named
next to it. Square brackets are 95% intervals from 2,000 redraws of the test
questions (both writers' queries for a question are drawn together).*

## 1. Question and short answer

**Question.** When a model writes SQL, a second model can be asked "is this
query right?". Can a small model trained for that one job do better than
large general models, and what helps it most?

**Short answer**, on 702 model-written queries over three databases the
small model never saw:

- **Seeing the output is what matters.** A checker that sees what the query
  returned does far better than one that sees only the query. For the
  trained model AUROC goes from 0.705 to 0.851 (+0.146 [+0.105, +0.190]).
- **With the output, the small model matches the large ones.** AUROC is
  0.881 [0.843, 0.915] (5 epochs, mean of 3 seeds) against 0.855 for
  Qwen2.5-Coder 14B and 0.857 for Gemma 3 12B. Neither gap is
  statistically clear.
- **As a second opinion it adds the most.** Of the wrong queries Qwen passed,
  ModernBERT catches 58% while flagging 9% of the correct ones Qwen passed.
  That is 26.9 points [+10.3, +38.0] more than asking Gemma.
- **Deliberately broken training queries do not help.** They slightly hurt
  (−5.6 points of catch at 90% pass [−10.5, −0.9]) and make training less
  stable.
- **About 42% of the hardest "wrong" queries are arguably right.** They
  differ from BIRD's answer by an extra column or an arguable reading. Some
  of ModernBERT's edge comes from learning to flag exactly those. On the
  rest, it ties Qwen.

## 2. Prior work

The closest study is Richardson (arXiv 2607.06799, July 2026). It fine-tuned
the same ModernBERT-base on BIRD to predict query correctness. On databases
unseen in training it reached AUROC 0.670, below a GPT-4o checker (0.710).
Its checkers never saw the query's output, and it did not train on broken
queries. Those are this project's two additions.

Our query-only ModernBERT (0.705) agrees with its finding that a small
query-only checker transfers poorly. The output changes the picture.

## 3. Data and labels

- **Benchmark.** BIRD dev (2024-06-27 release): 1,534 questions over 11
  SQLite databases, each with a hint ("evidence") and a reference query.
- **Writers.** Qwen2.5-Coder 14B and Gemma 3 12B, free open models run
  through Ollama on Kaggle GPUs. Each wrote one SQLite query per question.
  They got 58.9% and 51.8% right.
- **Labels.** A query is *correct* if running it returns the same result as
  the reference: same columns in the same order, rows compared as sets,
  decimals rounded to 6 places. BIRD's extra accepted answers for tied
  results also count. This is BIRD's own definition (execution accuracy).
- **Split, by database.** It was fixed by a seeded random draw before any
  model result was seen:
  - test: debit_card_specializing, student_club and superhero. That is 351
    questions and 702 queries: 219 wrong, 483 correct;
  - validation: codebase_community and formula_1;
  - training: the other six.
- **Kinds of wrong test query.**
  - 49 fail to run;
  - 48 return no rows;
  - 122 run and return rows. These are the **hard cases**: the simple rule
    "an error or no rows means wrong" already catches the other 97.
  - Every correct test query returns rows.

**Training data** (six training databases, 3,669 examples):

- 1,646 writer queries with their real labels;
- 764 BIRD reference queries as extra correct examples. They are rewritten
  in the writers' formatting (sqlglot), so formatting does not give them
  away;
- in the "+ broken" setting, 1,259 deliberately broken queries. Each was
  made by dropping a filter, changing a join or changing the aggregation
  level of a correct query, and kept only if its result really changed.

Validation (720) and test (702) hold writer queries only.

## 4. The checkers

- **Large checkers.** The two writer models also judged all 702 test
  queries, their own and the other's. Each judged every query twice: once
  seeing only the query, once also seeing up to 20 rows of its output. They
  were told BIRD's correctness rules (extra columns make a query wrong) and
  that the hint is reliable. Their score is the token probability they gave
  to "CORRECT".
- **Small checker.** ModernBERT-base with a two-way classification head.
  - Input: question, hint, query, the output when used, then the schema
    last, so truncation at 3,072 tokens cuts schema first.
  - Training: class-weighted cross-entropy, learning rate 5e-5, effective
    batch 16, fp16 on Kaggle's free T4 GPUs.
  - The epoch is chosen on validation AUROC.
  - Every run is logged in MLflow.
  - The training loop was written by Claude (see §9).

## 5. How checkers are scored

- **AUROC.** The chance a random wrong query gets a lower "probability
  correct" than a random correct one. 0.5 is guessing; 1 is perfect.
- **Catch at 90% pass.** Call a query wrong when its score falls below the
  cut-off that lets 90% of correct queries through, then count the share of
  wrong queries caught. This puts checkers with different calibrations on
  equal terms. The cut-off is set on the test queries themselves, as for
  every checker, so it flatters all of them equally. §6.3 gives the honest
  deployment number.
- **Hard.** The same metrics on wrong queries that return rows, against all
  correct ones.
- **Intervals and paired differences.** A paired difference compares two
  checkers on the same redraws.

## 6. Results

### 6.1 Everyone on the same 702 test queries

| checker | AUROC | hard AUROC | catch @90% pass | hard catch @90% |
|---|---|---|---|---|
| rule: error or no rows = wrong | – | – | 44.3% *(at 100% pass)* | 0% |
| Qwen 14B, query only | 0.760 | 0.731 | 45.2% | 38.5% |
| Gemma 12B, query only | 0.781 | 0.779 | 47.5% | 48.4% |
| Qwen 14B, with output | 0.855 | 0.752 | 68.9% | 44.3% |
| Gemma 12B, with output | 0.857 | 0.760 | 61.2% | 34.4% |
| ModernBERT real, query only *(3 epochs, seed 0)* | 0.705 | 0.696 | 36.5% | 40.2% |
| ModernBERT real + broken, query only *(3 epochs, seed 0)* | 0.668 | 0.657 | 23.7% | 25.4% |
| ModernBERT real, with output *(5 epochs, 3 seeds)* | **0.881** | **0.789** | **74.9%** | **54.9%** |
| ModernBERT real + broken, with output *(5 epochs, 3 seeds)* | 0.874 | 0.774 | 69.3% | 44.8% |

Sources: `scripts/score_checkers.py`, `score_trained.py`, `score_seeds.py`.

The best trained model's interval is AUROC [0.843, 0.915] and hard AUROC
[0.729, 0.842].

### 6.2 What changes the result

- **Showing the output** helps every checker overall:
  - Qwen +0.095 AUROC [+0.048, +0.145];
  - Gemma +0.077 [+0.029, +0.125];
  - ModernBERT (3 epochs) +0.146 [+0.105, +0.190].

  On hard cases the effect is unclear for all three. For Gemma, the output
  *lowers* hard-case catch at 90% pass (−13.9 points [−26.9, 0.0]). Much of
  the overall gain comes from errors and empty results that the rule would
  catch anyway.
- **Training longer** helps. Each first run's best epoch was its last, so a
  second round trained for 5 epochs with 3 seeds. Seed 0, 3 → 5 epochs:
  - hard catch at 90% pass +13.9 points [+3.4, +27.4];
  - AUROC +0.027 [−0.001, +0.053].

  Some 5-epoch runs still peaked at their last epoch, so longer training
  might help further.
- **Broken training queries** do not help in any setting:
  - with output, 5 epochs: AUROC −0.006 [−0.026, +0.013]; catch at 90% pass
    −5.6 points [−10.5, −0.9]; hard catch −10.1 [−18.4, −1.5];
  - query only: catch at 90% pass −12.8 [−21.5, −0.5].

  They also triple the spread between seeds (AUROC sd 0.030 against 0.009).
  A caveat: the generator was written by Claude and makes three kinds of
  mistake, which are not the mistakes the writers make most (§6.5). A
  different generator could give a different answer.
- **Small against large, with output** (5 epochs, mean of 3 seeds):
  - against Qwen: AUROC +0.026 [−0.014, +0.066]; catch at 90% pass +5.9
    [−2.6, +12.9]. Not distinguishable;
  - against Gemma: AUROC +0.024 [−0.009, +0.057]; catch at 90% pass +13.7
    [+4.2, +20.7]; hard catch +20.5 [+5.3, +32.1].

### 6.3 Would the cut-off work in practice?

A real user must set the cut-off without the test labels. So each run's
cut-off was set to pass 90% of correct *validation* queries, then applied
to test.

| | correct test queries passed | wrong test queries caught |
|---|---|---|
| 3-epoch runs | 40%–85% | – |
| 5-epoch runs | 83%–93% | 62%–82% |

The 3-epoch runs missed the 90% target badly. The 5-epoch runs land close
to it. The model's raw 0.5 threshold is not usable on its own: depending on
the seed, it passes between 43% and 93% of correct queries.

### 6.4 Headline: a second opinion after a large checker passes a query

This was the number the project set out to report. A large checker
(with output) calls a query CORRECT. What does a second checker, at its
90%-pass cut-off, add?

| first checker passed... | second opinion | wrong caught | wrong caught, not defensible | correct flagged |
|---|---|---|---|---|
| Qwen: 577 queries, 108 wrong | ModernBERT real | 58% [47, 69] | 67% [55, 79] | 9% |
| | ModernBERT real + broken | 49% | 56% | 10% |
| | Gemma, with output | 31% [22, 45] | 41% [27, 57] | 8% |
| Gemma: 589 queries, 119 wrong | ModernBERT real | 58% [47, 67] | 68% [57, 79] | 9% |
| | ModernBERT real + broken | 52% | 59% | 10% |
| | Qwen, with output | 45% [34, 59] | 68% [53, 80] | 8% |

How ModernBERT compares with the other large model as the second opinion:

- **After Qwen**, ModernBERT catches 26.9 points more wrong queries than
  Gemma [+10.3, +38.0]. It costs 1.8 points more false flags [+0.5, +3.4].
- **After Gemma**, ModernBERT and Qwen are level on the non-defensible
  wrong queries: +0.5 [−13.2, +14.6].

Source: `scripts/score_mistakes.py`.

### 6.5 Which mistakes get caught

Claude tagged all 219 wrong test queries by kind of mistake (definitions in
`outputs/bird_dev/mistakes/README.md`). Each was also marked **defensible**
when a careful reader could accept it as answering the question.

| mistake | n | Qwen + output | Gemma + output | ModernBERT real |
|---|---|---|---|---|
| value spelled differently from the data (`'discount'` for `'Discount'`) | 44 | 91% | 70% | 92% |
| column or table that does not exist | 41 | 100% | 100% | 100% |
| right answer, different shape (extra column, names for ids) | 24 | 8% | 12% | 40% |
| sound reading, questionable reference | 23 | 35% | 39% | 51% |
| right idea, wrong table or column | 23 | 78% | 74% | 83% |
| arithmetic (integer division, wrong formula) | 13 | 69% | 38% | 87% |
| wrong or invented filter | 12 | 100% | 50% | 67% |
| missing filter | 11 | 45% | 36% | 55% |
| join on wrong keys, or one that multiplies rows | 10 | 70% | 90% | 77% |
| aggregation at the wrong level | 7 | 14% | 14% | 5% |

Caught at each checker's 90%-pass cut-off; ModernBERT is the mean of 3
seeds. The groups are small, so read the table as a sketch.

Three patterns stand out:

- **Misspelled values are the most common mistake**, and the output gives
  them away: the query returns 0, NULL or nothing. Every checker that sees
  the output catches most of them. Several were *invited* by BIRD hints that
  do not match the data (the hint says `'stealth'`, the data says
  `'Stealth'`).
- **Wrong aggregation level is nearly invisible to every checker that sees
  the output.** The numbers look plausible. Seeing only the query, both
  large models caught 57%.
- **ModernBERT flags differently shaped right answers** (40% of them, against
  8–12% for the large models). It has learned BIRD's strict column rule from
  its labels. That counts as "catching" under BIRD's scoring, but a user
  would mostly not want those queries flagged.

### 6.6 How much of "wrong" is really wrong

51 of the 122 hard wrong queries (42%) are marked defensible:

- 23 return the right answer in a different shape;
- 23 are sound readings where BIRD's reference is questionable or the
  question ambiguous. For example, the reference groups superheroes by name
  and so merges different heroes called Captain Marvel;
- the other 5 are 3 that differ only by a NULL row the reference drops, and
  2 ties broken by LIMIT 1.

On the 71 hard wrong queries that remain:

| checker | AUROC | catch @90% pass | defensible queries flagged |
|---|---|---|---|
| Qwen 14B, with output | 0.847 [0.790, 0.897] | 63.4% | 17.6% |
| Gemma 12B, with output | 0.799 [0.739, 0.857] | 42.3% | 23.5% |
| ModernBERT real (3 seeds) | 0.845 [0.790, 0.896] | 62.0% | 45.1% |
| ModernBERT real + broken | 0.815 [0.769, 0.860] | 46.5% | 42.5% |

Against Qwen, ModernBERT's clean hard AUROC difference is −0.002
[−0.069, +0.062], and it flags 27.5 points more defensible queries
[+1.4, +44.4]. Against Gemma it still catches 19.7 points more
[+3.7, +33.8].

**So:** on the mistakes a person would also call mistakes, the 150M model
matches the 14B model. Its apparent lead on hard cases comes from agreeing
with BIRD's strict scoring.

## 7. Limits

- **Small test set.** Three databases and 351 questions give wide
  intervals. Many comparisons were made, so one or two "clear" differences
  may be chance.
- **One benchmark, one small model.** Two mid-sized open checkers, not
  frontier models. The original plan used paid frontier models; the project
  stayed on free models. A stronger checker might close or reverse the gap.
- **The labels are BIRD's execution match.** They count differently shaped
  right answers as wrong, and §6.6 shows that matters. The mistake tags and
  the "defensible" judgements are one reader's judgement (Claude's) and
  have not been checked by a second person, so §6.5–6.6 should be read as
  provisional. A random 30-case sample for checking them is in
  `outputs/bird_dev/mistakes/review_sample.md`.
- **The training recipe was barely tuned.** One learning rate, one input
  length, and 5 epochs at most. The best epoch was often the last one.
- **The broken-query result depends on the generator.** Only three kinds of
  breakage were used, written once and not tuned.
- **The large checkers' score is a token probability**, which is coarse.
  Their own verdicts (CORRECT/WRONG) catch less: 50.7% for Qwen and 45.7% for
  Gemma, at a 97% pass rate.

## 8. Reproducing and checking

- **Running it again.** Every step is a script, and the README lists them in
  order.
  - Data splits are fixed by seeds and committed.
  - Every model reply is cached.
  - Every prediction is saved, so all tables can be recomputed without a
    GPU.
  - Training ran on Kaggle's free T4s from notebooks that refuse to start
    unless every file's SHA-256 fingerprint matches the repository.
- **An independent check.** Every trained run's test AUROC was recomputed by
  brute-force counting of all wrong/correct pairs, using none of the
  project's scoring code. It matched to four decimals (largest difference
  0).

## 9. Who did what

The project owner chose the question and the design, made the decisions
along the way (data, models, budget, what to report) and checked the
results.

Claude (Anthropic's AI model, working through Claude Code) wrote the code:

- the harness, model calls, data building, scoring and the Kaggle
  notebooks;
- the **training loop**, which was originally planned to be written by the
  owner, and which the owner asked Claude to write;
- the first-pass mistake tags;
- this report.

## Credits

- BIRD (Li et al., 2023), used under CC BY-SA 4.0. The files under
  `outputs/` contain BIRD questions, hints and queries, so they are shared
  under the same licence.
- ModernBERT-base (Answer.AI and LightOn), Qwen2.5-Coder (Alibaba) and
  Gemma 3 (Google) are used under their own licences.
- The project's code is MIT-licensed (LICENSE in the repository).
