# Prior work

Search done 2026-11-11. Not exhaustive: four web searches and one paper
read in full.

## Closest paper

Richardson, "What Predicts Correctness in Text-to-SQL? A
Selective-Prediction Study", arXiv 2607.06799, July 2026.
https://arxiv.org/abs/2607.06799

What it did that overlaps with this project
- Same benchmark (BIRD), same labelling method (run the query, compare
  with the reference result).
- Fine-tuned the same small model, ModernBERT-base, to predict whether a
  generated query is correct, and tested it on databases held out of
  training.
- Compared it with large models acting as checkers.

What it found (AUROC: 0.5 is guessing, 1.0 is perfect ranking of correct
above wrong queries)
- Small fine-tuned checker on databases seen in training: 0.785.
- The same checker on unseen databases: 0.670.
- Large model checker (GPT-4o, no training) on unseen databases: 0.710.
- Two large checkers from different providers combined: 0.822.
- Things that did not close the gap on unseen databases: a bigger
  fine-tuned model, more varied training databases, training on the large
  checker's explanations, training on a second benchmark.

What it did not do, and this project does
- Its checkers never saw the query's output. This project's
  "query only vs query plus output" comparison is untested there.
- It did not train on correct queries broken on purpose. This project's
  "real only vs real plus broken" comparison is untested there.
- It did not score the small checker on only the queries the large
  checkers passed (this project's headline number). It did report that
  two large checkers disagree often (correlation 0.43).
- Its queries came from weaker generators (GPT-4o-mini, 45% correct).
- It used 800 questions over 8 databases; error analysis was by query
  feature, not hand-tagged error types.

## What this means for the project

- The basic question is not new. Expect the query-only small checker to
  do worse than the large checkers on held-out databases.
- The two-by-two comparison tests two fixes that paper did not try. The
  honest framing is: "a small checker is known to transfer poorly to new
  databases; do execution output or deliberately broken training queries
  help?"
- A negative result (neither helps) is a real possibility and still
  reportable.

## Other related work (abstracts only, not read in full)

- SQLens, arXiv 2506.04494: combines database and model signals to flag
  wrong clauses, then trains a classifier; reports a 25.78% F1 gain over
  model self-checking on BIRD and Spider.
  https://arxiv.org/abs/2506.04494
- Node-level error classifiers over the query's parse tree,
  arXiv 2511.13984. https://arxiv.org/abs/2511.13984
- Somov and Tutubalina, selective classification for text-to-SQL,
  arXiv 2501.09527.

## Other day-1 facts checked

- BIRD dev: 1,534 questions over 11 databases. Confirmed by several
  papers; database names not yet listed (will come from the download).
- ModernBERT-base: 149 million parameters, input limit 8,192 tokens,
  designed to run on a T4 (the free GPU on Kaggle and Colab). Memory use
  at long inputs on a T4 is still unmeasured.
- PyTorch now supports Python 3.14, but the project is pinned to 3.12 to
  match what Kaggle and Colab run.
