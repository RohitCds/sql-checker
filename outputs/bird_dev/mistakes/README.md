# What is wrong with the wrong queries

Every one of the 219 test queries judged wrong (its output differs from
BIRD's reference answer) is tagged by kind of mistake. Built by
`scripts/make_mistake_cases.py` (cases.jsonl: query, output, reference,
reference output) and scored by `scripts/score_mistakes.py`.

**Who tagged them.** Claude tagged all 219 in a first pass (`tagger:
"claude (first pass)"`), comparing each query with the reference and both
outputs. No second person has checked them yet; review_sample.md holds a
random 30-case sample for anyone who wants to. Read the
tags as one careful reader's judgement, not ground truth.

## Fields (tags.jsonl, one line per query)

- `item_id`: writer and BIRD question id, e.g. `gemma3_12b-1472`
- `tag`: the main mistake, one of the kinds below
- `also`: further mistakes in the same query, if any
- `defensible`: true when a careful person could accept the query as
  answering the question, even though its output differs from the
  reference (extra or differently named columns, an ambiguous question,
  a questionable reference). BIRD's scoring still counts these as wrong,
  and so does this project's main analysis; this flag shows how much of
  "wrong" is really disagreement with the reference.
- `note`: one line saying what is wrong

## Kinds of mistake

| tag | meaning | example |
|---|---|---|
| `schema_error` | fails to run: a column or table that does not exist where the query looks for it | `attribute_name` taken from `hero_attribute` instead of `attribute` |
| `syntax_error` | fails to run: invalid SQL or a function SQLite lacks | `'Women\'s Soccer'`; `MULTIPLY(...)` copied from a hint |
| `wrong_literal` | a value spelled or formatted differently from the stored one | `'discount'` for `'Discount'`; `'9/9/2019'` for `'2019-09-09'` |
| `filter_missing` | a condition the question needs is left out | no `Segment = 'LAM'` |
| `filter_wrong` | a condition that is wrong or should not be there | `position = 'Student_Club'` |
| `wrong_source` | the right idea taken from the wrong table or column | transaction `Amount` instead of monthly `Consumption` |
| `join` | joins on the wrong keys, or a join that multiplies or drops rows | joining transactions, then counting customers |
| `aggregation` | the wrong level or kind of aggregation | the biggest single month instead of each customer's yearly total |
| `calculation` | arithmetic or expression errors | integer division (2 instead of 2.73); wrong substring position |
| `ordering_limit` | sort order, LIMIT or ties | LIMIT 1 when several rows tie |
| `output_shape` | the right answer in a different shape: extra, missing or reordered columns, names instead of ids | the right month plus an extra total column |
| `reference_issue` | the query is a sound reading; the reference is questionable or the question ambiguous | groups by hero where the reference merges heroes who share a name |

`output_shape` and `reference_issue` are almost always defensible; the
others almost never are.

## Misleading hints

Several queries copy a BIRD hint that does not match the data (the hint
says `'stealth'`, the database stores `'Stealth'`) or that defines a term
backwards. Their notes say "misleading hint". They are still wrong
queries, but the mistake was invited.
