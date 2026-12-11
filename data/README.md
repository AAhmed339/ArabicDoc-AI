# Data

## Evaluation data (`data/eval/`, downloaded by `scripts/prepare_eval_data.py`, not committed)

| File | Source | Licence | Rows | Used for |
|---|---|---|---|---|
| `arcd_val.parquet` | ARCD validation (hsseinmz/arcd), Arabic Wikipedia | MIT | 702 questions, 234 paragraphs | Arabic retrieval, answers, abstention (answerable) |
| `arcd_train.parquet` | ARCD train | MIT | 693 questions | Tuning the fusion weight; out-of-corpus questions for abstention |
| `squad_val.parquet` | SQuAD v1.1 validation (rajpurkar/squad) | CC BY-SA 4.0 | 10,570 questions, 2,067 paragraphs | English retrieval, answers, abstention |
| `sanad_sample.parquet` | SANAD test split (khalidalt/SANAD), stratified 200 per class | CC BY 4.0 | 1,400 articles | Topic classification |

### Data dictionary

ARCD / SQuAD: `id` (str), `title` (Wikipedia article), `context` (paragraph), `question` (str),
`answers` (`{"text": [...], "answer_start": [...]}`, character offsets into `context`).

SANAD sample: `article` (Arabic news text), `category` (Culture, Finance, Medical, Politics, Religion, Sports, Tech).

### Quality checks applied
- ARCD train and validation share 9 article titles and 5 paragraphs. Out-of-corpus questions for the
  abstention test only use train titles that are **absent** from the validation corpus.
- SANAD: articles shorter than 200 characters and exact duplicates removed before sampling; classes balanced.
- Answer matching normalises Arabic letters, case and punctuation before comparing spans.

## Safety evaluation (`data/safety_eval/`, committed)
Synthetic attack sentences and hard negatives written for this project; see that folder's README.

## Samples (`data/samples/`, committed)
Demo documents built from the public text above; see `data/samples/README.md`.

No employer, customer or personal data is used anywhere in this repository.
