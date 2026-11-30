# Source data

The CSVs this project trains on are **not committed**. They contain roughly 12,000
raw tweet texts, and redistributing tweet content in bulk is a separate matter from
using it for research.

Two files are expected here:

| File | Rows |
|---|---|
| `sent_train.csv` | 9,543 |
| `sent_valid.csv` | 2,388 |

Both have two columns: `text` and `label`, where `0 = bearish`, `1 = bullish`,
`2 = neutral`.

## Where to get them

The Twitter financial news sentiment dataset, available on Hugging Face:

```python
from datasets import load_dataset

ds = load_dataset("zeroshot/twitter-financial-news-sentiment")
ds["train"].to_csv("data/raw/sent_train.csv", index=False)
ds["validation"].to_csv("data/raw/sent_valid.csv", index=False)
```

## A note on row counts

The dataset card reports 9,938 train / 2,486 validation rows. The files used for this
project contain 9,543 / 2,388 — about 4% fewer. The Hugging Face dataset viewer shows
~9.54k / ~2.39k, matching the files used here, so the card text appears to be out of
date rather than the download being incomplete.

All figures throughout this project use the actual counts (9,543 / 2,388). If your
download differs, the notebook results will not match exactly.

Downloaded 2026-11-30.
