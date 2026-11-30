# Financial Text Intelligence

A sentiment classifier for financial text, and a Streamlit dashboard that puts
model-generated sentiment next to NVIDIA's price history.

Three classes: `0 = bearish`, `1 = bullish`, `2 = neutral`.

![Confusion matrices](results/confusion_matrices.png)

## The short version

I built up from a dumb baseline rather than starting with a transformer, which turned
out to be the right call. Off-the-shelf FinBERT, the obvious "finance BERT" choice,
scored *worse* than TF-IDF with logistic regression. Fine-tuning on in-domain text is
what actually moved the number.

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Always predict neutral | 64.73% | 0.2620 |
| TF-IDF + LogisticRegression | 80.03% | 0.6922 |
| TF-IDF + LR, balanced weights | 80.31% | 0.7375 |
| FinBERT, zero-shot | 69.76% | 0.6433 |
| Fine-tuned DistilRoBERTa | 87.44% | 0.8456 |

All scored on the same 1,432 held-out rows. Macro-F1 is the metric that matters here,
not accuracy: 65% of the data is neutral, so predicting "neutral" forever already gets
you 64.73%.

## The dashboard

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dashboard.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

NVDA price against daily sentiment, March 2011 to June 2020. 3,124 headlines across
2,341 trading sessions. Five tabs, date filtering, and a methodology section that is
honest about what the numbers do and don't mean.

Setup and caveats are in [README_dashboard.md](README_dashboard.md).

It needs `Artifacts/nvda_daily_market_timeline_private.csv`, which isn't in this repo
(see Data below).

## Notebooks

| | |
|---|---|
| [01_data_inspection](notebooks/01_data_inspection.ipynb) | What's actually in the data |
| [02_baseline_models](notebooks/02_baseline_models.ipynb) | Dummy, TF-IDF + LR, class weighting |
| [03_finbert_evaluation](notebooks/03_finbert_evaluation.ipynb) | Zero-shot FinBERT benchmark |

## What the data looks like

Cleaner than I expected. No nulls, no duplicate texts, and no overlap between train and
validation, which almost never happens.

The problems are all in the text itself, and none of them show up in a null count:

- **65% neutral.** The imbalance drives every decision downstream.
- **18% of rows are cut off mid-sentence**, where the source tweet hit the character
  limit. I kept them. You can't reconstruct the ending, and dropping a fifth of the
  data to tidy it up is worse than keeping it.
- **Encoding damage** in a handful of rows: HTML entities like `&trade;`, double-encoded
  UTF-8 (`ItaÃƒÂº` should be `Itaú`), and 28 orphaned `U+009D` bytes. `ftfy` fixes most
  of it. It can't fix the orphaned bytes, because the original character was destroyed
  upstream and there's nothing left to decode.
- **36 rows under 15 characters** (`:)`, `F5`, bare tickers), all labelled neutral.
  Looks like neutral is a fallback label for anything unclassifiable, though I never
  verified that.

Reading 10 examples per class is what surfaced most of this. The summary statistics all
came back clean.

## Why FinBERT lost

This was the interesting result. `ProsusAI/finbert` was fine-tuned on Financial
PhraseBank, which is professionally written analyst prose. This dataset is tweets:
tickers, hashtags, URLs, half of them truncated.

So it over-reads sentiment into routine reporting. It sent 250 of 927 genuinely neutral
rows to bearish or bullish, which wrecks its precision. The logistic regression sent 122.

I checked whether my preprocessing was handicapping it, since FinBERT never saw the
tokens `URL` or `USER` during training. Scoring the raw uncleaned text gives macro-F1
0.6398, marginally *worse*. So the gap is domain mismatch, not cleaning.

Cost, for perspective: 157 seconds to score 1,432 rows on CPU, against 2.3 seconds to
*train* the logistic regression from scratch.

## The pinned split

[`results/internal_split.csv`](results/internal_split.csv) lists which of the 9,543
training rows went to the internal training fold and which to validation.

```python
split = pd.read_csv("results/internal_split.csv")
va_rows = split.loc[split["partition"] == "internal_validation", "source_row"]
```

Every model has to score those exact 1,432 rows or the comparison above is meaningless.
Reproducing the split from `random_state=42` would work, but it quietly depends on
`src/text_cleaning.py` never changing and on scikit-learn's `train_test_split` staying
stable across versions. An explicit list of row IDs depends on neither.

## Data

Neither dataset is committed. See [data/raw/README.md](data/raw/README.md) for how to
fetch the sentiment corpus.

The training data is the Twitter financial news sentiment dataset from Hugging Face.
One gotcha: the dataset card says 9,938 train / 2,486 validation, but the files are
9,543 / 2,388, about 4% fewer. The HF dataset viewer agrees with the files, so the card
text is just stale. Every number in this project uses the real counts.

The dashboard's NVDA timeline and the DistilRoBERTa weights live in `Artifacts/`, which
is gitignored. It's derived from Yahoo Finance and a third-party analyst-rating news
dataset, both with usage restrictions.

## Licensing, briefly

`ProsusAI/finbert` is CC BY-NC-SA 4.0, so non-commercial. I used it as a research
benchmark and its weights aren't redistributed here. Anything deployed would need a
differently licensed model.

The price and news sources have their own restrictions, which is why the raw data
isn't in this repo.

## Layout

```
app.py                      Streamlit dashboard
src/
  text_cleaning.py          shared cleaning rules, used by notebooks and app
  dashboard_data.py         loading, validation, filtering
  dashboard_charts.py       Plotly builders and theme
notebooks/                  01 inspection, 02 baselines, 03 FinBERT
results/                    metrics, confusion matrices, the pinned split
data/raw/                   source CSVs go here (not committed)
Artifacts/                  timeline + model weights (not committed)
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dashboard.txt
```

For the notebooks you'll also want:

```powershell
.\.venv\Scripts\python.exe -m pip install scikit-learn ftfy matplotlib seaborn ipykernel
```

`ipykernel` is the one people forget. Without it VS Code won't offer `.venv` as a
notebook kernel at all.
