# Financial Text Intelligence

Sentiment classification over financial news headlines and tweets.
Three classes: `0 = bearish`, `1 = bullish`, `2 = neutral`.

## Data

| File | Rows | Role |
|---|---|---|
| `data/raw/sent_train.csv` | 9,543 | training (split 85/15 internally) |
| `data/raw/sent_valid.csv` | 2,388 | final held-out test |

Downloaded **2026-11-30** (file timestamps on both CSVs).
Source: Twitter financial news sentiment dataset (Hugging Face).

### Dataset row-count discrepancy

The Hugging Face **dataset card** reports **9,938 train / 2,486 validation** rows.
The CSVs in this repo contain **9,543 / 2,388** — about 4% fewer in each split.
The Hugging Face **dataset viewer** shows ~9.54k / ~2.39k, which matches the files here,
so the card text appears to be out of date rather than the download being incomplete.

**All numbers in this project use the actual CSV counts (9,543 / 2,388).**
Anyone comparing against published results on this dataset should be aware the splits
may not be identical.

## Findings from data inspection

See [`notebooks/01_data_inspection.ipynb`](notebooks/01_data_inspection.ipynb).

- **No nulls, no duplicate texts, no train/validation overlap.** Unusually clean.
- **Class imbalance:** 64.7% neutral, 20.2% bullish, 15.1% bearish. Accuracy is therefore
  a misleading metric — macro F1 is the primary metric throughout.
- **18% of rows are truncated** mid-sentence where the source tweet hit the character
  limit. These are kept; the ending cannot be reconstructed. Flagged via `is_truncated`.
- **Encoding damage** in a small number of rows: HTML entities (`&trade;`, `&ndash;`),
  double-encoded UTF-8 (`ItaÃƒÂº` → `Itaú`), and 28 orphaned `U+009D` bytes that no
  tool can recover because the original character was destroyed upstream.
- **36 rows are under 15 characters** (`:)`, `F5`, bare tickers), all labelled neutral.
  These are kept — "neutral is a fallback label" is a plausible but unverified guess.

Note on text length: average length is similar across the three classes, which shows
only that there is no *large* difference in mean length. It does not prove length
carries no label information.

## Baselines

See [`notebooks/02_baseline_models.ipynb`](notebooks/02_baseline_models.ipynb) and
[`results/baseline_results.csv`](results/baseline_results.csv).

Evaluated on an internal stratified 15% split of the training data (`random_state=42`).
`sent_valid.csv` was **not** used for model selection and remains untouched.

| Experiment | Accuracy | Macro F1 |
|---|---|---|
| 1. DummyClassifier (most frequent) | 0.6473 | 0.2620 |
| 2. TF-IDF + Logistic Regression | 0.8003 | 0.6922 |
| 3. TF-IDF + Logistic Regression, balanced | 0.8031 | **0.7375** |
| 4. FinBERT, zero-shot | 0.6976 | 0.6433 |

Class weighting buys a large macro-F1 gain (+0.045) at essentially no cost in accuracy.

## FinBERT (zero-shot)

See [`notebooks/03_finbert_evaluation.ipynb`](notebooks/03_finbert_evaluation.ipynb).

Pretrained `ProsusAI/finbert`, no fine-tuning, scored on the same pinned 1,432 rows.

**It loses to the TF-IDF baseline: macro F1 0.6433 vs 0.7375 (−0.094).** It is worse on
all three classes by F1, and below even the unweighted logistic regression.

The reason is domain transfer, not model quality. FinBERT was fine-tuned on **Financial
PhraseBank** — professionally written analyst prose. This data is financial *tweets*:
tickers, hashtags, URLs, and 16% of these rows truncated mid-sentence. FinBERT reads
opinion into neutral market reporting, sending 250 of 927 truly-neutral rows to
bearish/bullish, which is what drags its precision down.

The cleaning is not the cause. Scoring the same rows on raw, uncleaned text gives macro
F1 0.6398 — slightly *worse*, not better (see notebook section 13).

Cost: 157 s to score 1,432 rows on CPU (110 ms/example) vs 2.3 s to *train* the logistic
regression from scratch.

## Reproducibility: the pinned internal split

[`results/internal_split.csv`](results/internal_split.csv) records which of the 9,543
training rows went to the internal training fold and which to internal validation:

| column | meaning |
|---|---|
| `source_row` | zero-based row position in `sent_train.csv` |
| `partition` | `train` (8,111) or `internal_validation` (1,432) |
| `label` | original sentiment label |

It is exported from the same `X_tr` / `X_va` objects that produced the baseline metrics,
not from a re-run of the split. Every later model must evaluate on exactly these 1,432
rows, or its score is not comparable to the baselines above:

```python
split = pd.read_csv("results/internal_split.csv")
va_rows = split.loc[split["partition"] == "internal_validation", "source_row"]
```

This exists because reproducing the split from `random_state=42` alone would silently
depend on `src/text_cleaning.py` never changing and on `train_test_split` staying stable
across scikit-learn versions. An explicit row list depends on neither.

## Model licensing

`ProsusAI/finbert` is released under **CC BY-NC-SA 4.0**, which prohibits commercial use.
It is used here as a **research benchmark only**. Its weights are not redistributed in
this repo and it must not be presented as cleared for commercial deployment. A
separately licensed model will be required for anything deployed.

## Layout

```
data/raw/      the two source CSVs, unmodified
notebooks/     01_data_inspection, 02_baseline_models
src/           text_cleaning.py — shared cleaning rules
results/       baseline_results.csv, confusion_matrices.png, internal_split.csv
```

## Setup

```powershell
.\.venv\Scripts\python.exe -m pip install pandas scikit-learn ftfy matplotlib seaborn ipykernel
```

`ipykernel` is required for VS Code to offer `.venv` as a notebook kernel.
