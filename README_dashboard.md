# Dashboard

NVDA price against model-generated headline sentiment, March 2011 to June 2020.

This is the front end only. It reads one pre-aggregated CSV and renders it. No model
gets loaded, nothing is predicted at runtime, and there are no network calls.

## Running it

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dashboard.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Opens at <http://localhost:8501>.

Use the venv's python explicitly. If you have a system-wide Streamlit, a bare
`streamlit run app.py` will pick that one up instead and you'll be on different
package versions than the ones pinned here.

## The data it needs

```
Financial-text-intelligence/
├── app.py
├── Artifacts/
│   └── nvda_daily_market_timeline_private.csv    <-- required
└── src/
```

`Artifacts/` is gitignored. The timeline comes from Yahoo Finance prices and a
third-party analyst-rating news dataset, both with usage restrictions, so it doesn't
go in the repo. If the file is missing the app tells you where it looked instead of
dumping a traceback.

One row per NYSE trading session, 2,341 of them:

| | |
|---|---|
| Period | 2011-03-03 to 2020-06-19 |
| Headlines | 3,124 |
| Sessions with news | 1,154 (49%) |
| Sessions without | 1,187 |

```
mean_sentiment_score = mean P(bullish) − mean P(bearish)      range −1 to +1
```

## Two things that trip people up

**Blank sentiment isn't zero.** Nearly half the sessions carried no headline. Those
rows are `NaN` all the way through, and nothing fills or interpolates them. Zero is a
real value meaning bullish and bearish cancelled out, which is a completely different
statement from "nobody wrote anything that day". Averages skip the blank sessions
rather than counting them as neutral.

**The prices look wrong, and they're right.** `auto_adjust=True` applies NVIDIA's later
splits retroactively, so the June 2020 close reads about $9.21 instead of the ~$368 it
actually traded at. Internally consistent and correct for computing returns, just not
the nominal price of the day. I labelled the axis rather than rescaling, since
multiplying by 40 would change what the data means.

## What's in it

Header, metadata and KPI cards stay pinned at the top. Everything else is tabbed:

| Tab | What's there |
|---|---|
| Price & sentiment | Adjusted close against daily mean sentiment |
| Sentiment mix | Overall donut split, composition over time |
| Headline activity | Headlines per session, plus the busiest ones |
| Daily data | Searchable sortable table, CSV export behind a consent checkbox |
| Method | Model progression, training config, limitations |

Sidebar filters (date range, minimum headlines, chart layout, log axis, reset) drive
every tab at once. KPIs are computed from the filtered frame, never hardcoded.

A few decisions worth explaining:

- **Sentiment is drawn as dots, not a line.** Connecting them would stroke sentiment
  across days when nothing was published.
- **The price chart has a stacked-panel alternative.** The spec asked for dual axes and
  that's the default, but two y-scales on one plot can manufacture an apparent
  relationship purely through the choice of scales, and this project claims no such
  relationship. Same data, both ways.
- **The composition chart averages by month over long ranges.** Stacking 1,150 irregular
  daily points is visual noise. The panel title always says which level you're looking
  at, and the score panel underneath stays daily.
- **Export is gated.** You have to tick a box acknowledging the usage restrictions
  before the download button appears.

## The model behind it

| Stage | Approach | Macro-F1 |
|---|---|---|
| Baseline | TF-IDF + LogisticRegression, balanced | 0.7375 |
| Benchmark | FinBERT, zero-shot | 0.6433 |
| Selected | Fine-tuned DistilRoBERTa | 0.8456 |

`distilbert/distilroberta-base`, PyTorch, 3 epochs, lr 2e-5, batch 16, max length 96,
trained on 8,025 examples.

| Set | Accuracy | Macro-F1 |
|---|---|---|
| Internal validation (1,432) | 86.17% | 0.8279 |
| Final held-out test (2,388) | 87.44% | 0.8456 |
| Decontaminated test | 87.35% | 0.8444 |

## Limitations

**Those scores were not measured on this data.** They come from labelled financial
*tweets*. The headlines scored in the dashboard are *analyst-rating headlines* from a
different source with different phrasing. There's no labelled ground truth for the
headline set, so how accurate the sentiment on screen really is remains unmeasured.
Don't quote 87.44% as the dashboard's accuracy.

Beyond that:

- Every sentiment value is model output. Nobody checked them by hand.
- Data stops in June 2020. Historical and descriptive, not live.
- No correlation or lead-lag is computed between sentiment and price. Two series on a
  shared timeline is not evidence that one explains the other.
- Not a trading tool. No forecasts, no signals, no advice.
- About half of all sessions carried no headline at all.
- FinBERT's weights are CC BY-NC-SA 4.0, non-commercial. Raw headlines aren't in this
  repo, and both data sources carry usage restrictions.

## Code

```
app.py                      layout and sections
src/dashboard_data.py       loading, validation, filtering, KPIs
src/dashboard_charts.py     Plotly builders and the shared theme
.streamlit/config.toml      dark theme tokens
```

Theme colours live in `config.toml` rather than injected CSS, because Streamlit's own
widgets read theme tokens from there. CSS only covers what config can't reach.

The sentiment palette (`#35d19b` bullish, `#f2545b` bearish, `#93a1b0` neutral) was
checked against the `#0f1621` background for colour-vision separation: worst adjacent
pair is deuteranopia ΔE 10.8 against a target of 8, all three above 3:1 contrast.
Red/green is the classic deuteranopia trap, so every chart using them also carries a
legend or label. Colour is never the only cue.

## When it breaks

**`Timeline file not found`** — drop the CSV in `Artifacts/`. Both `Artifacts/` and
`artifacts/` are checked.

**`ModuleNotFoundError: streamlit`** — install into the venv:
`.\.venv\Scripts\python.exe -m pip install -r requirements-dashboard.txt`

**Port 8501 busy** — something else is already on it, often an earlier run that didn't
shut down. Either kill it or use `--server.port 8502`.

**Edited `src/` and nothing changed** — Streamlit's file watcher doesn't reliably reload
imported modules. Restart the server.

**Stale data after swapping the CSV** — press `C` in the browser to clear the cache.
