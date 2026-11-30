# Financial Market Intelligence — Dashboard

An interactive Streamlit dashboard over NVIDIA (NVDA) historical price data and
model-generated sentiment from analyst-rating headlines, March 2011 – June 2020.

This is the presentation layer only. It reads one pre-aggregated CSV. It does not
train, load or run any model.

---

## Quick start

```powershell
# from the project root
.\.venv\Scripts\python.exe -m pip install -r requirements-dashboard.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The app opens at <http://localhost:8501>.

`streamlit run app.py` also works if the virtual environment is activated.

Everything runs **offline** once the dependencies are installed and the CSV is
in place — there are no network calls at runtime.

---

## Required data

```
Financial-text-intelligence/
├── app.py
├── requirements-dashboard.txt
├── Artifacts/
│   └── nvda_daily_market_timeline_private.csv    <-- required
└── src/
    ├── dashboard_data.py
    └── dashboard_charts.py
```

If the CSV is missing, the dashboard shows the expected layout and the exact path
it looked in, rather than a traceback.

`Artifacts/` is **git-ignored**. The timeline derives from Yahoo Finance and a
third-party analyst-rating news dataset, both of which carry usage restrictions,
so it must not be committed or redistributed.

---

## The data

2,341 NYSE trading sessions, one row each.

| Figure | Value |
|---|---|
| Ticker | NVDA |
| Period | 2011-03-03 → 2020-06-19 |
| Price sessions | 2,341 |
| Headlines analysed | 3,124 |
| Sessions carrying news | 1,154 (49%) |
| Sessions without news | 1,187 |

Prices: Yahoo Finance via `yfinance`, `auto_adjust=True`.
Headlines: aligned to the **first NYSE session close at or after publication**.

```
mean_sentiment_score = mean P(bullish) − mean P(bearish)     range −1 … +1
```

### Two properties that are easy to misread

**Sessions without news have blank sentiment, not zero.** 1,187 of 2,341 sessions
carried no headline. Those rows hold `NaN` in every sentiment column and stay that
way end to end — no filling, no interpolation, no zero substitution. Zero is a real,
different value meaning bullish and bearish probability balanced out. Averages are
taken over news-carrying sessions only.

**Prices are split-adjusted to present-day terms.** `auto_adjust=True` applies
NVIDIA's later stock splits retroactively, so the June 2020 adjusted close reads
about $9.21 rather than the ~$368 quoted at the time. The figures are internally
consistent and correct for return calculations; they are not nominal historical
quotes. The dashboard labels the axis accordingly rather than rescaling the data.

---

## Features

The header, metadata row and KPI cards stay fixed at the top. Everything else sits in
five tabs, so no section is more than one click away:

| Tab | Contents |
|---|---|
| Price & sentiment | Adjusted close against daily mean sentiment |
| Sentiment mix | Overall donut split and composition over time |
| Headline activity | Headlines per session plus the busiest sessions |
| Daily data | Searchable, sortable table with gated CSV export |
| Method | Model progression, training config, limitations |

**KPI cards** — headlines analysed, trading sessions, sessions with headlines (plus
coverage %), and mean sentiment. All computed from the filtered data; none hardcoded.

**Price and sentiment** — adjusted close against daily mean sentiment, with a
built-in range slider, 6M/1Y/3Y/5Y/All selector, zoom and unified hover. Two layouts:

- *Dual axis* (default) — both series on one plot, price left, sentiment right.
- *Stacked panels* — shared x-axis, separate panels.

The stacked option exists because two y-axes on one plot can imply a relationship
that the choice of scales alone creates. Same data; the second view just declines
to suggest a correlation the project does not claim.

Sentiment is drawn as **unconnected markers**, never a line. A line would stroke
sentiment across days on which nothing was published.

**Sentiment distribution** — donut of bullish / bearish / neutral headline counts
with percentages, plus the same figures as a table.

**Daily headline activity** — headlines per session as bars with a 30-session
rolling average, to surface unusually busy periods.

**Composition over time** — stacked class shares above mean sentiment per session, news
sessions only. Stacking ~1,150 irregular daily points is unreadable, so ranges with more
than 180 news sessions average the share panel by month; the panel title always states
which level is shown, and the score panel below stays daily.

**Data table** — sortable, searchable daily timeline: date, adjusted close, daily
return, headline counts by class, mean sentiment. CSV export is gated behind an
explicit acknowledgement of the usage restrictions and is off by default.

**Methodology** — collapsible sections covering the model progression and the
limitations.

### Filters

Date range, minimum headlines per session, price-axis scale, chart layout, and a
reset button. Every KPI, chart and table recomputes from the same filtered frame,
so the whole page stays consistent.

---

## Model behind the sentiment

| Stage | Approach | Macro-F1 |
|---|---|---|
| Baseline | TF-IDF + Logistic Regression (balanced) | 0.7375 |
| Benchmark | Pretrained FinBERT, zero-shot | 0.6433 |
| **Final** | **Fine-tuned DistilRoBERTa** | **0.8456** |

Final model: `distilbert/distilroberta-base`, PyTorch, 3 epochs, lr 2e-5,
batch size 16, max length 96, trained on 8,025 examples.

| Evaluation | Accuracy | Macro-F1 |
|---|---|---|
| Internal validation (1,432) | 86.17% | 0.8279 |
| Final held-out test (2,388) | 87.44% | 0.8456 |
| Decontaminated final test | 87.35% | 0.8444 |

Pretrained FinBERT scored *below* the classical TF-IDF baseline, which is why it was
benchmarked and then rejected rather than deployed.

---

## Limitations

**The evaluation domain is not the dashboard domain.** Those accuracy figures were
measured on labelled **financial tweets**. The headlines scored in this dashboard are
**analyst-rating headlines** — a different source with different phrasing. The metrics
above are *not* the accuracy of the sentiment displayed here, and no labelled ground
truth exists for this headline set, so its true accuracy is unmeasured.

- Sentiment is model-generated and not human-verified.
- The data ends June 2020. It is historical and descriptive, never live.
- No correlation, regression or lead-lag relationship is computed between sentiment
  and returns. Showing two series on one timeline is not a causal claim.
- This is not a trading tool. No forecasts, no signals, no financial advice.
- Coverage is uneven: only 49% of sessions carried any headline.
- Raw headlines are deliberately excluded from the repository.

---

## Project layout

```
app.py                      Streamlit entry point — layout and sections
src/dashboard_data.py       loading, validation, filtering, KPI computation
src/dashboard_charts.py     Plotly builders and the shared dark theme
requirements-dashboard.txt  dashboard-only dependencies
```

`src/text_cleaning.py` and the `notebooks/` are from the modelling pipeline and are
untouched by the dashboard.

### Design notes

The sentiment palette (`#35d19b` bullish, `#f2545b` bearish, `#93a1b0` neutral) was
checked against the `#0f1621` surface for colour-vision separation — worst adjacent
pair is deuteranopia ΔE 10.8 against a target of ≥8, all three above 3:1 contrast.
Red/green is the classic deuteranopia risk, so every chart using these also carries
a legend or text label; colour is never the only cue.

---

## Troubleshooting

**`Timeline file not found`** — put `nvda_daily_market_timeline_private.csv` in
`Artifacts/` at the project root. Both `Artifacts/` and `artifacts/` are checked.

**`ModuleNotFoundError: streamlit`** — install into the venv explicitly:
`.\.venv\Scripts\python.exe -m pip install -r requirements-dashboard.txt`

**Port 8501 already in use** — `.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8502`

**Stale data after replacing the CSV** — press `C` in the browser to clear the
Streamlit cache, or restart the app.
