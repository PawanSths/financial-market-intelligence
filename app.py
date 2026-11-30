"""Financial Market Intelligence dashboard.

Renders the pre-aggregated NVDA daily timeline. No model is loaded here; the
sentiment values were computed offline and stored in the CSV.

    streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import dashboard_charts as charts  # type: ignore[import-not-found]  # noqa: E402
from dashboard_data import (  # type: ignore[import-not-found]  # noqa: E402
    TimelineError,
    TimelineSummary,
    date_bounds,
    default_timeline_path,
    filter_timeline,
    load_timeline,
    summarise,
    table_view,
)

TICKER = "NVDA"
COMPANY = "NVIDIA Corporation"

st.set_page_config(
    page_title="Financial Market Intelligence",
    page_icon="chart_with_upwards_trend",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------------------------------
# Styling
#
# The palette lives in .streamlit/config.toml — Streamlit's own widgets read
# theme tokens from there. Only what config cannot reach is styled here.
# --------------------------------------------------------------------------

st.markdown(
    f"""
    <style>
      .block-container {{ padding-top: 1.8rem; max-width: 1500px; }}

      /* Header ------------------------------------------------------- */
      .fmi-head {{
        display: flex; align-items: baseline; gap: 0.85rem; flex-wrap: wrap;
        margin-bottom: 0.15rem;
      }}
      .fmi-head h1 {{
        font-size: 1.95rem; font-weight: 650; letter-spacing: -0.02em;
        margin: 0; color: {charts.INK};
      }}
      .fmi-ticker {{
        font-family: ui-monospace, "SF Mono", Menlo, monospace;
        font-size: 0.82rem; font-weight: 600; letter-spacing: 0.04em;
        color: {charts.PRICE};
        border: 1px solid {charts.PRICE}44; background: {charts.PRICE}14;
        border-radius: 5px; padding: 0.2rem 0.5rem;
      }}
      .fmi-sub {{
        color: {charts.INK_MUTED}; font-size: 0.95rem; margin: 0 0 1.1rem 0;
      }}

      .fmi-meta {{
        display: flex; flex-wrap: wrap; gap: 1.5rem;
        padding: 0 0 1.3rem 0; margin-bottom: 0.4rem;
        border-bottom: 1px solid {charts.GRID};
      }}
      .fmi-meta div span {{
        display: block; font-size: 0.68rem; text-transform: uppercase;
        letter-spacing: 0.07em; color: {charts.INK_MUTED}; margin-bottom: 0.2rem;
      }}
      .fmi-meta div b {{ font-size: 0.88rem; font-weight: 600; color: {charts.INK}; }}

      /* KPI cards ---------------------------------------------------- */
      div[data-testid="stMetric"] {{
        background: {charts.PANEL}; border: 1px solid {charts.GRID};
        border-radius: 10px; padding: 0.9rem 1.05rem;
      }}
      div[data-testid="stMetricLabel"] p {{
        font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;
        color: {charts.INK_MUTED};
      }}
      div[data-testid="stMetricValue"] {{
        font-size: 1.72rem; font-weight: 600; letter-spacing: -0.01em;
      }}

      /* Tabs --------------------------------------------------------- */
      div[data-baseweb="tab-list"] {{ gap: 1.6rem; border-bottom: 1px solid {charts.GRID}; }}
      button[data-baseweb="tab"] {{ font-size: 0.93rem; padding: 0.55rem 0.1rem; }}

      /* Misc --------------------------------------------------------- */
      .fmi-note {{
        color: {charts.INK_MUTED}; font-size: 0.82rem; line-height: 1.5;
        margin: 0.1rem 0 0.9rem 0;
      }}
      h5 {{ color: {charts.INK}; font-size: 0.95rem; font-weight: 600; }}
      section[data-testid="stSidebar"] {{ border-right: 1px solid {charts.GRID}; }}
      div[data-testid="stDataFrame"] {{ border: 1px solid {charts.GRID}; border-radius: 8px; }}
      [data-testid="stExpander"] {{ border: 1px solid {charts.GRID}; border-radius: 8px; }}
    </style>
    """,
    unsafe_allow_html=True,
)


def note(text: str) -> None:
    st.markdown(f'<div class="fmi-note">{text}</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------


@st.cache_data(show_spinner="Loading market timeline…")
def get_timeline(path_str: str) -> pd.DataFrame:
    """Cached loader, keyed on the path string so Streamlit can hash it."""
    return load_timeline(Path(path_str))


timeline_path = default_timeline_path(PROJECT_ROOT)

try:
    timeline = get_timeline(str(timeline_path))
except TimelineError as exc:
    st.title("Financial Market Intelligence")
    st.error(str(exc))
    st.info(
        "Expected layout:\n\n"
        "```\n"
        "Financial-text-intelligence/\n"
        "├── app.py\n"
        "├── Artifacts/\n"
        "│   └── nvda_daily_market_timeline_private.csv   <-- required\n"
        "└── src/\n"
        "```"
    )
    st.stop()


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------

min_date, max_date = date_bounds(timeline)

with st.sidebar:
    st.header("Filters")

    if st.button("Reset", width="stretch"):
        for key in ("date_range", "min_headlines", "log_price", "chart_layout"):
            st.session_state.pop(key, None)
        st.rerun()

    st.markdown("**Date range**")
    date_range = st.date_input(
        "Session date range",
        value=st.session_state.get("date_range", (min_date, max_date)),
        min_value=min_date,
        max_value=max_date,
        key="date_range",
        label_visibility="collapsed",
    )

    # Mid-selection the widget returns a single date rather than a pair.
    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start_date, end_date = date_range
    else:
        start_date, end_date = min_date, max_date

    min_headlines = st.slider(
        "Minimum headlines per session",
        min_value=0,
        max_value=int(timeline["headline_count"].max()),
        value=st.session_state.get("min_headlines", 0),
        key="min_headlines",
        help="0 keeps every session. Raise it to isolate heavy news days.",
    )

    st.divider()
    st.markdown("**Price chart**")

    chart_layout = st.radio(
        "Layout",
        options=["Dual axis", "Stacked panels"],
        key="chart_layout",
        help="Stacked panels separate the two series over a shared timeline.",
    )
    log_price = st.toggle(
        "Log price axis",
        value=st.session_state.get("log_price", False),
        key="log_price",
        help="The price grows roughly 35x across this period.",
    )

    st.divider()
    st.caption(
        f"{len(timeline):,} sessions · {min_date:%b %Y} – {max_date:%b %Y}  \n"
        "Aggregated timeline CSV"
    )


filtered = filter_timeline(timeline, start_date, end_date, min_headlines)
stats: TimelineSummary = summarise(filtered)


# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------

st.markdown(
    f"""
    <div class="fmi-head">
      <h1>Financial Market Intelligence</h1>
      <span class="fmi-ticker">{TICKER}</span>
    </div>
    <div class="fmi-sub">AI-powered financial sentiment analysis and historical
    market visualization.</div>
    <div class="fmi-meta">
      <div><span>Company</span><b>{COMPANY}</b></div>
      <div><span>Ticker</span><b>{TICKER}</b></div>
      <div><span>Period</span><b>{min_date:%B %Y} – {max_date:%B %Y}</b></div>
      <div><span>Data type</span><b>Historical analyst-rating headlines</b></div>
      <div><span>Sentiment</span><b>Model-generated</b></div>
    </div>
    """,
    unsafe_allow_html=True,
)

if filtered.empty:
    st.warning(
        "No sessions match these filters. Widen the date range or lower the "
        "minimum headline count."
    )
    st.stop()


# --------------------------------------------------------------------------
# KPIs
# --------------------------------------------------------------------------

st.write("")
k1, k2, k3, k4 = st.columns(4)

k1.metric("Headlines analysed", f"{stats.total_headlines:,}")
k2.metric("Trading sessions", f"{stats.trading_sessions:,}")
k3.metric(
    "Sessions with news",
    f"{stats.sessions_with_news:,}",
    delta=f"{stats.news_coverage_pct:.0f}% of sessions",
    delta_color="off",
)
k4.metric(
    "Average sentiment",
    f"{stats.mean_sentiment:+.3f}" if stats.mean_sentiment is not None else "n/a",
    delta="news sessions only",
    delta_color="off",
)

quiet = stats.trading_sessions - stats.sessions_with_news
note(
    f"Average taken across the {stats.sessions_with_news:,} sessions carrying news. "
    f"The remaining {quiet:,} hold no sentiment observation and are excluded, not "
    "counted as zero."
)


# --------------------------------------------------------------------------
# Tabs
# --------------------------------------------------------------------------

tab_price, tab_mix, tab_activity, tab_data, tab_about = st.tabs(
    ["Price & sentiment", "Sentiment mix", "Headline activity", "Daily data", "Method"]
)


with tab_price:
    note(
        "Prices are split-adjusted (<code>auto_adjust=True</code>) and sit below the "
        "nominal quotes of the time. Sentiment is plotted as discrete markers; a "
        "connected line would imply values on days with no headlines."
    )

    if chart_layout == "Stacked panels":
        price_fig = charts.price_sentiment_stacked(filtered, log_price=log_price)
    else:
        price_fig = charts.price_sentiment_dual_axis(filtered, log_price=log_price)

    st.plotly_chart(price_fig, width="stretch")
    st.caption("Drag to zoom · range buttons and slider to pan · double-click to reset.")


with tab_mix:
    left, right = st.columns([0.38, 0.62], gap="large")

    with left:
        st.markdown("##### Overall split")
        st.plotly_chart(
            charts.sentiment_distribution_donut(
                bullish=stats.bullish_headlines,
                bearish=stats.bearish_headlines,
                neutral=stats.neutral_headlines,
            ),
            width="stretch",
        )

        total_classified = (
            stats.bullish_headlines + stats.bearish_headlines + stats.neutral_headlines
        )
        if total_classified:
            breakdown = pd.DataFrame(
                {
                    "Class": ["Bullish", "Bearish", "Neutral"],
                    "Headlines": [
                        stats.bullish_headlines,
                        stats.bearish_headlines,
                        stats.neutral_headlines,
                    ],
                }
            )
            breakdown["Share"] = (
                breakdown["Headlines"] / total_classified * 100
            ).map("{:.1f}%".format)
            st.dataframe(breakdown, hide_index=True, width="stretch")

    with right:
        st.markdown("##### Composition over time")
        note(
            "News sessions only; a session without headlines has no split to show. "
            "Over long ranges the share panel averages by month for legibility — the "
            "panel title states which. The score panel below stays daily."
        )
        st.plotly_chart(charts.sentiment_breakdown(filtered), width="stretch")


with tab_activity:
    note(
        "Headlines per trading session. The white line is a 30-session average, which "
        "reads more clearly than the daily bars."
    )
    st.plotly_chart(charts.headline_activity(filtered), width="stretch")

    busiest = filtered.nlargest(5, "headline_count")[
        ["session_date", "headline_count", "mean_sentiment_score", "Close"]
    ].copy()
    busiest["session_date"] = busiest["session_date"].dt.date

    st.markdown("##### Busiest sessions in range")
    st.dataframe(
        busiest.rename(
            columns={
                "session_date": "Date",
                "headline_count": "Headlines",
                "mean_sentiment_score": "Mean sentiment",
                "Close": "Adj close (USD)",
            }
        ),
        hide_index=True,
        width="stretch",
        column_config={
            "Adj close (USD)": st.column_config.NumberColumn(format="$%.2f"),
            "Mean sentiment": st.column_config.NumberColumn(format="%+.3f"),
        },
    )


with tab_data:
    note("Click a column header to sort. Blank sentiment means no headlines that day.")

    table = table_view(filtered)

    search = st.text_input(
        "Search the table",
        placeholder="Filter rows, e.g. 2018-05",
        label_visibility="collapsed",
    )
    if search:
        text = table.astype(str).apply(lambda row: " ".join(row), axis=1)
        table = table[text.str.contains(search, case=False, na=False, regex=False)]
        st.caption(f"{len(table):,} matching sessions")

    st.dataframe(
        table,
        width="stretch",
        hide_index=True,
        height=430,
        column_config={
            "Adj Close (USD)": st.column_config.NumberColumn(format="$%.2f"),
            "Daily Return (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Mean Sentiment": st.column_config.NumberColumn(format="%+.3f"),
        },
    )

    st.warning(
        "**Export restrictions.** Built from Yahoo Finance prices and a third-party "
        "analyst-rating news dataset, both carrying usage restrictions. Personal "
        "research use only — check the terms of both sources before republishing or "
        "using commercially."
    )

    acknowledged = st.checkbox("I understand and will not redistribute this data.")

    if acknowledged:
        st.download_button(
            "Download CSV",
            data=table.to_csv(index=False).encode("utf-8"),
            file_name=f"{TICKER.lower()}_timeline_{stats.start_date}_{stats.end_date}.csv",
            mime="text/csv",
        )
    else:
        st.caption("Tick the box to enable the download.")


with tab_about:
    st.markdown("##### Model selection")
    st.markdown(
        """
| Stage | Approach | Macro-F1 |
|---|---|---|
| Baseline | TF-IDF + Logistic Regression (balanced class weights) | 0.7375 |
| Benchmark | Pretrained FinBERT (`ProsusAI/finbert`), zero-shot | 0.6433 |
| **Selected** | **Fine-tuned DistilRoBERTa** | **0.8456** |

Off-the-shelf FinBERT scored below the TF-IDF baseline and was set aside.
Fine-tuning on in-domain text produced the gain.
        """
    )

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("**Training configuration**")
        st.markdown(
            """
| | |
|---|---|
| Model | `distilbert/distilroberta-base` |
| Framework | PyTorch |
| Training examples | 8,025 |
| Internal validation | 1,432 |
| Final test | 2,388 |
| Epochs | 3 |
| Learning rate | 2e-5 |
| Batch size | 16 |
| Max sequence length | 96 |
            """
        )

    with col_b:
        st.markdown("**Evaluation**")
        st.markdown(
            """
| Set | Accuracy | Macro-F1 |
|---|---|---|
| Internal validation | 86.17% | 0.8279 |
| Final held-out test | 87.44% | 0.8456 |
| Decontaminated test | 87.35% | 0.8444 |

Classes: bearish, bullish, neutral.
            """
        )

    with st.expander("Scoring and alignment"):
        st.markdown(
            """
Each headline receives three class probabilities. A session's score is:

    mean_sentiment_score = mean P(bullish) − mean P(bearish)

averaged over the headlines assigned to that session. Range −1 to +1.

A score of **0** means bullish and bearish probability cancelled out. That differs
from *no news*: a session without headlines carries no score and stays blank
throughout the dashboard.

Headlines are assigned to the first NYSE session closing at or after publication,
so after-hours news counts toward the next trading day.

Prices come from Yahoo Finance via `yfinance` with `auto_adjust=True`, applying
splits and dividends retroactively. NVIDIA has split since this period ends, so the
adjusted June 2020 close reads about $9.21 rather than the ~$368 quoted at the time.
Internally consistent and correct for returns, but not the nominal prices of the day.
            """
        )

    st.markdown("##### Limitations")

    st.error(
        "**The metrics above were not measured on this data.** They come from labelled "
        "financial **tweets**. The headlines scored here are **analyst-rating "
        "headlines** from a different source with different phrasing. No labelled "
        "ground truth exists for this headline set, so accuracy on it is unmeasured."
    )

    st.markdown(
        """
- Every sentiment value is model output. None were verified by a human.
- Data ends June 2020. Historical and descriptive, not live.
- No correlation, regression or lead-lag relationship is computed. Two series sharing
  a timeline is not evidence that one explains the other.
- Not a trading tool. No forecasts, no signals, no financial advice.
- Roughly half of all trading sessions carried no headline.
- Raw headlines are excluded from this repository. Price and news sources both carry
  usage restrictions.
        """
    )


st.caption(
    f"Financial Text Intelligence & Market Visualization · {COMPANY} ({TICKER}) · "
    f"{min_date:%b %Y} – {max_date:%b %Y} · Historical data, not investment advice."
)
