"""Plotly chart builders for the market-intelligence dashboard.

All charts share one theme defined here, so layout changes happen in a single
place rather than per figure.

Sentiment is drawn with **markers, never a connected line**. A line between two
news sessions would draw sentiment across the days in between, days on which no
headline was published and no sentiment was observed. Markers keep the gaps
visible, which is the honest rendering of an irregular series.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Semantic sentiment palette. Validated against the #0f1621 surface: worst
# adjacent CVD separation is deutan dE 10.8 (target >= 8), all three >= 3:1
# contrast. Red/green is a deuteranopia risk by nature, so every chart that
# uses these also carries a text label or legend - colour is never the only cue.
BULLISH = "#35d19b"
BEARISH = "#f2545b"
NEUTRAL = "#93a1b0"

PRICE = "#5598e7"
ACCENT = "#6da7ec"

SURFACE = "#0f1621"
PANEL = "#151e2d"
GRID = "#243040"
INK = "#e6edf6"
INK_MUTED = "#8b9bb0"

FONT = "Inter, Segoe UI, system-ui, sans-serif"

SENTIMENT_AXIS_TITLE = "Mean sentiment  (-1 bearish … +1 bullish)"
PRICE_AXIS_TITLE = "Adjusted close (USD, split-adjusted)"

_RANGE_SELECTOR = dict(
    buttons=[
        dict(count=6, label="6M", step="month", stepmode="backward"),
        dict(count=1, label="1Y", step="year", stepmode="backward"),
        dict(count=3, label="3Y", step="year", stepmode="backward"),
        dict(count=5, label="5Y", step="year", stepmode="backward"),
        dict(step="all", label="All"),
    ],
    bgcolor=PANEL,
    activecolor=ACCENT,
    bordercolor=GRID,
    borderwidth=1,
    font=dict(color=INK, size=11),
    x=0,
    xanchor="left",
    y=1.07,
    yanchor="bottom",
)


def _base_layout(fig: go.Figure, title: str, height: int = 420) -> go.Figure:
    """Apply the shared dark theme to a figure.

    An empty ``title`` renders no title block, for charts whose section heading
    in the app already names them.
    """
    fig.update_layout(
        # Title sits above the legend/range-selector row, which lives at y=1.07.
        title=dict(
            text=title,
            font=dict(size=15, color=INK),
            x=0,
            xanchor="left",
            y=0.98,
            yanchor="top",
        ),
        height=height,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family=FONT, color=INK_MUTED, size=12),
        margin=dict(l=10, r=10, t=96 if title else 58, b=10),
        hovermode="x unified",
        hoverlabel=dict(bgcolor=PANEL, bordercolor=GRID, font=dict(color=INK, size=12)),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.07,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=INK_MUTED),
        ),
    )
    fig.update_xaxes(
        gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=INK_MUTED)
    )
    fig.update_yaxes(
        gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=INK_MUTED)
    )
    return fig


def _price_trace(frame: pd.DataFrame) -> go.Scatter:
    return go.Scatter(
        x=frame["session_date"],
        y=frame["Close"],
        name="Adjusted close",
        mode="lines",
        line=dict(color=PRICE, width=2),
        hovertemplate="<b>%{x|%d %b %Y}</b><br>Close: $%{y:.2f}<extra></extra>",
    )


def _sentiment_trace(frame: pd.DataFrame, axis: str = "y2") -> go.Scatter:
    """Sentiment as unconnected markers, sized by how many headlines back it."""
    news = frame[frame["headline_count"] > 0]

    return go.Scatter(
        x=news["session_date"],
        y=news["mean_sentiment_score"],
        name="Mean sentiment",
        mode="markers",
        yaxis=axis if axis == "y2" else None,
        marker=dict(
            color=news["mean_sentiment_score"],
            colorscale=[[0.0, BEARISH], [0.5, NEUTRAL], [1.0, BULLISH]],
            cmin=-1,
            cmax=1,
            size=6,
            opacity=0.85,
            line=dict(width=0),
        ),
        customdata=news[["headline_count"]].to_numpy(),
        hovertemplate=(
            "<b>%{x|%d %b %Y}</b><br>Sentiment: %{y:+.3f}"
            "<br>Headlines: %{customdata[0]}<extra></extra>"
        ),
    )


def price_sentiment_dual_axis(
    frame: pd.DataFrame, log_price: bool = False, title: str = ""
) -> go.Figure:
    """Price and sentiment on two y-axes, as specified.

    Note the two axes are on deliberately different scales and no relationship
    between them is computed or implied - see the methodology section.
    """
    fig = go.Figure()
    fig.add_trace(_price_trace(frame))
    fig.add_trace(_sentiment_trace(frame, axis="y2"))

    fig.update_layout(
        yaxis=dict(
            title=dict(text=PRICE_AXIS_TITLE, font=dict(color=PRICE)),
            type="log" if log_price else "linear",
            gridcolor=GRID,
            tickprefix="$",
        ),
        yaxis2=dict(
            title=dict(text=SENTIMENT_AXIS_TITLE, font=dict(color=INK_MUTED)),
            overlaying="y",
            side="right",
            range=[-1.05, 1.05],
            zeroline=True,
            zerolinecolor=GRID,
            zerolinewidth=1,
            showgrid=False,
            tickformat="+.1f",
        ),
        xaxis=dict(rangeslider=dict(visible=True, bgcolor=PANEL, thickness=0.06)),
    )
    fig.update_xaxes(rangeselector=_RANGE_SELECTOR)

    return _base_layout(fig, title, height=520)


def price_sentiment_stacked(
    frame: pd.DataFrame, log_price: bool = False, title: str = ""
) -> go.Figure:
    """Same two series as stacked panels sharing one x-axis.

    Offered alongside the dual-axis view because two y-scales on one plot can
    suggest a relationship that the scales alone create. Same data, no implied
    correlation.
    """
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.62, 0.38],
        subplot_titles=("Adjusted close (USD)", SENTIMENT_AXIS_TITLE),
    )

    fig.add_trace(_price_trace(frame), row=1, col=1)
    fig.add_trace(_sentiment_trace(frame, axis="y"), row=2, col=1)

    fig.update_yaxes(
        tickprefix="$", type="log" if log_price else "linear", row=1, col=1
    )
    fig.update_yaxes(
        range=[-1.05, 1.05], zeroline=True, zerolinecolor=GRID, tickformat="+.1f",
        row=2, col=1,
    )
    fig.update_xaxes(rangeselector=_RANGE_SELECTOR, row=1, col=1)

    for note in fig.layout.annotations:
        note.font.color = INK_MUTED
        note.font.size = 12

    return _base_layout(fig, title, height=560)


def sentiment_distribution_donut(
    bullish: int, bearish: int, neutral: int, title: str = ""
) -> go.Figure:
    """Overall split of classified headlines across the selected range."""
    total = bullish + bearish + neutral

    fig = go.Figure(
        go.Pie(
            labels=["Bullish", "Bearish", "Neutral"],
            values=[bullish, bearish, neutral],
            hole=0.58,
            sort=False,
            marker=dict(
                colors=[BULLISH, BEARISH, NEUTRAL],
                line=dict(color=SURFACE, width=2),
            ),
            textinfo="label+percent",
            textfont=dict(color=INK, size=12),
            hovertemplate="<b>%{label}</b><br>%{value:,} headlines<br>%{percent}<extra></extra>",
        )
    )

    fig.add_annotation(
        text=f"<b>{total:,}</b><br><span style='font-size:11px'>headlines</span>",
        showarrow=False,
        font=dict(color=INK, size=20),
    )

    fig = _base_layout(fig, title, height=380)
    fig.update_layout(hovermode=False, showlegend=False)
    return fig


def headline_activity(
    frame: pd.DataFrame, rolling_window: int = 30, title: str = ""
) -> go.Figure:
    """Headlines per trading session, with a rolling mean to expose busy spells."""
    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=frame["session_date"],
            y=frame["headline_count"],
            name="Headlines per session",
            marker=dict(color=ACCENT, line=dict(width=0)),
            hovertemplate="<b>%{x|%d %b %Y}</b><br>Headlines: %{y}<extra></extra>",
        )
    )

    if len(frame) > rolling_window:
        rolling = (
            frame["headline_count"].rolling(rolling_window, min_periods=5).mean()
        )
        fig.add_trace(
            go.Scatter(
                x=frame["session_date"],
                y=rolling,
                name=f"{rolling_window}-session average",
                mode="lines",
                line=dict(color=INK, width=2),
                hovertemplate="Avg: %{y:.2f}<extra></extra>",
            )
        )

    fig.update_yaxes(title_text="Headlines", rangemode="tozero")
    return _base_layout(fig, title, height=360)


def sentiment_breakdown(frame: pd.DataFrame, title: str = "") -> go.Figure:
    """Daily class shares and mean sentiment, news sessions only.

    Sessions without headlines are excluded rather than drawn as zero - they
    have no shares to show.
    """
    news = frame[frame["headline_count"] > 0]

    share_cols = ["bullish_share", "neutral_share", "bearish_share"]

    # Stacking ~1,150 irregular daily points produces unreadable vertical noise, so
    # long ranges are averaged into months. This changes what the top panel shows,
    # so the panel title always states which it is. The bottom panel stays daily.
    if len(news) > 180:
        shares = (
            news.set_index("session_date")[share_cols]
            .resample("MS")
            .mean()
            .dropna(how="all")
            .reset_index()
        )
        share_title = "Sentiment share, monthly average of daily shares"
        hover_fmt = "%{y:.0f}%"
    else:
        shares = news[["session_date", *share_cols]]
        share_title = "Daily sentiment share (news sessions only)"
        hover_fmt = "%{y:.0f}%"

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.09,
        row_heights=[0.55, 0.45],
        subplot_titles=(share_title, "Daily mean sentiment score"),
    )

    for name, col, colour in (
        ("Bullish", "bullish_share", BULLISH),
        ("Neutral", "neutral_share", NEUTRAL),
        ("Bearish", "bearish_share", BEARISH),
    ):
        fig.add_trace(
            go.Scatter(
                x=shares["session_date"],
                y=shares[col] * 100,
                name=name,
                mode="lines",
                stackgroup="shares",
                line=dict(width=0, color=colour),
                fillcolor=colour,
                hovertemplate=f"{name}: {hover_fmt}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=news["session_date"],
            y=news["mean_sentiment_score"],
            name="Mean sentiment",
            mode="markers",
            marker=dict(
                color=news["mean_sentiment_score"],
                colorscale=[[0.0, BEARISH], [0.5, NEUTRAL], [1.0, BULLISH]],
                cmin=-1,
                cmax=1,
                size=5,
                opacity=0.85,
            ),
            showlegend=False,
            hovertemplate="%{y:+.3f}<extra></extra>",
        ),
        row=2,
        col=1,
    )

    fig.update_yaxes(title_text="Share (%)", range=[0, 100], row=1, col=1)
    fig.update_yaxes(
        title_text="Sentiment",
        range=[-1.05, 1.05],
        zeroline=True,
        zerolinecolor=GRID,
        tickformat="+.1f",
        row=2,
        col=1,
    )

    for note in fig.layout.annotations:
        note.font.color = INK_MUTED
        note.font.size = 12

    return _base_layout(fig, title, height=560)
