"""Plotly figures for the Streamlit layer.

This module is presentation only: every figure is built from a frame that
:mod:`dataops.analytics`, :mod:`dataops.profiling` or :mod:`dataops.validation`
already computed and already tested. Nothing here calculates a business number,
which is why it is excluded from coverage — the numbers are asserted upstream.

Design rules applied throughout:

* One series means one colour. Colouring nominal bars by magnitude would encode
  bar length twice and burn the only free channel.
* Colour is never the only channel. Every figure has a table twin in the UI, and
  bar ends carry direct labels wherever the category count is small enough.
* Status colours (error / warning) are used only where the value genuinely is a
  status, never as a spare categorical hue.
* Chrome recedes: hairline solid gridlines, muted ticks, no chart-junk borders.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

# --------------------------------------------------------------------------- #
# Palette
# --------------------------------------------------------------------------- #
#: Validated against the app's white chart surface (see .streamlit/config.toml).
SERIES = "#2a78d6"

#: Reserved status steps. ``warning`` sits below 3:1 on white by design, so every
#: figure using it ships direct labels and a table twin as the required relief.
STATUS_COLORS: dict[str, str] = {
    "error": "#d03b3b",
    "warning": "#fab219",
}

SURFACE = "#ffffff"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"

FONT_FAMILY = 'system-ui, -apple-system, "Segoe UI", sans-serif'

#: Above this many categories, bar ends stop carrying a label and the axis plus
#: the tooltip carry the value instead.
MAX_DIRECT_LABELS = 14

_LABEL_FONT = {"family": FONT_FAMILY, "size": 12, "color": INK_SECONDARY}
_TICK_FONT = {"color": INK_MUTED, "size": 12}


# --------------------------------------------------------------------------- #
# Shared chrome
# --------------------------------------------------------------------------- #
def _style(fig: go.Figure, *, height: int, show_legend: bool = False) -> go.Figure:
    fig.update_layout(
        height=height,
        margin={"l": 8, "r": 24, "t": 8, "b": 8},
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font={"family": FONT_FAMILY, "size": 13, "color": INK_SECONDARY},
        showlegend=show_legend,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "x": 0,
            "title_text": "",
            "font": {"size": 12, "color": INK_SECONDARY},
        },
        hoverlabel={
            "bgcolor": SURFACE,
            "bordercolor": BASELINE,
            "font": {"family": FONT_FAMILY, "size": 12, "color": INK_PRIMARY},
        },
        # Bars are separated by a surface gap rather than by a drawn border.
        bargap=0.32,
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor=GRIDLINE,
        gridwidth=1,
        zeroline=False,
        linecolor=BASELINE,
        tickfont=_TICK_FONT,
        title_font=_TICK_FONT,
    )
    fig.update_yaxes(
        showgrid=False,
        zeroline=False,
        linecolor=BASELINE,
        tickfont=_TICK_FONT,
        title_font=_TICK_FONT,
    )
    return fig


def _empty(message: str, height: int = 260) -> go.Figure:
    """Placeholder used when a chart's source columns are absent or all null."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        showarrow=False,
        font={"family": FONT_FAMILY, "size": 13, "color": INK_MUTED},
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _style(fig, height=height)


def _money_labels(values: pd.Series) -> list[str]:
    return [f"${v:,.0f}" for v in values]


# --------------------------------------------------------------------------- #
# Time series
# --------------------------------------------------------------------------- #
def revenue_trend_chart(monthly: pd.DataFrame, height: int = 320) -> go.Figure:
    """Monthly net revenue as a single line.

    One series, so no legend: the surrounding caption names it. Values are read
    from the axis and the hover layer rather than from a label on every point.
    """
    if monthly.empty:
        return _empty("No dated rows, so a monthly trend cannot be drawn.", height)

    fig = go.Figure(
        go.Scatter(
            x=monthly["month_label"],
            y=monthly["net_revenue"],
            mode="lines+markers",
            line={"color": SERIES, "width": 2},
            marker={"color": SERIES, "size": 8, "line": {"color": SURFACE, "width": 2}},
            customdata=monthly[["order_count", "units"]].to_numpy(),
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Net revenue: %{y:$,.2f}<br>"
                "Orders: %{customdata[0]:,}<br>"
                "Units: %{customdata[1]:,.0f}"
                "<extra></extra>"
            ),
        )
    )
    fig.update_yaxes(title_text="Net revenue", tickprefix="$", tickformat=",.0f")
    fig.update_xaxes(showgrid=False, title_text="")
    # A crosshair makes the whole column a hit target rather than the 8px marker.
    fig.update_layout(hovermode="x unified")
    return _style(fig, height=height)


# --------------------------------------------------------------------------- #
# Magnitude bars
# --------------------------------------------------------------------------- #
def _horizontal_bar(
    frame: pd.DataFrame,
    *,
    label_column: str,
    value_column: str,
    value_title: str,
    hover_value_format: str,
    text: list[str] | None,
    height: int,
    color: str = SERIES,
    tickprefix: str = "",
) -> go.Figure:
    # Plotly draws the first category at the bottom, so reversing puts the
    # largest bar at the top where the eye starts.
    subject = frame.iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=subject[value_column],
            y=subject[label_column].astype(str),
            orientation="h",
            marker={"color": color, "cornerradius": 4},
            text=None if text is None else list(reversed(text)),
            textposition="outside",
            textfont=_LABEL_FONT,
            cliponaxis=False,
            hovertemplate=f"<b>%{{y}}</b><br>{value_title}: %{{x:{hover_value_format}}}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text=value_title, tickprefix=tickprefix, tickformat=",.0f")
    fig.update_yaxes(title_text="", automargin=True)
    return _style(fig, height=height)


def revenue_by_dimension_chart(
    frame: pd.DataFrame,
    dimension: str,
    *,
    height: int = 320,
    empty_message: str | None = None,
) -> go.Figure:
    """Net revenue by one nominal dimension (category, region, product).

    Deliberately a single colour: the dimension is already named on the y axis,
    so a per-bar hue would double-encode the bar length.
    """
    if frame.empty or dimension not in frame.columns:
        return _empty(empty_message or f"No `{dimension}` values to chart.", height)

    labels = _money_labels(frame["net_revenue"]) if len(frame) <= MAX_DIRECT_LABELS else None
    return _horizontal_bar(
        frame,
        label_column=dimension,
        value_column="net_revenue",
        value_title="Net revenue",
        hover_value_format="$,.2f",
        text=labels,
        height=height,
        tickprefix="$",
    )


def status_chart(frame: pd.DataFrame, height: int = 280) -> go.Figure:
    """Order count by status.

    ``status`` is a business state, not a health signal, so it uses the neutral
    series colour rather than the reserved status palette.
    """
    if frame.empty:
        return _empty("No `status` column in this dataset.", height)

    labels = [f"{v:,}" for v in frame["orders"]] if len(frame) <= MAX_DIRECT_LABELS else None
    return _horizontal_bar(
        frame,
        label_column="status",
        value_column="orders",
        value_title="Order lines",
        hover_value_format=",.0f",
        text=labels,
        height=height,
    )


def missingness_chart(profile_frame: pd.DataFrame, height: int = 360) -> go.Figure:
    """Percentage of missing values per column, worst first."""
    if profile_frame.empty:
        return _empty("Nothing to profile.", height)

    subject = (
        profile_frame[["column", "missing_%"]]
        .sort_values("missing_%", ascending=False)
        .reset_index(drop=True)
    )
    if float(subject["missing_%"].max()) == 0.0:
        return _empty("No missing values in any column.", height)

    labels = (
        [f"{v:.1f}%" for v in subject["missing_%"]]
        if len(subject) <= MAX_DIRECT_LABELS
        else None
    )
    fig = _horizontal_bar(
        subject,
        label_column="column",
        value_column="missing_%",
        value_title="Missing",
        hover_value_format=".2f",
        text=labels,
        height=height,
    )
    fig.update_xaxes(ticksuffix="%", tickformat=",.0f")
    return fig


def reconciliation_chart(summary: pd.DataFrame, height: int = 300) -> go.Figure:
    """Record counts per reconciliation bucket.

    The buckets are named on the axis, so a single colour is enough; colouring
    "only in current" green and "only in comparison" red would imply added rows
    are good news, which the tool has no basis to claim.
    """
    if summary.empty:
        return _empty("Nothing reconciled yet.", height)

    subject = summary[summary["bucket"] != "Field-level changes"].reset_index(drop=True)
    if subject.empty:
        return _empty("Nothing reconciled yet.", height)

    return _horizontal_bar(
        subject,
        label_column="bucket",
        value_column="records",
        value_title="Records",
        hover_value_format=",.0f",
        text=[f"{v:,}" for v in subject["records"]],
        height=height,
    )


# --------------------------------------------------------------------------- #
# Data-quality figures (the only place the status palette is used)
# --------------------------------------------------------------------------- #
def issues_by_type_chart(issue_counts: pd.DataFrame, height: int = 340) -> go.Figure:
    """Issue volume by type, coloured by severity.

    Severity genuinely is a status, so the reserved palette applies. Warning
    yellow sits below 3:1 on the white surface, so this figure always carries
    direct labels and is always rendered beside its table twin.
    """
    if issue_counts.empty:
        return _empty("No data-quality issues were found.", height)

    subject = issue_counts.iloc[::-1].reset_index(drop=True)
    fig = go.Figure()
    # One trace per severity so the legend is real rather than a colour key.
    for severity in ("error", "warning"):
        rows = subject[subject["severity"] == severity]
        if rows.empty:
            continue
        fig.add_trace(
            go.Bar(
                x=rows["issues"],
                y=rows["issue_type"].astype(str),
                orientation="h",
                name=severity.capitalize(),
                marker={"color": STATUS_COLORS[severity], "cornerradius": 4},
                text=[f"{v:,}" for v in rows["issues"]],
                textposition="outside",
                textfont=_LABEL_FONT,
                cliponaxis=False,
                customdata=rows[["rows_affected"]].to_numpy(),
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    f"Severity: {severity}<br>"
                    "Issues: %{x:,}<br>"
                    "Rows affected: %{customdata[0]:,}"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_xaxes(title_text="Issues", tickformat=",.0f")
    fig.update_yaxes(title_text="", automargin=True)
    fig.update_layout(barmode="stack")
    return _style(fig, height=height, show_legend=True)


def pass_rate_chart(rows_passed: int, rows_failed: int, height: int = 140) -> go.Figure:
    """A single stacked bar showing the passing / rejected split.

    Two segments separated by a surface gap, both directly labelled, so the
    split is readable without relying on the fill colours.
    """
    total = rows_passed + rows_failed
    if total <= 0:
        return _empty("No rows were evaluated.", height)

    fig = go.Figure()
    for name, value, color in (
        ("Passing", rows_passed, SERIES),
        ("Rejected", rows_failed, STATUS_COLORS["error"]),
    ):
        share = value / total * 100
        fig.add_trace(
            go.Bar(
                x=[value],
                y=["rows"],
                orientation="h",
                name=name,
                marker={"color": color, "line": {"color": SURFACE, "width": 2}},
                text=[f"{name}: {value:,} ({share:.1f}%)" if share >= 12 else f"{value:,}"],
                textposition="inside",
                insidetextanchor="middle",
                textfont={"family": FONT_FAMILY, "size": 12, "color": "#ffffff"},
                hovertemplate=f"<b>{name}</b><br>Rows: %{{x:,}} ({share:.1f}%)<extra></extra>",
            )
        )

    fig.update_layout(barmode="stack", bargap=0.4)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _style(fig, height=height, show_legend=True)
