"""Small shared render helpers.

The only rule worth stating: :func:`chart_with_table` is how every figure in this
app is rendered. Pairing each chart with the frame it was drawn from means no
value is ever reachable only by hovering a coloured mark.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dataops.analytics import KpiSet

#: Streamlit removed ``use_container_width`` in favour of ``width``; "stretch"
#: is the replacement for the old ``True``.
STRETCH = "stretch"


def table(frame: pd.DataFrame, height: int | None = None, **kwargs: Any) -> None:
    """``st.dataframe`` with a full-width default.

    ``height`` is only forwarded when it is set — Streamlit rejects ``None``.
    """
    if height is not None:
        kwargs["height"] = height
    st.dataframe(frame, width=STRETCH, hide_index=True, **kwargs)


def kpi_row(kpis: KpiSet, basis: str) -> None:
    """The six headline tiles, with the row count they are based on."""
    tiles = kpis.tiles()
    for row_start in (0, 3):
        for column, (label, value, caption) in zip(
            st.columns(3), tiles[row_start : row_start + 3], strict=False
        ):
            column.metric(label, value, help=caption)
    st.caption(f"Calculated on {basis}.")


def chart_with_table(
    figure: go.Figure,
    frame: pd.DataFrame,
    *,
    table_label: str = "Show the numbers behind this chart",
    height: int | None = None,
) -> None:
    """Render a figure with its table twin one click away."""
    st.plotly_chart(figure, width=STRETCH, config={"displayModeBar": False})
    with st.expander(table_label):
        table(frame, height)


def message_list(messages: Iterable[str], kind: str = "warning") -> None:
    """Render provenance and data-quality notices, if there are any."""
    items = [m for m in messages if m]
    if not items:
        return
    render = {"warning": st.warning, "info": st.info, "error": st.error}.get(kind, st.info)
    for message in items:
        render(message)


def frame_or_note(frame: pd.DataFrame, note: str, *, height: int | None = None) -> None:
    """Show a dataframe, or an explanatory caption when it is empty."""
    if frame.empty:
        st.caption(note)
        return
    table(frame, height)


def download_buttons(files: dict[str, bytes], *, columns: int = 3) -> None:
    """One download button per artefact, laid out in a grid."""
    names = sorted(files)
    for start in range(0, len(names), columns):
        row = st.columns(columns)
        for slot, name in zip(row, names[start : start + columns], strict=False):
            mime = (
                "text/csv"
                if name.endswith(".csv")
                else "application/json"
                if name.endswith(".json")
                else "text/markdown"
            )
            slot.download_button(
                name,
                data=files[name],
                file_name=name,
                mime=mime,
                width=STRETCH,
                key=f"download_{name}",
            )
