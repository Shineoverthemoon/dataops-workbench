"""Sidebar controls: choosing a source, tuning the rules, picking a comparison.

These functions own the widgets and nothing else. Each returns a plain object
from the core package, so the rest of the UI never sees a Streamlit widget value
directly and the core never learns that Streamlit exists.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import pandas as pd
import streamlit as st

from dataops.ingestion import (
    API_DEFAULT_LIMIT,
    SAMPLE_FILES,
    IngestionError,
    LoadResult,
    fetch_orders_from_api,
    list_excel_sheets,
    load_csv,
    load_excel,
    load_sample,
)
from dataops.schema import ValidationConfig, default_validation_config

#: Workbook formats the openpyxl engine can actually read. Legacy ``.xls`` is
#: deliberately absent: it needs xlrd, which this demo does not depend on, so
#: accepting the extension would only produce a confusing failure at read time.
EXCEL_SUFFIXES = ("xlsx", "xlsm")

#: The bundled file offered as the reconciliation baseline.
PRIOR_SNAPSHOT = "sample_orders_prior_snapshot.csv"


@dataclass(frozen=True)
class RunOptions:
    """Everything the sidebar decided, in one object."""

    config: ValidationConfig
    exclude_flagged_outliers: bool


# --------------------------------------------------------------------------- #
# Cached loaders
# --------------------------------------------------------------------------- #
# Only the genuinely expensive or external steps are cached. The pipeline itself
# runs on every interaction because it is fast and because a stale result would
# be far more confusing than a short recompute.
@st.cache_data(show_spinner=False)
def _cached_sample(filename: str) -> LoadResult:
    return load_sample(filename)


@st.cache_data(show_spinner="Reading file…")
def _cached_upload(data: bytes, filename: str, sheet: str | None) -> LoadResult:
    if filename.lower().endswith(EXCEL_SUFFIXES):
        return load_excel(data, sheet=sheet, name=filename)
    return load_csv(data, name=filename)


@st.cache_data(show_spinner=False)
def _cached_sheets(data: bytes) -> list[str]:
    return list_excel_sheets(data)


@st.cache_data(show_spinner="Contacting the public API…", ttl=600)
def _cached_api(limit: int, allow_network: bool) -> LoadResult:
    return fetch_orders_from_api(limit=limit, allow_network=allow_network)


# --------------------------------------------------------------------------- #
# Source picker
# --------------------------------------------------------------------------- #
def _upload_widget(key: str, label: str) -> tuple[bytes, str, str | None] | None:
    """Shared uploader that also asks which worksheet to read."""
    uploaded = st.file_uploader(label, type=[*EXCEL_SUFFIXES, "csv"], key=key)
    if uploaded is None:
        return None

    data = uploaded.getvalue()
    filename = uploaded.name
    sheet: str | None = None
    if filename.lower().endswith(EXCEL_SUFFIXES):
        try:
            sheets = _cached_sheets(data)
        except IngestionError as exc:
            st.error(str(exc))
            return None
        if len(sheets) > 1:
            sheet = st.selectbox("Worksheet", sheets, key=f"{key}_sheet")
        elif sheets:
            sheet = sheets[0]
    return data, filename, sheet


def choose_source() -> LoadResult | None:
    """Render the source picker and load whatever was chosen."""
    st.subheader("1. Data source")
    choice = st.radio(
        "Where should the data come from?",
        ("Bundled sample", "Upload a file", "Public API"),
        key="source_choice",
        help="Bundled samples are synthetic. No real or personal data is used anywhere in this demo.",
    )

    try:
        if choice == "Bundled sample":
            label = st.selectbox("Sample dataset", list(SAMPLE_FILES), key="sample_choice")
            return _cached_sample(SAMPLE_FILES[label])

        if choice == "Upload a file":
            st.caption(
                "CSV, XLSX or XLSM, up to 50 MB. The file is processed in memory and never stored."
            )
            picked = _upload_widget("main_upload", "Orders file")
            if picked is None:
                st.info("Upload a file, or switch to a bundled sample to see the workbench run.")
                return None
            data, filename, sheet = picked
            return _cached_upload(data, filename, sheet)

        limit = st.slider(
            "Carts to request",
            min_value=5,
            max_value=50,
            value=API_DEFAULT_LIMIT,
            key="api_limit",
            help="Each cart expands into one row per product line.",
        )
        allow_network = st.checkbox(
            "Allow a live call",
            value=True,
            key="api_live",
            help=(
                "Unticked, the committed offline snapshot is used. The app also falls back "
                "to that snapshot automatically if the API is unreachable."
            ),
        )
        return _cached_api(limit, allow_network)

    except IngestionError as exc:
        st.error(str(exc))
        return None


# --------------------------------------------------------------------------- #
# Rule tuning
# --------------------------------------------------------------------------- #
def choose_options() -> RunOptions:
    """Expose the two settings that genuinely change the numbers on screen."""
    st.subheader("2. Validation settings")
    base = default_validation_config()

    multiplier = st.slider(
        "Outlier sensitivity (x IQR)",
        min_value=1.5,
        max_value=5.0,
        value=float(base.outlier_iqr_multiplier),
        step=0.5,
        key="outlier_multiplier",
        help=(
            "Values further than this many interquartile ranges beyond the quartiles are "
            "flagged for review. Lower is stricter."
        ),
    )
    exclude = st.checkbox(
        "Exclude flagged outliers from the metrics",
        value=True,
        key="exclude_outliers",
        help=(
            "Outliers are warnings, not errors, so they never fail a row. This only controls "
            "whether they count towards the headline business numbers."
        ),
    )

    config = dataclasses.replace(base, outlier_iqr_multiplier=multiplier)
    return RunOptions(config=config, exclude_flagged_outliers=exclude)


# --------------------------------------------------------------------------- #
# Reconciliation baseline
# --------------------------------------------------------------------------- #
def choose_comparison() -> pd.DataFrame | None:
    """Pick the snapshot the current dataset is diffed against."""
    st.subheader("3. Reconciliation baseline")
    choice = st.radio(
        "Compare the current dataset against…",
        ("Bundled prior snapshot", "Upload a file", "Skip reconciliation"),
        key="comparison_choice",
        help="The baseline is cleaned with exactly the same rules, so only real differences show up.",
    )

    try:
        if choice == "Bundled prior snapshot":
            return _cached_sample(PRIOR_SNAPSHOT).frame
        if choice == "Upload a file":
            picked = _upload_widget("comparison_upload", "Baseline file")
            if picked is None:
                st.caption("Upload a baseline to enable the reconciliation tab.")
                return None
            data, filename, sheet = picked
            return _cached_upload(data, filename, sheet).frame
        return None
    except IngestionError as exc:
        st.error(str(exc))
        return None
