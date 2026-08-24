"""DataOps Workbench — Streamlit entry point.

This file is deliberately thin. It wires the sidebar to the pipeline and hands
the result to a renderer per tab; every number it displays was computed and
tested in the :mod:`dataops` package. Run it with::

    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from dataops import __version__
from dataops.pipeline import prepare_comparison, run_pipeline
from dataops.reconciliation import ReconciliationError, ReconciliationResult, reconcile
from dataops.ui import sections, state

st.set_page_config(
    page_title="DataOps Workbench",
    page_icon="🧮",
    layout="wide",
    initial_sidebar_state="expanded",
)

TABS = (
    "Overview",
    "Profile",
    "Cleaning",
    "Validation",
    "Analytics",
    "Reconciliation",
    "Exports",
)


def _reconcile_if_possible(current, comparison) -> ReconciliationResult | None:
    """Diff against the baseline, reporting a bad key rather than crashing."""
    if comparison is None:
        return None
    try:
        return reconcile(current, prepare_comparison(comparison), key="order_id")
    except ReconciliationError as exc:
        st.sidebar.error(str(exc))
        return None


def main() -> None:
    st.title("DataOps Workbench")
    st.markdown(
        "Upload a messy orders file — or use a bundled sample — and watch it get profiled, "
        "normalised, validated, analysed and reconciled against a previous snapshot, with "
        "every step and every rejected row exported for review."
    )

    with st.sidebar:
        st.header("Configure the run")
        source = state.choose_source()
        st.divider()
        options = state.choose_options()
        st.divider()
        comparison = state.choose_comparison()
        st.divider()
        st.caption(
            f"DataOps Workbench v{__version__} — a portfolio demonstration built on synthetic "
            "and public sample data. Not a production system, and not intended for real "
            "customer data."
        )

    if source is None:
        st.info("Choose a data source in the sidebar to begin.")
        return

    result = run_pipeline(
        source,
        options.config,
        exclude_flagged_outliers=options.exclude_flagged_outliers,
    )
    reconciliation = _reconcile_if_possible(result.cleaned, comparison)

    overview, profile, cleaning, validation, analytics, reconcile_tab, exports = st.tabs(TABS)
    with overview:
        sections.render_overview(result)
    with profile:
        sections.render_profile(result)
    with cleaning:
        sections.render_cleaning(result)
    with validation:
        sections.render_validation(result)
    with analytics:
        sections.render_analytics(result)
    with reconcile_tab:
        sections.render_reconciliation(result, reconciliation)
    with exports:
        sections.render_exports(result, reconciliation)


if __name__ == "__main__":
    main()
