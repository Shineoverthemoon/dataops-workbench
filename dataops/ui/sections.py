"""One render function per tab.

Each function receives objects the core already produced and turns them into
widgets. Where a section needs a number, it reads it off the result object rather
than recomputing it, so the screen and the exported report can never disagree.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dataops import charts
from dataops.analytics import (
    revenue_by_category,
    revenue_by_region,
    revenue_over_time,
    status_breakdown,
    top_products,
)
from dataops.pipeline import PipelineResult
from dataops.reconciliation import ReconciliationResult
from dataops.reporting import build_export_bundle, bundle_to_zip
from dataops.schema import ORDER_COLUMNS
from dataops.ui.components import (
    STRETCH,
    chart_with_table,
    download_buttons,
    frame_or_note,
    kpi_row,
    message_list,
    table,
)
from dataops.validation import rule_summary_frame

PREVIEW_ROWS = 200


def _basis_frame(result: PipelineResult) -> pd.DataFrame:
    """The rows the business metrics were actually calculated on."""
    return (
        result.validation.passing_strict
        if "excludes" in result.kpi_basis
        else result.validation.passing
    )


# --------------------------------------------------------------------------- #
# Overview
# --------------------------------------------------------------------------- #
def render_overview(result: PipelineResult) -> None:
    st.subheader("Run summary")
    st.markdown(f"**{result.headline()}**")
    if result.evaluation_note:
        st.caption(result.evaluation_note)

    source = result.source
    st.caption(f"Source: `{source.source_name}` ({source.source_type}). {source.detail}")
    message_list(result.warnings)

    chart_with_table(
        charts.pass_rate_chart(result.validation.rows_passed, result.validation.rows_failed),
        result.validation.issue_counts(),
        table_label="Show the issues behind this split",
    )

    st.divider()
    st.subheader("Business metrics")
    st.caption(
        "Calculated on validated rows only. Rows that failed a blocking rule are excluded "
        "from every number below and exported separately for correction."
    )
    kpi_row(result.kpis, result.kpi_basis)
    message_list(result.notes, kind="info")

    st.divider()
    st.subheader("Net revenue by month")
    monthly = revenue_over_time(_basis_frame(result))
    chart_with_table(charts.revenue_trend_chart(monthly), monthly)


# --------------------------------------------------------------------------- #
# Profile
# --------------------------------------------------------------------------- #
def render_profile(result: PipelineResult) -> None:
    st.subheader("Before and after cleaning")
    st.caption(
        "The same profile is taken twice — once on the file as uploaded, once after "
        "normalisation — so the effect of cleaning is visible rather than asserted."
    )

    before, after = st.columns(2)
    with before:
        st.markdown("**As uploaded**")
        table(result.profile_raw.summary_frame())
    with after:
        st.markdown("**After cleaning**")
        table(result.profile_clean.summary_frame())

    st.divider()
    st.subheader("Missing values by column")
    profile_frame = result.profile_clean.to_frame()
    chart_with_table(charts.missingness_chart(profile_frame), profile_frame)

    st.divider()
    st.subheader("Column profile")
    st.caption("Types, completeness, cardinality and distribution after cleaning.")
    table(profile_frame)


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def render_cleaning(result: PipelineResult) -> None:
    normalization = result.normalization

    st.subheader("What was done to the file")
    st.caption(
        "Every transformation is deterministic: the same input always produces the same "
        "output. Nothing is inferred from row order or locale."
    )
    table(normalization.steps_frame())
    message_list(normalization.warnings)

    st.divider()
    st.subheader("Column mapping")
    st.caption("How each header in the source file was matched to the canonical schema.")
    table(normalization.mapping_frame())

    if normalization.missing_columns:
        st.warning(
            "Canonical columns absent from this source: "
            + ", ".join(f"`{c}`" for c in normalization.missing_columns)
        )
    if normalization.extra_columns:
        st.info(
            "Columns kept but outside the schema: "
            + ", ".join(f"`{c}`" for c in normalization.extra_columns)
        )

    with st.expander("The canonical schema this data is mapped onto"):
        table(
            pd.DataFrame(
                [
                    {
                        "column": spec.name,
                        "type": spec.dtype,
                        "required": spec.required,
                        "unique": spec.unique,
                        "allowed_values": ", ".join(spec.allowed_values or ()) or "—",
                        "description": spec.description,
                    }
                    for spec in ORDER_COLUMNS
                ]
            )
        )

    st.divider()
    st.subheader("Values that could not be converted")
    st.caption(
        f"{normalization.coercion_count:,} value(s) were set to null because they could not be "
        "read as the type their column requires. Each one is listed here and reported as a "
        "validation issue — nothing is silently discarded."
    )
    frame_or_note(normalization.coercions, "Every value converted cleanly.")

    st.divider()
    st.subheader("Cleaned dataset")
    st.caption(f"First {PREVIEW_ROWS:,} rows. `source_row` traces each record back to the file.")
    table(result.cleaned.head(PREVIEW_ROWS))


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def render_validation(result: PipelineResult) -> None:
    report = result.validation

    st.subheader("Data-quality result")
    left, middle, right = st.columns(3)
    left.metric("Pass rate", f"{report.pass_rate:.1f}%", help="Rows with no blocking issue.")
    middle.metric("Errors", f"{report.error_count:,}", help="Issues that reject a row.")
    right.metric(
        "Warnings", f"{report.warning_count:,}", help="Flagged for review; row still passes."
    )

    st.caption(
        f"{report.rows_evaluated:,} rows evaluated · {report.rows_passed:,} passed · "
        f"{report.rows_failed:,} rejected · {report.rows_with_warnings:,} passed with a warning."
    )
    if report.skipped_rules:
        st.info("Rules that could not run: " + "; ".join(report.skipped_rules))

    st.divider()
    st.subheader("Issues by type")
    issue_counts = report.issue_counts()
    chart_with_table(charts.issues_by_type_chart(issue_counts), issue_counts)

    st.divider()
    st.subheader("Issues by column")
    frame_or_note(report.issues_by_column(), "No issues were found.")

    st.divider()
    st.subheader("The issue ledger")
    st.caption(
        "One row per (record, column, problem). Every number on this page is a view over "
        "this single table, which is why they always agree."
    )
    frame_or_note(report.issues, "No issues were found.", height=320)

    st.divider()
    st.subheader("Rules applied")
    table(rule_summary_frame(result.config, result.cleaned))

    st.divider()
    rejected, passed = st.tabs(
        [f"Rejected records ({report.rows_failed:,})", f"Passing records ({report.rows_passed:,})"]
    )
    with rejected:
        st.caption(
            "Rejected rows are never deleted. They are exported with a `dq_issues` column "
            "naming what to fix."
        )
        frame_or_note(report.failing.head(PREVIEW_ROWS), "No rows were rejected.")
    with passed:
        frame_or_note(report.passing.head(PREVIEW_ROWS), "No rows passed.")


# --------------------------------------------------------------------------- #
# Analytics
# --------------------------------------------------------------------------- #
def render_analytics(result: PipelineResult) -> None:
    basis = _basis_frame(result)

    st.subheader("Business analytics")
    st.caption(f"Every chart on this tab is calculated on {result.kpi_basis}.")
    kpi_row(result.kpis, result.kpi_basis)

    st.divider()
    left, right = st.columns(2)
    with left:
        st.markdown("**Net revenue by category**")
        category = revenue_by_category(basis)
        chart_with_table(
            charts.revenue_by_dimension_chart(category, "category"),
            category,
            table_label="Show category figures",
        )
    with right:
        st.markdown("**Net revenue by region**")
        region = revenue_by_region(basis)
        chart_with_table(
            charts.revenue_by_dimension_chart(region, "region"),
            region,
            table_label="Show region figures",
        )

    st.divider()
    st.subheader("Top products by net revenue")
    products = top_products(basis, limit=10)
    chart_with_table(
        charts.revenue_by_dimension_chart(products, "product", height=380),
        products,
        table_label="Show product figures",
    )

    st.divider()
    st.subheader("Order lines by status")
    status = status_breakdown(basis)
    chart_with_table(charts.status_chart(status), status, table_label="Show status figures")

    st.divider()
    st.subheader("Monthly detail")
    frame_or_note(revenue_over_time(basis), "No dated rows to summarise.")

    st.divider()
    st.subheader("All metrics")
    table(result.kpis.to_frame())


# --------------------------------------------------------------------------- #
# Reconciliation
# --------------------------------------------------------------------------- #
def render_reconciliation(
    result: PipelineResult, reconciliation: ReconciliationResult | None
) -> None:
    st.subheader("Dataset reconciliation")

    if reconciliation is None:
        st.info(
            "Choose a reconciliation baseline in the sidebar to diff the current dataset "
            "against another snapshot."
        )
        return

    st.caption(
        f"Matched on `{reconciliation.key}`. Both datasets were cleaned with identical rules, "
        "so formatting differences never register as changes. Numbers are compared with a "
        "relative tolerance, dates at day granularity, and two blanks count as equal."
    )
    message_list(reconciliation.warnings)

    summary = reconciliation.summary_frame()
    chart_with_table(charts.reconciliation_chart(summary), summary, table_label="Show bucket counts")

    compared = ", ".join(f"`{c}`" for c in reconciliation.compared_columns) or "none"
    st.caption(f"Compared columns: {compared}")

    st.divider()
    st.subheader("Field-level changes")
    st.caption("One row per cell that differs, so a reviewer can see exactly what moved.")
    frame_or_note(reconciliation.changes, "No field-level differences were found.", height=320)

    st.divider()
    counts = reconciliation.counts
    added, removed, changed, unchanged = st.tabs(
        [
            f"Only in current ({counts['only_in_current']:,})",
            f"Only in baseline ({counts['only_in_comparison']:,})",
            f"Changed ({counts['changed']:,})",
            f"Unchanged ({counts['unchanged']:,})",
        ]
    )
    with added:
        frame_or_note(
            reconciliation.only_in_current.head(PREVIEW_ROWS),
            "Every current record also exists in the baseline.",
        )
    with removed:
        frame_or_note(
            reconciliation.only_in_comparison.head(PREVIEW_ROWS),
            "Every baseline record also exists in the current dataset.",
        )
    with changed:
        frame_or_note(reconciliation.changed.head(PREVIEW_ROWS), "No matched record changed.")
    with unchanged:
        frame_or_note(
            reconciliation.unchanged.head(PREVIEW_ROWS), "No record matched on both sides."
        )


# --------------------------------------------------------------------------- #
# Exports
# --------------------------------------------------------------------------- #
def build_bundle(
    result: PipelineResult, reconciliation: ReconciliationResult | None
) -> tuple[dict[str, bytes], str]:
    """Build every export artefact from the result currently on screen.

    This is deliberately *not* cached. An earlier revision memoised the bundle
    against a fingerprint of summary counts (filename, row counts, error counts),
    which collided: two different datasets with the same shape reused the first
    one's artefacts, so a download could contain another dataset's figures. Any
    correct content-based key costs about as much to compute as the bundle does
    — roughly 30 ms for a file of this size, against a pipeline run that already
    happens on every interaction — so the cache bought nothing and could only be
    wrong. Rebuilding each time is what makes "the export always matches the
    screen" true rather than merely intended.
    """
    generated_at = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M:%S UTC")
    files = build_export_bundle(
        source_name=result.source.source_name,
        source_type=result.source.source_type,
        source_detail=result.source.detail,
        cleaned=result.cleaned,
        normalization=result.normalization,
        profile_raw=result.profile_raw,
        profile_clean=result.profile_clean,
        validation=result.validation,
        kpis=result.kpis,
        reconciliation=reconciliation,
        generated_at=generated_at,
    )
    return files, generated_at


def render_exports(result: PipelineResult, reconciliation: ReconciliationResult | None) -> None:
    st.subheader("Exports")
    files, generated_at = build_bundle(result, reconciliation)
    st.caption(
        f"{len(files)} artefacts generated {generated_at}. Every figure comes from the same "
        "objects this page renders, so a download can never drift from what is on screen."
    )

    st.download_button(
        f"Download everything ({len(files)} files, .zip)",
        data=bundle_to_zip(files),
        file_name="dataops_workbench_export.zip",
        mime="application/zip",
        type="primary",
        width=STRETCH,
        key="download_bundle",
    )

    st.divider()
    st.markdown("**Individual artefacts**")
    download_buttons(files)

    st.divider()
    with st.expander("Preview the Markdown report"):
        st.markdown(files["08_data_quality_report.md"].decode("utf-8"))
