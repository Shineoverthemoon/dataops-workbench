"""The end-to-end pipeline, wired once and tested once.

``run_pipeline`` is the only orchestration in the project. The Streamlit layer
calls it and renders the result; tests call it and assert on the result. Keeping
the wiring here is what stops business logic leaking into ``app.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from dataops.analytics import KpiSet, compute_kpis, derivation_notes, derive_order_metrics
from dataops.ingestion import LoadResult
from dataops.normalization import NormalizationResult, normalize
from dataops.profiling import DatasetProfile, profile_dataframe
from dataops.schema import ValidationConfig, default_validation_config
from dataops.validation import ValidationReport, validate


@dataclass
class PipelineResult:
    """Everything produced from one dataset, in one object."""

    source: LoadResult
    normalization: NormalizationResult
    cleaned: pd.DataFrame
    profile_raw: DatasetProfile
    profile_clean: DatasetProfile
    validation: ValidationReport
    kpis: KpiSet
    config: ValidationConfig
    notes: list[str] = field(default_factory=list)
    kpi_basis: str = ""

    @property
    def warnings(self) -> list[str]:
        return [*self.source.warnings, *self.normalization.warnings]

    @property
    def passing(self) -> pd.DataFrame:
        return self.validation.passing

    @property
    def failing(self) -> pd.DataFrame:
        return self.validation.failing

    def headline(self) -> str:
        """One line covering every stage, so the arithmetic is checkable.

        The evaluated count is stated explicitly because it is not always the
        number of rows read: :func:`dataops.normalization.normalize` removes rows
        that hold no value in any column before the validator sees them, so
        ``passing + rejected`` totals the evaluated rows, not the source rows.
        :meth:`evaluation_note` explains the difference whenever there is one.
        """
        return (
            f"{self.normalization.input_rows:,} source rows → "
            f"{self.validation.rows_evaluated:,} evaluated → "
            f"{self.validation.rows_passed:,} passing / "
            f"{self.validation.rows_failed:,} rejected "
            f"({self.validation.pass_rate:.1f}% pass rate)"
        )

    @property
    def evaluation_note(self) -> str:
        """Why fewer rows were evaluated than read, or "" when none were removed.

        Derived from the same two numbers the headline prints, so the note can
        never disagree with it.
        """
        removed = self.normalization.input_rows - self.validation.rows_evaluated
        if removed <= 0:
            return ""
        return (
            f"{removed:,} row(s) held no value in any column and were removed as blank "
            "before validation, so they are counted as neither passing nor rejected. "
            "Every other row read from the source is evaluated exactly once."
        )


def run_pipeline(
    source: LoadResult,
    config: ValidationConfig | None = None,
    *,
    exclude_flagged_outliers: bool = True,
) -> PipelineResult:
    """Profile, clean, enrich, validate and measure one loaded dataset.

    ``exclude_flagged_outliers`` keeps rows the validator only *warned* about out
    of the headline metrics. It is on by default because a single mis-keyed
    quantity can otherwise dominate every chart; the count removed is always
    reported in ``kpi_basis``.
    """
    active_config = config or default_validation_config()

    profile_raw = profile_dataframe(source.frame)
    normalization = normalize(source.frame)
    cleaned = derive_order_metrics(normalization.frame)
    profile_clean = profile_dataframe(cleaned)
    validation = validate(cleaned, active_config, coercions=normalization.coercions)

    basis = validation.passing_strict if exclude_flagged_outliers else validation.passing
    removed = len(validation.passing) - len(basis)
    kpi_basis = f"{len(basis):,} valid rows"
    if removed:
        kpi_basis += f" (excludes {removed:,} row(s) flagged as outliers)"
    kpis = compute_kpis(basis, quality_pass_rate=validation.pass_rate)

    return PipelineResult(
        source=source,
        normalization=normalization,
        cleaned=cleaned,
        profile_raw=profile_raw,
        profile_clean=profile_clean,
        validation=validation,
        kpis=kpis,
        config=active_config,
        notes=derivation_notes(normalization.frame),
        kpi_basis=kpi_basis,
    )


def prepare_comparison(frame: pd.DataFrame) -> pd.DataFrame:
    """Run a comparison dataset through the same cleaning as the current one.

    Reconciling a cleaned dataset against a raw one would report differences
    that are purely formatting, so both sides always get the same treatment.
    """
    return derive_order_metrics(normalize(frame).frame)
