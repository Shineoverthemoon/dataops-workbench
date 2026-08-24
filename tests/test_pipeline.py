"""End-to-end behaviour and the invariants that must hold across every stage.

These are the tests that would catch a regression nobody predicted: they assert
that the stages agree with each other, not that any one of them returns a
particular number.
"""

from __future__ import annotations

import dataclasses
import re

import pandas as pd
import pytest

from dataops.ingestion import LoadResult, fetch_orders_from_api, load_sample
from dataops.pipeline import PipelineResult, prepare_comparison, run_pipeline
from dataops.reconciliation import reconcile
from dataops.schema import CANONICAL_COLUMNS, default_validation_config

SAMPLES = ["sample_orders_messy.csv", "sample_orders_messy.xlsx"]


class TestRunPipeline:
    def test_produces_every_stage(self, messy_csv_result: PipelineResult) -> None:
        assert messy_csv_result.normalization.output_rows > 0
        assert messy_csv_result.profile_raw.row_count > 0
        assert messy_csv_result.profile_clean.row_count > 0
        assert messy_csv_result.validation.rows_evaluated > 0
        assert messy_csv_result.kpis.total_revenue > 0

    def test_maps_the_messy_sample_onto_the_full_schema(
        self, messy_csv_result: PipelineResult
    ) -> None:
        assert messy_csv_result.normalization.missing_columns == []
        for column in CANONICAL_COLUMNS:
            assert column in messy_csv_result.cleaned.columns

    def test_headline_is_self_consistent(self, messy_csv_result: PipelineResult) -> None:
        validation = messy_csv_result.validation
        assert validation.rows_passed + validation.rows_failed == validation.rows_evaluated
        assert f"{validation.rows_passed:,} passing" in messy_csv_result.headline()

    def test_headline_states_every_stage_and_its_arithmetic_closes(
        self, messy_csv_result: PipelineResult
    ) -> None:
        # The headline is the one number a client reads without opening a tab, so
        # each figure in it must come from the pipeline result and the two
        # subtractions between them must be accounted for on screen.
        normalization = messy_csv_result.normalization
        validation = messy_csv_result.validation
        headline = messy_csv_result.headline()

        figures = re.findall(r"([\d,]+) (?:source rows|evaluated|passing|rejected)", headline)
        source_rows, evaluated, passing, rejected = (int(n.replace(",", "")) for n in figures)

        assert source_rows == normalization.input_rows
        assert evaluated == validation.rows_evaluated
        assert passing == validation.rows_passed
        assert rejected == validation.rows_failed

        assert passing + rejected == evaluated
        assert source_rows - evaluated == normalization.dropped_empty_rows
        assert f"({validation.pass_rate:.1f}% pass rate)" in headline

        # Any gap between the first two figures has to be explained, not implied.
        note = messy_csv_result.evaluation_note
        assert bool(note) is (source_rows != evaluated)
        if note:
            assert f"{source_rows - evaluated:,} row(s)" in note

    def test_no_evaluation_note_when_nothing_was_dropped_before_validation(self) -> None:
        frame = pd.DataFrame(
            {
                "order_id": ["ORD-1", "ORD-2"],
                "order_date": ["2024-01-10", "2024-01-20"],
                "customer_id": ["CUST-1", "CUST-2"],
                "quantity": ["1", "2"],
                "unit_price": ["10.00", "20.00"],
            }
        )
        result = run_pipeline(
            LoadResult(frame=frame, source_name="orders.csv", source_type="csv")
        )
        assert result.evaluation_note == ""
        assert "2 source rows → 2 evaluated → 2 passing / 0 rejected" in result.headline()

    def test_no_row_is_lost_or_invented(self, messy_csv_result: PipelineResult) -> None:
        normalization = messy_csv_result.normalization
        assert normalization.output_rows == normalization.input_rows - normalization.dropped_empty_rows
        assert len(messy_csv_result.cleaned) == normalization.output_rows
        assert messy_csv_result.validation.rows_evaluated == normalization.output_rows

    def test_source_row_stays_unique_and_traceable(self, messy_csv_result: PipelineResult) -> None:
        rows = messy_csv_result.cleaned["source_row"]
        assert rows.is_unique
        assert rows.min() >= 2  # row 1 is the header

    def test_metrics_are_based_on_valid_rows_only(self, messy_csv_result: PipelineResult) -> None:
        # The whole point of the tool is that rejected rows do not reach the KPIs.
        assert messy_csv_result.kpis.rows_analysed <= messy_csv_result.validation.rows_passed
        assert str(messy_csv_result.kpis.rows_analysed) in messy_csv_result.kpi_basis.replace(",", "")

    def test_kpi_basis_discloses_excluded_outliers(self, messy_csv_source: LoadResult) -> None:
        result = run_pipeline(messy_csv_source, exclude_flagged_outliers=True)
        if len(result.validation.passing_strict) < len(result.validation.passing):
            assert "excludes" in result.kpi_basis

    def test_including_outliers_analyses_more_rows(self, messy_csv_source: LoadResult) -> None:
        strict = run_pipeline(messy_csv_source, exclude_flagged_outliers=True)
        loose = run_pipeline(messy_csv_source, exclude_flagged_outliers=False)
        assert loose.kpis.rows_analysed >= strict.kpis.rows_analysed
        assert loose.validation.rows_passed == strict.validation.rows_passed

    def test_pass_rate_is_reported_to_the_kpis(self, messy_csv_result: PipelineResult) -> None:
        assert messy_csv_result.kpis.quality_pass_rate == pytest.approx(
            messy_csv_result.validation.pass_rate
        )

    def test_derivation_notes_are_surfaced(self, messy_csv_result: PipelineResult) -> None:
        assert messy_csv_result.notes
        assert any("quantity x unit_price" in n for n in messy_csv_result.notes)

    def test_warnings_combine_both_stages(self, messy_csv_result: PipelineResult) -> None:
        assert isinstance(messy_csv_result.warnings, list)

    def test_a_stricter_outlier_rule_flags_at_least_as_much(
        self, messy_csv_source: LoadResult
    ) -> None:
        base = default_validation_config()
        loose = run_pipeline(messy_csv_source, dataclasses.replace(base, outlier_iqr_multiplier=5.0))
        strict = run_pipeline(messy_csv_source, dataclasses.replace(base, outlier_iqr_multiplier=1.5))
        loose_outliers = (loose.validation.issues["issue_type"] == "outlier").sum()
        strict_outliers = (strict.validation.issues["issue_type"] == "outlier").sum()
        assert strict_outliers >= loose_outliers

    def test_is_deterministic(self, messy_csv_source: LoadResult) -> None:
        first = run_pipeline(messy_csv_source)
        second = run_pipeline(messy_csv_source)
        assert first.headline() == second.headline()
        pd.testing.assert_frame_equal(first.cleaned, second.cleaned)
        pd.testing.assert_frame_equal(first.validation.issues, second.validation.issues)
        assert first.kpis.to_dict() == second.kpis.to_dict()


class TestAcrossSources:
    @pytest.mark.parametrize("filename", SAMPLES)
    def test_every_bundled_sample_runs_end_to_end(self, filename: str) -> None:
        result = run_pipeline(load_sample(filename))
        assert result.validation.rows_evaluated > 0
        assert result.normalization.missing_columns == []

    def test_csv_and_xlsx_of_the_same_data_agree(self) -> None:
        # The two files hold the same records exported by "different systems".
        # If dtype inference or header casing changed the answer, this catches it.
        csv = run_pipeline(load_sample("sample_orders_messy.csv"))
        xlsx = run_pipeline(load_sample("sample_orders_messy.xlsx"))
        assert csv.validation.rows_evaluated == xlsx.validation.rows_evaluated
        assert csv.validation.rows_passed == xlsx.validation.rows_passed
        assert csv.validation.rows_failed == xlsx.validation.rows_failed
        assert csv.kpis.order_count == xlsx.kpis.order_count
        assert csv.kpis.total_revenue == pytest.approx(xlsx.kpis.total_revenue)

    def test_the_public_api_source_runs_end_to_end(self) -> None:
        result = run_pipeline(fetch_orders_from_api(allow_network=False))
        assert result.validation.rows_evaluated > 0
        # The API supplies no region, channel or status, so the schema check must
        # report them rather than the run pretending the data is complete.
        assert set(result.normalization.missing_columns) >= {"region", "channel", "status"}

    def test_the_api_source_still_validates_because_its_gaps_are_optional(self) -> None:
        # Every column the API omits is optional, so they are warnings and must
        # not block. If one of them were ever reclassified as required, this
        # would fail rather than silently reporting a 0% pass rate.
        result = run_pipeline(fetch_orders_from_api(allow_network=False))
        assert set(result.normalization.missing_columns) <= {
            "customer_name", "region", "channel", "discount_pct", "status"
        }
        assert result.validation.rows_passed == result.validation.rows_evaluated
        assert result.validation.pass_rate == 100.0
        assert result.kpis.total_revenue > 0

    def test_the_api_vocabulary_is_folded_onto_the_internal_one(self) -> None:
        result = run_pipeline(fetch_orders_from_api(allow_network=False))
        categories = set(result.cleaned["category"].dropna())
        assert "men's clothing" not in categories
        assert categories <= set(CANONICAL_COLUMNS) | {
            "Electronics", "Apparel", "Jewellery", "Furniture", "Office Supplies", "Home & Kitchen"
        }


class TestIncompleteSchemaBlocksAnalytics:
    """A missing required column must stop revenue being quoted from those rows.

    The pipeline is where this matters most: validation can be correct in
    isolation while analytics still reads from a frame that was never checked.
    """

    def _run(self, frame: pd.DataFrame) -> PipelineResult:
        return run_pipeline(LoadResult(frame=frame, source_name="orders.csv", source_type="csv"))

    def _valid_rows(self, **overrides: object) -> pd.DataFrame:
        base: dict[str, object] = {
            "order_id": ["ORD-1", "ORD-2"],
            "order_date": ["2024-01-10", "2024-01-20"],
            "customer_id": ["CUST-1", "CUST-2"],
            "quantity": ["1", "1"],
            "unit_price": ["10.00", "10.00"],
        }
        base.update(overrides)
        for column in [k for k, v in overrides.items() if v is None]:
            del base[column]
        return pd.DataFrame(base)

    def test_a_complete_schema_is_the_control(self) -> None:
        result = self._run(self._valid_rows())
        assert result.validation.rows_passed == 2
        assert result.kpis.rows_analysed == 2
        assert result.kpis.total_revenue == pytest.approx(20.0)

    def test_missing_order_id_zeroes_the_business_metrics(self) -> None:
        result = self._run(self._valid_rows(order_id=None))
        assert "order_id" in result.normalization.missing_columns
        assert result.validation.rows_evaluated == 2
        assert result.validation.rows_passed == 0
        assert result.validation.rows_failed == 2
        assert result.validation.pass_rate == 0.0
        assert result.kpis.rows_analysed == 0
        assert result.kpis.total_revenue == 0.0
        assert result.kpis.order_count == 0

    def test_missing_quantity_zeroes_the_business_metrics(self) -> None:
        result = self._run(self._valid_rows(quantity=None))
        assert "quantity" in result.normalization.missing_columns
        assert result.validation.rows_passed == 0
        assert result.kpis.rows_analysed == 0
        assert result.kpis.total_revenue == 0.0

    def test_rejected_rows_are_still_exported_with_their_reason(self) -> None:
        result = self._run(self._valid_rows(order_id=None))
        assert len(result.failing) == 2
        assert result.passing.empty
        for reason in result.failing["dq_issues"]:
            assert "order_id: missing_column" in reason

    def test_the_headline_does_not_contradict_the_metrics(self) -> None:
        result = self._run(self._valid_rows(order_id=None))
        assert "0 passing" in result.headline()
        assert "0.0% pass rate" in result.headline()


class TestPrepareComparison:
    def test_applies_the_same_cleaning_as_the_current_dataset(self) -> None:
        raw = load_sample("sample_orders_prior_snapshot.csv").frame
        prepared = prepare_comparison(raw)
        assert "order_id" in prepared.columns
        assert "net_revenue" in prepared.columns
        assert prepared["order_id"].str.strip().eq(prepared["order_id"]).all()

    def test_reconciling_a_dataset_against_its_own_source_finds_no_changes(self) -> None:
        # Both sides go through identical cleaning, so a file compared with
        # itself must produce zero differences — the strongest check that
        # reconciliation is measuring data, not formatting.
        source = load_sample("sample_orders_prior_snapshot.csv")
        current = prepare_comparison(source.frame)
        comparison = prepare_comparison(source.frame)
        result = reconcile(current, comparison, key="order_id")
        assert result.counts["changed"] == 0
        assert result.counts["only_in_current"] == 0
        assert result.counts["only_in_comparison"] == 0
