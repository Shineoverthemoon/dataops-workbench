"""The export bundle must always describe the dataset currently on screen.

These are regression tests for a specific defect. The export bundle used to be
memoised against a fingerprint of summary counts — filename, row counts, pass and
fail counts, error and warning counts. Two different datasets that happen to share
that shape collided, so a download handed the user the *previous* dataset's
figures while the screen showed the current ones.

Each test below therefore asserts two things: that the two datasets really do
share the summary shape that used to collide, and that the artefacts still differ.
The first assertion is what keeps the test honest — without it the test would
still pass if the datasets stopped being confusable.
"""

from __future__ import annotations

import io

import pandas as pd
import pytest

from dataops.ingestion import LoadResult
from dataops.pipeline import PipelineResult, prepare_comparison, run_pipeline
from dataops.reconciliation import ReconciliationResult, reconcile
from dataops.reporting import build_export_bundle, bundle_to_zip
from dataops.ui.sections import build_bundle

FIXED_TIMESTAMP = "2024-01-01T00:00:00Z"


def _source(frame: pd.DataFrame, name: str = "orders.csv") -> LoadResult:
    return LoadResult(frame=frame, source_name=name, source_type="csv")


def _orders(**overrides: object) -> pd.DataFrame:
    """Two valid order lines carrying every required canonical column."""
    base: dict[str, object] = {
        "order_id": ["ORD-1", "ORD-2"],
        "order_date": ["2024-01-10", "2024-01-20"],
        "customer_id": ["CUST-1", "CUST-2"],
        "product": ["Mouse", "Desk"],
        "category": ["Electronics", "Furniture"],
        "quantity": ["1", "1"],
        "unit_price": ["10.00", "10.00"],
    }
    base.update(overrides)
    return pd.DataFrame(base)


def _summary_shape(result: PipelineResult, reconciliation: ReconciliationResult | None = None):
    """The fingerprint the old cache used — what has to collide for the test to bite."""
    return (
        result.source.source_name,
        result.source.source_type,
        result.normalization.input_rows,
        result.normalization.coercion_count,
        result.validation.rows_passed,
        result.validation.rows_failed,
        result.validation.error_count,
        result.validation.warning_count,
        None if reconciliation is None else tuple(sorted(reconciliation.counts.items())),
    )


def _csv(files: dict[str, bytes], name: str) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(files[name]), encoding="utf-8-sig")


def _revenue(files: dict[str, bytes]) -> float:
    metrics = _csv(files, "09_business_metrics.csv")
    return float(metrics.loc[metrics["kpi"] == "Total net revenue", "value"].iloc[0])


class TestDifferentValuesSameShape:
    """A. Prices differ; filename and every summary count are identical."""

    @pytest.fixture
    def cheap(self) -> PipelineResult:
        return run_pipeline(_source(_orders()))

    @pytest.fixture
    def expensive(self) -> PipelineResult:
        return run_pipeline(_source(_orders(unit_price=["999.00", "999.00"])))

    def test_the_two_datasets_share_the_shape_that_used_to_collide(
        self, cheap: PipelineResult, expensive: PipelineResult
    ) -> None:
        assert _summary_shape(cheap) == _summary_shape(expensive)

    def test_but_their_revenue_genuinely_differs(
        self, cheap: PipelineResult, expensive: PipelineResult
    ) -> None:
        assert cheap.kpis.total_revenue == pytest.approx(20.0)
        assert expensive.kpis.total_revenue == pytest.approx(1998.0)

    def test_each_export_quotes_its_own_revenue(
        self, cheap: PipelineResult, expensive: PipelineResult
    ) -> None:
        cheap_files, _ = build_bundle(cheap, None)
        expensive_files, _ = build_bundle(expensive, None)
        assert _revenue(cheap_files) == pytest.approx(20.0)
        assert _revenue(expensive_files) == pytest.approx(1998.0)

    def test_the_export_matches_the_screen(
        self, cheap: PipelineResult, expensive: PipelineResult
    ) -> None:
        # The promise the README makes: a download cannot drift from the result
        # object the page rendered.
        for result in (cheap, expensive):
            files, _ = build_bundle(result, None)
            assert _revenue(files) == pytest.approx(result.kpis.total_revenue)

    def test_building_the_first_bundle_cannot_poison_the_second(
        self, cheap: PipelineResult, expensive: PipelineResult
    ) -> None:
        # Build in both orders: neither must leak into the other.
        first, _ = build_bundle(cheap, None)
        second, _ = build_bundle(expensive, None)
        third, _ = build_bundle(cheap, None)
        assert _revenue(first) == pytest.approx(20.0)
        assert _revenue(second) == pytest.approx(1998.0)
        assert _revenue(third) == pytest.approx(20.0)


class TestDifferentLabelsSameCounts:
    """B. Customer, product and category values differ; counts are identical."""

    @pytest.fixture
    def original(self) -> PipelineResult:
        return run_pipeline(_source(_orders()))

    @pytest.fixture
    def relabelled(self) -> PipelineResult:
        return run_pipeline(
            _source(
                _orders(
                    customer_id=["CUST-8", "CUST-9"],
                    product=["Lamp", "Chair"],
                    category=["Apparel", "Jewellery"],
                )
            )
        )

    def test_the_summary_shape_collides(
        self, original: PipelineResult, relabelled: PipelineResult
    ) -> None:
        assert _summary_shape(original) == _summary_shape(relabelled)

    def test_the_cleaned_export_reflects_the_new_labels(
        self, original: PipelineResult, relabelled: PipelineResult
    ) -> None:
        original_files, _ = build_bundle(original, None)
        relabelled_files, _ = build_bundle(relabelled, None)
        assert set(_csv(original_files, "01_cleaned_dataset.csv")["product"]) == {"Mouse", "Desk"}
        assert set(_csv(relabelled_files, "01_cleaned_dataset.csv")["product"]) == {"Lamp", "Chair"}

    def test_the_passing_export_reflects_the_new_customers(
        self, original: PipelineResult, relabelled: PipelineResult
    ) -> None:
        original_files, _ = build_bundle(original, None)
        relabelled_files, _ = build_bundle(relabelled, None)
        assert set(_csv(original_files, "02_passing_records.csv")["customer_id"]) == {
            "CUST-1", "CUST-2"
        }
        assert set(_csv(relabelled_files, "02_passing_records.csv")["customer_id"]) == {
            "CUST-8", "CUST-9"
        }


class TestDifferentBaselineSameBucketCounts:
    """C. Reconciliation buckets match; the values behind them do not."""

    @pytest.fixture
    def current(self) -> PipelineResult:
        return run_pipeline(_source(_orders(quantity=["1", "2"])))

    def _against(self, quantities: list[str]) -> ReconciliationResult:
        baseline = prepare_comparison(_orders(quantity=quantities))
        current = prepare_comparison(_orders(quantity=["1", "2"]))
        return reconcile(current, baseline, key="order_id")

    def test_the_two_baselines_produce_identical_bucket_counts(self) -> None:
        left = self._against(["5", "2"])
        right = self._against(["9", "2"])
        assert left.counts == right.counts
        assert left.counts["changed"] == 1
        assert left.counts["unchanged"] == 1

    def test_but_the_field_level_changes_differ(self) -> None:
        assert (
            self._against(["5", "2"]).changes["comparison_value"].tolist()
            != self._against(["9", "2"]).changes["comparison_value"].tolist()
        )

    def test_each_reconciliation_export_reflects_its_own_baseline(
        self, current: PipelineResult
    ) -> None:
        left_files, _ = build_bundle(current, self._against(["5", "2"]))
        right_files, _ = build_bundle(current, self._against(["9", "2"]))
        left_changes = _csv(left_files, "14_reconciliation_field_changes.csv")
        right_changes = _csv(right_files, "14_reconciliation_field_changes.csv")
        assert str(left_changes["comparison_value"].iloc[0]) == "5"
        assert str(right_changes["comparison_value"].iloc[0]) == "9"

    def test_the_summary_shape_collides_including_the_bucket_counts(
        self, current: PipelineResult
    ) -> None:
        left = self._against(["5", "2"])
        right = self._against(["9", "2"])
        assert _summary_shape(current, left) == _summary_shape(current, right)


class TestDeterminism:
    """D and E. Identical inputs still produce identical artefacts."""

    @pytest.fixture
    def result(self) -> PipelineResult:
        return run_pipeline(_source(_orders()))

    def _fixed_bundle(self, result: PipelineResult) -> dict[str, bytes]:
        return build_export_bundle(
            source_name=result.source.source_name,
            source_type=result.source.source_type,
            source_detail=result.source.detail,
            cleaned=result.cleaned,
            normalization=result.normalization,
            profile_raw=result.profile_raw,
            profile_clean=result.profile_clean,
            validation=result.validation,
            kpis=result.kpis,
            generated_at=FIXED_TIMESTAMP,
        )

    def test_identical_inputs_produce_identical_artefacts(self, result: PipelineResult) -> None:
        assert self._fixed_bundle(result) == self._fixed_bundle(result)

    def test_identical_inputs_produce_an_identical_zip(self, result: PipelineResult) -> None:
        assert bundle_to_zip(self._fixed_bundle(result)) == bundle_to_zip(self._fixed_bundle(result))

    def test_only_the_timestamp_varies_between_rebuilds(self, result: PipelineResult) -> None:
        # build_bundle stamps the current time, which is the one intentional
        # difference; everything else must be reproducible.
        first, first_at = build_bundle(result, None)
        second, second_at = build_bundle(result, None)
        varying = {"07_data_quality_report.json", "08_data_quality_report.md"}
        for name in set(first) - varying:
            assert first[name] == second[name], name
        assert first_at <= second_at
