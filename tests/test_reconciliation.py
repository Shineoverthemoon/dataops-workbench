"""Key-based reconciliation between two snapshots."""

from __future__ import annotations

import pandas as pd
import pytest

from dataops.reconciliation import (
    ReconciliationError,
    reconcile,
    values_equal,
)


def _snapshot(rows: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame(rows)


BASE = [
    {"order_id": "A", "quantity": 1, "status": "completed"},
    {"order_id": "B", "quantity": 2, "status": "completed"},
    {"order_id": "C", "quantity": 3, "status": "pending"},
]


class TestValuesEqual:
    def test_two_nulls_are_equal(self) -> None:
        assert values_equal(None, None) is True
        assert values_equal(pd.NA, float("nan")) is True

    def test_a_null_never_equals_a_value(self) -> None:
        assert values_equal(None, 0) is False
        assert values_equal("", None) is False

    def test_numbers_compare_with_a_relative_tolerance(self) -> None:
        assert values_equal(10.0, 10.000000001) is True
        assert values_equal(10.0, 10.5) is False

    def test_numbers_compare_across_types(self) -> None:
        assert values_equal(10, "10.0") is True
        assert values_equal(10, 10.0) is True

    def test_dates_compare_at_day_granularity(self) -> None:
        assert values_equal(pd.Timestamp("2024-03-15 09:00"), pd.Timestamp("2024-03-15")) is True
        assert values_equal(pd.Timestamp("2024-03-15"), pd.Timestamp("2024-03-16")) is False

    def test_text_compares_trimmed(self) -> None:
        assert values_equal(" completed ", "completed") is True
        assert values_equal("completed", "pending") is False

    def test_booleans_are_not_compared_as_numbers(self) -> None:
        assert values_equal(True, 1) is False


class TestReconcile:
    def test_splits_records_four_ways(self) -> None:
        current = _snapshot([*BASE, {"order_id": "D", "quantity": 4, "status": "completed"}])
        comparison = _snapshot(
            [
                {"order_id": "A", "quantity": 1, "status": "completed"},   # unchanged
                {"order_id": "B", "quantity": 9, "status": "completed"},   # changed
                {"order_id": "C", "quantity": 3, "status": "pending"},     # unchanged
                {"order_id": "E", "quantity": 5, "status": "completed"},   # removed
            ]
        )
        result = reconcile(current, comparison, key="order_id")
        assert result.counts == {
            "only_in_current": 1,
            "only_in_comparison": 1,
            "changed": 1,
            "unchanged": 2,
            "field_changes": 1,
        }
        assert result.only_in_current["order_id"].tolist() == ["D"]
        assert result.only_in_comparison["order_id"].tolist() == ["E"]

    def test_every_record_lands_in_exactly_one_bucket(self) -> None:
        current = _snapshot(BASE)
        comparison = _snapshot([{"order_id": "A", "quantity": 9, "status": "completed"}])
        result = reconcile(current, comparison, key="order_id")
        counts = result.counts
        assert counts["only_in_current"] + counts["changed"] + counts["unchanged"] == len(current)

    def test_field_level_changes_name_the_before_and_after(self) -> None:
        current = _snapshot([{"order_id": "A", "quantity": 5, "status": "pending"}])
        comparison = _snapshot([{"order_id": "A", "quantity": 1, "status": "completed"}])
        result = reconcile(current, comparison, key="order_id")
        changes = result.changes
        assert len(changes) == 2
        row = changes[changes["column"] == "quantity"].iloc[0]
        assert row["current_value"] == "5"
        assert row["comparison_value"] == "1"

    def test_changed_wide_frame_pairs_the_values(self) -> None:
        current = _snapshot([{"order_id": "A", "quantity": 5, "status": "pending"}])
        comparison = _snapshot([{"order_id": "A", "quantity": 1, "status": "pending"}])
        changed = reconcile(current, comparison, key="order_id").changed
        assert changed.loc[0, "quantity__current"] == "5"
        assert changed.loc[0, "quantity__comparison"] == "1"
        assert changed.loc[0, "changed_fields"] == "quantity"
        assert changed.loc[0, "change_count"] == 1

    def test_formatting_differences_are_not_changes(self) -> None:
        # Both sides are cleaned identically upstream, so a trailing space or a
        # time component must never register as a business change.
        current = _snapshot([{"order_id": "A", "status": " completed ", "quantity": 1.0}])
        comparison = _snapshot([{"order_id": "A", "status": "completed", "quantity": 1}])
        result = reconcile(current, comparison, key="order_id")
        assert result.counts["changed"] == 0

    def test_keys_are_matched_as_trimmed_strings(self) -> None:
        current = _snapshot([{"order_id": " A ", "quantity": 1}])
        comparison = _snapshot([{"order_id": "A", "quantity": 1}])
        assert reconcile(current, comparison, key="order_id").counts["unchanged"] == 1

    def test_derived_columns_are_excluded_by_default(self) -> None:
        # Revenue is a function of quantity and price, so comparing it too would
        # report the same underlying change several times over.
        current = _snapshot([{"order_id": "A", "quantity": 2, "net_revenue": 20.0}])
        comparison = _snapshot([{"order_id": "A", "quantity": 2, "net_revenue": 999.0}])
        result = reconcile(current, comparison, key="order_id")
        assert "net_revenue" not in result.compared_columns
        assert result.counts["changed"] == 0

    def test_an_explicit_column_list_is_honoured(self) -> None:
        current = _snapshot([{"order_id": "A", "quantity": 2, "status": "pending"}])
        comparison = _snapshot([{"order_id": "A", "quantity": 9, "status": "completed"}])
        result = reconcile(current, comparison, key="order_id", columns=["status"])
        assert result.compared_columns == ["status"]
        assert result.changes["column"].tolist() == ["status"]

    def test_bookkeeping_columns_are_never_compared(self) -> None:
        current = _snapshot([{"source_row": 2, "order_id": "A", "quantity": 1}])
        comparison = _snapshot([{"source_row": 99, "order_id": "A", "quantity": 1}])
        result = reconcile(current, comparison, key="order_id")
        assert "source_row" not in result.compared_columns
        assert result.counts["unchanged"] == 1

    def test_columns_present_on_only_one_side_are_skipped_with_a_warning(self) -> None:
        current = _snapshot([{"order_id": "A", "quantity": 1, "notes": "x"}])
        comparison = _snapshot([{"order_id": "A", "quantity": 1}])
        result = reconcile(current, comparison, key="order_id")
        assert "notes" not in result.compared_columns
        assert any("only one dataset" in w for w in result.warnings)

    def test_duplicate_keys_use_the_first_row_and_warn(self) -> None:
        current = _snapshot(
            [{"order_id": "A", "quantity": 1}, {"order_id": "A", "quantity": 99}]
        )
        comparison = _snapshot([{"order_id": "A", "quantity": 1}])
        result = reconcile(current, comparison, key="order_id")
        assert result.duplicate_keys_current == ["A"]
        assert result.counts["unchanged"] == 1
        assert any("duplicate key" in w for w in result.warnings)

    def test_blank_keys_are_excluded_and_reported(self) -> None:
        current = _snapshot([{"order_id": "A", "quantity": 1}, {"order_id": None, "quantity": 2}])
        comparison = _snapshot([{"order_id": "A", "quantity": 1}])
        result = reconcile(current, comparison, key="order_id")
        assert result.null_keys_current == 1
        assert result.counts["only_in_current"] == 0
        assert any("blank order_id" in w for w in result.warnings)

    def test_a_missing_key_column_names_what_is_available(self) -> None:
        with pytest.raises(ReconciliationError, match="Available columns"):
            reconcile(_snapshot(BASE), _snapshot(BASE), key="nope")

    def test_no_shared_columns_reports_everything_as_unchanged_with_a_warning(self) -> None:
        current = _snapshot([{"order_id": "A", "left_only": 1}])
        comparison = _snapshot([{"order_id": "A", "right_only": 2}])
        result = reconcile(current, comparison, key="order_id")
        assert result.compared_columns == []
        assert result.counts["unchanged"] == 1
        assert any("No shared non-key columns" in w for w in result.warnings)

    def test_reconciling_a_dataset_against_itself_finds_nothing(self) -> None:
        current = _snapshot(BASE)
        result = reconcile(current, current.copy(), key="order_id")
        assert result.counts["changed"] == 0
        assert result.counts["only_in_current"] == 0
        assert result.counts["only_in_comparison"] == 0
        assert result.counts["unchanged"] == len(BASE)

    def test_swapping_the_arguments_swaps_the_directional_buckets(self) -> None:
        current = _snapshot(BASE)
        comparison = _snapshot(BASE[:2])
        forward = reconcile(current, comparison, key="order_id")
        backward = reconcile(comparison, current, key="order_id")
        assert forward.counts["only_in_current"] == backward.counts["only_in_comparison"]
        assert forward.counts["changed"] == backward.counts["changed"]

    def test_is_deterministic(self) -> None:
        current = _snapshot(BASE)
        comparison = _snapshot([{"order_id": "A", "quantity": 9, "status": "completed"}])
        first = reconcile(current, comparison, key="order_id")
        second = reconcile(current, comparison, key="order_id")
        pd.testing.assert_frame_equal(first.changes, second.changes)

    def test_does_not_mutate_its_inputs(self) -> None:
        current = _snapshot(BASE)
        comparison = _snapshot(BASE)
        before = current.copy(deep=True)
        reconcile(current, comparison, key="order_id")
        pd.testing.assert_frame_equal(current, before)

    def test_summary_and_dict_forms_agree_with_the_counts(self) -> None:
        result = reconcile(_snapshot(BASE), _snapshot(BASE[:2]), key="order_id")
        summary = result.summary_frame()
        lookup = dict(zip(summary["bucket"], summary["records"], strict=True))
        assert lookup["Only in current"] == result.counts["only_in_current"]
        assert lookup["Unchanged"] == result.counts["unchanged"]
        assert result.to_dict()["counts"] == result.counts


class TestAgainstTheSamples:
    def test_the_bundled_snapshots_produce_all_four_buckets(
        self, messy_csv_result: object
    ) -> None:
        from dataops.ingestion import load_sample
        from dataops.pipeline import prepare_comparison

        prior = prepare_comparison(load_sample("sample_orders_prior_snapshot.csv").frame)
        result = reconcile(messy_csv_result.cleaned, prior, key="order_id")  # type: ignore[attr-defined]
        counts = result.counts
        # The demo is only meaningful if every bucket is populated.
        assert counts["only_in_current"] > 0
        assert counts["only_in_comparison"] > 0
        assert counts["changed"] > 0
        assert counts["unchanged"] > 0

    def test_field_changes_are_consistent_with_the_changed_records(
        self, messy_csv_result: object
    ) -> None:
        from dataops.ingestion import load_sample
        from dataops.pipeline import prepare_comparison

        prior = prepare_comparison(load_sample("sample_orders_prior_snapshot.csv").frame)
        result = reconcile(messy_csv_result.cleaned, prior, key="order_id")  # type: ignore[attr-defined]
        assert result.changes["order_id"].nunique() == result.counts["changed"]
        assert int(result.changed["change_count"].sum()) == len(result.changes)
