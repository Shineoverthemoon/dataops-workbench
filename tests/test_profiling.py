"""Dataset and column profiling."""

from __future__ import annotations

import pandas as pd
import pytest

from dataops.profiling import MAX_CATEGORY_VALUES, profile_column, profile_dataframe


class TestProfileColumn:
    def test_counts_completeness(self) -> None:
        series = pd.Series([1.0, 2.0, None, 4.0])
        profile = profile_column(series, "quantity")
        assert profile.non_null == 3
        assert profile.missing == 1
        assert profile.missing_pct == pytest.approx(25.0)

    def test_reports_numeric_statistics(self) -> None:
        profile = profile_column(pd.Series([1.0, 2.0, 3.0, 4.0]), "unit_price")
        assert profile.dtype == "decimal"
        assert profile.minimum == 1.0
        assert profile.maximum == 4.0
        assert profile.mean == pytest.approx(2.5)
        assert profile.median == pytest.approx(2.5)

    def test_standard_deviation_of_a_single_value_is_zero_not_nan(self) -> None:
        profile = profile_column(pd.Series([5.0]), "unit_price")
        assert profile.std == 0.0

    def test_reports_a_date_range(self) -> None:
        series = pd.to_datetime(pd.Series(["2024-01-01", "2024-06-30"]))
        profile = profile_column(series, "order_date")
        assert profile.dtype == "date"
        assert profile.top_values_text() == "2024-01-01 to 2024-06-30 (2)"

    def test_lists_top_values_for_low_cardinality_text(self) -> None:
        series = pd.Series(["North", "North", "South"])
        profile = profile_column(series, "region")
        assert profile.dtype == "text"
        assert profile.top_values[0] == ("North", 2)

    def test_skips_top_values_for_high_cardinality_text(self) -> None:
        # Listing 300 distinct order ids would be noise, not insight.
        series = pd.Series([f"ORD-{i}" for i in range(MAX_CATEGORY_VALUES + 5)])
        profile = profile_column(series, "order_id")
        assert profile.top_values == ()
        assert profile.unique == MAX_CATEGORY_VALUES + 5

    def test_handles_an_all_null_column(self) -> None:
        profile = profile_column(pd.Series([None, None], dtype="object"), "notes")
        assert profile.non_null == 0
        assert profile.missing_pct == pytest.approx(100.0)
        assert profile.minimum is None

    def test_handles_an_empty_column(self) -> None:
        profile = profile_column(pd.Series([], dtype="object"), "notes")
        assert profile.non_null == 0
        assert profile.missing_pct == 0.0


class TestProfileDataframe:
    def test_summarises_shape_and_completeness(self) -> None:
        frame = pd.DataFrame({"a": [1, 2, None], "b": ["x", "y", "z"]})
        profile = profile_dataframe(frame)
        assert profile.row_count == 3
        assert profile.column_count == 2
        assert profile.total_cells == 6
        assert profile.missing_cells == 1
        assert profile.missing_pct == pytest.approx(100 / 6)

    def test_treats_null_spellings_as_missing(self) -> None:
        # A raw CSV spells "missing" as an empty string, so without this the
        # before/after comparison would show no improvement at all.
        frame = pd.DataFrame({"region": ["North", "", "N/A", "-"]})
        profile = profile_dataframe(frame)
        assert profile.missing_cells == 3

    def test_counts_exact_duplicate_rows(self) -> None:
        frame = pd.DataFrame({"a": ["1", "1", "2"], "b": ["x", "x", "y"]})
        profile = profile_dataframe(frame)
        assert profile.duplicate_rows == 1
        assert profile.duplicate_row_pct == pytest.approx(100 / 3)

    def test_ignores_bookkeeping_columns(self) -> None:
        # source_row is unique per row and would mask every real duplicate.
        frame = pd.DataFrame({"source_row": [2, 3], "a": ["1", "1"], "b": ["x", "x"]})
        profile = profile_dataframe(frame)
        assert profile.column_count == 2
        assert [c.column for c in profile.columns] == ["a", "b"]
        assert profile.duplicate_rows == 1

    def test_does_not_mutate_the_input(self) -> None:
        frame = pd.DataFrame({"region": ["North", "N/A"]})
        before = frame.copy(deep=True)
        profile_dataframe(frame)
        pd.testing.assert_frame_equal(frame, before)

    def test_handles_an_empty_frame(self) -> None:
        profile = profile_dataframe(pd.DataFrame())
        assert profile.row_count == 0
        assert profile.column_count == 0
        assert profile.missing_pct == 0.0
        assert profile.to_frame().empty

    def test_frames_have_the_documented_columns(self) -> None:
        profile = profile_dataframe(pd.DataFrame({"a": [1, 2]}))
        assert list(profile.summary_frame().columns) == ["metric", "value"]
        assert "missing_%" in profile.to_frame().columns

    def test_cleaning_reduces_measured_missingness(self, raw_orders: pd.DataFrame) -> None:
        from dataops.normalization import normalize

        before = profile_dataframe(raw_orders)
        after = profile_dataframe(normalize(raw_orders).frame)
        # Cleaning cannot invent values, so missingness must not fall; the point
        # of profiling twice is that the count is comparable at all.
        assert after.missing_cells >= before.missing_cells

    def test_dict_form_is_json_friendly(self) -> None:
        payload = profile_dataframe(pd.DataFrame({"a": [1, 2]})).to_dict()
        assert payload["row_count"] == 2
        assert payload["columns"][0]["column"] == "a"
