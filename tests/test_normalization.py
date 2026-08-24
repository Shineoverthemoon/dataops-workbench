"""Scalar parsers and the end-to-end normalisation pass."""

from __future__ import annotations

from datetime import date, datetime

import pandas as pd
import pytest

from dataops.normalization import (
    canonicalise_category,
    clean_text,
    is_null_token,
    normalize,
    parse_date,
    parse_numeric,
    standardise_headers,
)
from dataops.schema import CATEGORICAL_SYNONYMS


class TestIsNullToken:
    @pytest.mark.parametrize(
        "value", ["", "   ", "N/A", "n/a", "NULL", "null", "-", "--", "?", "nan", "None", "#N/A"]
    )
    def test_recognises_null_spellings(self, value: str) -> None:
        assert is_null_token(value) is True

    @pytest.mark.parametrize("value", [None, pd.NA, pd.NaT, float("nan")])
    def test_recognises_real_nulls(self, value: object) -> None:
        assert is_null_token(value) is True

    @pytest.mark.parametrize("value", ["0", "false", "N", 0, 0.0, "not applicable today"])
    def test_does_not_swallow_real_values(self, value: object) -> None:
        # "0" is a number, not a blank — treating it as null would corrupt totals.
        assert is_null_token(value) is False


class TestCleanText:
    def test_trims_and_collapses_whitespace(self) -> None:
        assert clean_text("  Mira   Moreau  ") == "Mira Moreau"

    def test_maps_null_spellings_to_none(self) -> None:
        assert clean_text("  N/A ") is None

    def test_renders_whole_floats_without_a_trailing_zero(self) -> None:
        # Excel hands back 1001.0 for a column of integer-looking identifiers.
        assert clean_text(1001.0) == "1001"

    def test_keeps_fractional_numbers_intact(self) -> None:
        assert clean_text(24.99) == "24.99"

    def test_preserves_booleans_as_text(self) -> None:
        assert clean_text(True) == "True"


class TestParseNumeric:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("24.99", 24.99),
            ("$1,299.00", 1299.0),
            ("USD 165.00", 165.0),
            ("  42.30 ", 42.3),
            ("10%", 10.0),
            ("(49.99)", -49.99),  # accountancy negative
            ("-5", -5.0),
            ("1 299", 1299.0),  # space as a thousands separator
            ("0", 0.0),
            ("1e3", 1000.0),
            (7, 7.0),
            (7.5, 7.5),
        ],
    )
    def test_parses_business_formatting(self, value: object, expected: float) -> None:
        assert parse_numeric(value) == pytest.approx(expected)

    @pytest.mark.parametrize(
        "value", ["twelve", "1.2.3", "price on request", "", "N/A", None, "1 299,00", "--"]
    )
    def test_refuses_rather_than_guesses(self, value: object) -> None:
        # "1 299,00" is ambiguous across locales, so it must surface as an issue
        # rather than be silently resolved one way.
        assert parse_numeric(value) is None

    def test_booleans_are_not_numbers(self) -> None:
        assert parse_numeric(True) is None


class TestParseDate:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("2024-03-15", "2024-03-15"),
            ("2024/03/15", "2024-03-15"),
            ("15-Mar-2024", "2024-03-15"),
            ("15 Mar 2024", "2024-03-15"),
            ("Mar 15, 2024", "2024-03-15"),
            ("March 15, 2024", "2024-03-15"),
            ("03/15/2024", "2024-03-15"),
            ("20240315", "2024-03-15"),
            ("2024-03-15 00:00:00", "2024-03-15"),
            ("2024-03-15T09:30:00", "2024-03-15"),
        ],
    )
    def test_parses_the_supported_formats(self, value: str, expected: str) -> None:
        assert parse_date(value) == pd.Timestamp(expected)

    def test_ambiguous_dates_resolve_by_fixed_precedence(self) -> None:
        # ISO first, then month-name, then US numeric — so 03/04/2024 is always
        # 4 March, on every machine, in every locale, on every run.
        assert parse_date("03/04/2024") == pd.Timestamp("2024-03-04")

    def test_accepts_native_date_types(self) -> None:
        assert parse_date(date(2024, 3, 15)) == pd.Timestamp("2024-03-15")
        assert parse_date(datetime(2024, 3, 15, 9, 30)) == pd.Timestamp("2024-03-15")
        assert parse_date(pd.Timestamp("2024-03-15 09:30")) == pd.Timestamp("2024-03-15")

    def test_reads_excel_serial_numbers(self) -> None:
        assert parse_date(45366) == pd.Timestamp("2024-03-15")
        assert parse_date("45366") == pd.Timestamp("2024-03-15")

    @pytest.mark.parametrize(
        "value", ["not a date", "2024-13-45", "31/02/2024", "", "N/A", None, 3.5, 999]
    )
    def test_rejects_impossible_and_unreadable_dates(self, value: object) -> None:
        assert parse_date(value) is None


class TestCanonicaliseCategory:
    def test_folds_known_variants(self) -> None:
        regions = CATEGORICAL_SYNONYMS["region"]
        for spelling in ("north", "NORTH", "Northern", " nth "):
            assert canonicalise_category(spelling, regions) == "North"

    def test_leaves_unknown_labels_for_the_validator(self) -> None:
        # Silently dropping or guessing "Nrth" would hide a real data problem.
        assert canonicalise_category("Nrth", CATEGORICAL_SYNONYMS["region"]) == "Nrth"

    def test_nulls_stay_null(self) -> None:
        assert canonicalise_category("N/A", CATEGORICAL_SYNONYMS["region"]) is None


class TestStandardiseHeaders:
    def test_maps_aliases_in_source_order(self) -> None:
        pairs, warnings = standardise_headers(["Order ID", "QTY", "Unit Price"])
        assert [target for _, target in pairs] == ["order_id", "quantity", "unit_price"]
        assert warnings == []

    def test_names_unnamed_columns_by_position(self) -> None:
        pairs, _ = standardise_headers(["Order ID", "", "Unnamed: 2"])
        assert [target for _, target in pairs] == ["order_id", "unnamed_2", "unnamed_3"]

    def test_disambiguates_collisions_and_warns(self) -> None:
        pairs, warnings = standardise_headers(["Order ID", "order_no"])
        # First occurrence keeps the canonical name, so behaviour is order-stable.
        assert [target for _, target in pairs] == ["order_id", "order_id_2"]
        assert len(warnings) == 1
        assert "order_id_2" in warnings[0]

    def test_keeps_unknown_headers_as_slugs(self) -> None:
        pairs, _ = standardise_headers(["internal notes"])
        assert pairs == [("internal notes", "internal_notes")]


class TestNormalize:
    def test_maps_headers_and_orders_columns(self, raw_orders: pd.DataFrame) -> None:
        result = normalize(raw_orders)
        assert next(iter(result.frame.columns)) == "source_row"
        assert "order_id" in result.frame.columns
        assert result.missing_columns == ["customer_name"]

    def test_source_row_traces_back_to_the_spreadsheet(self, raw_orders: pd.DataFrame) -> None:
        # Row 1 is the header, so the first data row is row 2.
        result = normalize(raw_orders)
        assert result.frame["source_row"].tolist() == list(range(2, len(raw_orders) + 2))

    def test_converts_types(self, raw_orders: pd.DataFrame) -> None:
        frame = normalize(raw_orders).frame
        assert frame["quantity"].dtype == "Int64"
        assert frame["unit_price"].dtype == "Float64"
        assert str(frame["order_date"].dtype).startswith("datetime64")

    def test_normalises_identifiers(self, raw_orders: pd.DataFrame) -> None:
        frame = normalize(raw_orders).frame
        assert frame.loc[0, "order_id"] == "ORD-0001"
        assert frame.loc[0, "customer_id"] == "CUST-1"

    def test_canonicalises_categories(self, raw_orders: pd.DataFrame) -> None:
        frame = normalize(raw_orders).frame
        assert frame["region"].tolist()[:4] == ["North", "South", "East", "West"]
        assert frame.loc[1, "status"] == "completed"
        assert frame.loc[2, "status"] == "cancelled"
        assert frame.loc[5, "status"] == "pending"

    def test_records_every_failed_conversion(self, raw_orders: pd.DataFrame) -> None:
        result = normalize(raw_orders)
        ledger = result.coercions
        assert not ledger.empty
        recorded = set(zip(ledger["column"], ledger["original_value"], strict=True))
        assert ("quantity", "twelve") in recorded
        assert ("order_date", "not a date") in recorded

    def test_a_failed_conversion_becomes_null_not_a_guess(self, raw_orders: pd.DataFrame) -> None:
        frame = normalize(raw_orders).frame
        assert pd.isna(frame.loc[2, "quantity"])
        assert pd.isna(frame.loc[3, "order_date"])

    def test_blank_cells_are_not_reported_as_conversion_failures(
        self, raw_orders: pd.DataFrame
    ) -> None:
        # A blank cell is a missing value, which is a different problem from a
        # value that could not be read.
        ledger = normalize(raw_orders).coercions
        assert "" not in set(ledger["original_value"])

    def test_fractional_values_in_an_integer_column_are_flagged(self) -> None:
        frame = pd.DataFrame({"order_id": ["A"], "quantity": ["3.5"]})
        result = normalize(frame)
        assert pd.isna(result.frame.loc[0, "quantity"])
        assert result.coercions["issue"].tolist() == ["non_integer"]

    def test_drops_fully_blank_rows_and_reports_the_count(self) -> None:
        frame = pd.DataFrame(
            {"Order ID": ["A", "", "B"], "QTY": ["1", "", "2"], "Unit Price": ["1", "  ", "2"]}
        )
        result = normalize(frame)
        assert result.dropped_empty_rows == 1
        assert result.output_rows == 2
        # The surviving rows keep their original file positions.
        assert result.frame["source_row"].tolist() == [2, 4]

    def test_drops_unnamed_empty_columns(self) -> None:
        frame = pd.DataFrame({"Order ID": ["A", "B"], "": ["", ""]})
        result = normalize(frame)
        assert result.dropped_empty_columns == ["unnamed_2"]
        assert "unnamed_2" not in result.frame.columns

    def test_keeps_extra_columns_rather_than_discarding_data(
        self, raw_orders: pd.DataFrame
    ) -> None:
        frame = raw_orders.assign(**{"internal notes": "check PO"})
        result = normalize(frame)
        assert result.extra_columns == ["internal_notes"]
        assert "internal_notes" in result.frame.columns

    def test_does_not_mutate_the_input(self, raw_orders: pd.DataFrame) -> None:
        before = raw_orders.copy(deep=True)
        normalize(raw_orders)
        pd.testing.assert_frame_equal(raw_orders, before)

    def test_is_deterministic(self, raw_orders: pd.DataFrame) -> None:
        first = normalize(raw_orders).frame
        second = normalize(raw_orders).frame
        pd.testing.assert_frame_equal(first, second)

    def test_row_count_is_conserved(self, raw_orders: pd.DataFrame) -> None:
        result = normalize(raw_orders)
        assert result.output_rows == result.input_rows - result.dropped_empty_rows

    def test_reports_every_step(self, raw_orders: pd.DataFrame) -> None:
        steps = normalize(raw_orders).steps_frame()
        assert set(steps.columns) == {"step", "detail", "values_affected"}
        assert "Standardise headers" in steps["step"].tolist()

    def test_mapping_frame_marks_out_of_schema_columns(self, raw_orders: pd.DataFrame) -> None:
        mapping = normalize(raw_orders.assign(**{"notes": "x"})).mapping_frame()
        assert mapping.loc[mapping["canonical_column"] == "notes", "in_schema"].item() is False
        assert mapping.loc[mapping["canonical_column"] == "order_id", "in_schema"].item() is True

    def test_handles_an_empty_frame(self) -> None:
        result = normalize(pd.DataFrame(columns=["Order ID", "QTY"]))
        assert result.output_rows == 0
        assert result.coercions.empty
