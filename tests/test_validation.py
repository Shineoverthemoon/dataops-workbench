"""The rule engine: every rule fires, and the ledger stays the single source."""

from __future__ import annotations

import pandas as pd
import pytest

from dataops.normalization import normalize
from dataops.schema import ISSUE_SEVERITY, ValidationConfig, default_validation_config
from dataops.validation import (
    MIN_ROWS_FOR_OUTLIERS,
    iqr_outlier_mask,
    rule_summary_frame,
    validate,
)


def _frame(**columns: object) -> pd.DataFrame:
    """Build a frame that already carries the pipeline's trace column."""
    length = len(next(iter(columns.values())))  # type: ignore[arg-type]
    return pd.DataFrame({"source_row": range(2, length + 2), **columns})


def _issue_types(report: object) -> set[str]:
    return set(report.issues["issue_type"])  # type: ignore[attr-defined]


class TestIqrOutlierMask:
    def test_flags_a_value_far_outside_the_body_of_the_data(self) -> None:
        series = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 4000], dtype="Float64")
        mask, low, high = iqr_outlier_mask(series, 3.0)
        assert mask.tolist() == [False] * 8 + [True]
        assert low < high

    def test_does_not_fire_on_a_small_sample(self) -> None:
        series = pd.Series([1, 1000], dtype="Float64")
        mask, low, high = iqr_outlier_mask(series)
        assert not mask.any()
        assert pd.isna(low) and pd.isna(high)

    def test_does_not_fire_when_the_spread_collapses(self) -> None:
        # Every value identical: an IQR of zero would flag literally everything.
        series = pd.Series([5.0] * MIN_ROWS_FOR_OUTLIERS, dtype="Float64")
        mask, _, _ = iqr_outlier_mask(series)
        assert not mask.any()

    def test_a_lower_multiplier_is_stricter(self) -> None:
        series = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 30], dtype="Float64")
        loose, _, _ = iqr_outlier_mask(series, 5.0)
        strict, _, _ = iqr_outlier_mask(series, 1.5)
        assert int(strict.sum()) >= int(loose.sum())

    def test_nulls_are_never_flagged(self) -> None:
        series = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, None], dtype="Float64")
        mask, _, _ = iqr_outlier_mask(series)
        assert mask.iloc[-1] is False or not bool(mask.iloc[-1])


class TestIndividualRules:
    def test_missing_required_column_is_an_error(self) -> None:
        config = ValidationConfig(expected_columns=("order_id", "quantity"))
        report = validate(_frame(order_id=["A"]), config)
        assert "missing_column" in _issue_types(report)
        assert report.missing_columns == ["quantity"]

    def test_missing_optional_column_is_only_a_warning(self) -> None:
        config = ValidationConfig(expected_columns=("customer_name",))
        report = validate(_frame(order_id=["A"]), config)
        assert "missing_optional_column" in _issue_types(report)
        assert report.error_count == 0


class TestMissingRequiredColumnBlocks:
    """A required canonical column being absent must reject every record.

    Reporting rows as "passing" against a schema that is missing a required field
    would make the report contradict the error already in its own ledger, and
    would let business metrics be quoted from records that were never checked.
    """

    @pytest.fixture
    def two_valid_rows(self) -> pd.DataFrame:
        """Two rows that are individually fine — but with no order_id column."""
        return _frame(
            order_date=pd.to_datetime(["2024-01-10", "2024-01-20"]),
            customer_id=["CUST-1", "CUST-2"],
            quantity=pd.array([2, 3], dtype="Int64"),
            unit_price=pd.array([10.0, 20.0], dtype="Float64"),
        )

    def test_missing_order_id_blocks_every_row(self, two_valid_rows: pd.DataFrame) -> None:
        report = validate(two_valid_rows, default_validation_config())

        assert "missing_column" in _issue_types(report)
        assert "order_id" in report.missing_columns
        assert report.rows_evaluated == 2
        assert report.rows_passed == 0
        assert report.rows_failed == 2
        assert report.pass_rate == 0.0
        assert report.passing.empty
        assert len(report.failing) == 2

    def test_blocked_rows_explain_themselves(self, two_valid_rows: pd.DataFrame) -> None:
        report = validate(two_valid_rows, default_validation_config())
        reasons = report.failing["dq_issues"].tolist()
        assert len(reasons) == 2  # guards against passing vacuously on an empty frame
        for reason in reasons:
            assert "order_id: missing_column" in reason
        assert (report.failing["dq_issue_count"] >= 1).all()

    def test_the_ledger_is_not_padded_with_one_row_per_record(
        self, two_valid_rows: pd.DataFrame
    ) -> None:
        # The blocking condition is a property of the dataset, so it appears once
        # in the ledger no matter how many rows the file has.
        report = validate(two_valid_rows, default_validation_config())
        missing = report.issues[report.issues["issue_type"] == "missing_column"]
        assert len(missing) == 1
        assert pd.isna(missing.iloc[0]["source_row"])

    def test_nothing_is_reported_as_passing_with_a_warning(self) -> None:
        frame = _frame(
            customer_id=[f"CUST-{i}" for i in range(9)],
            quantity=pd.array([1, 2, 3, 4, 5, 6, 7, 8, 4000], dtype="Int64"),
        )
        report = validate(frame, default_validation_config())
        assert report.rows_passed == 0
        assert report.rows_with_warnings == 0

    def test_a_different_required_column_blocks_the_same_way(self) -> None:
        frame = _frame(
            order_id=["ORD-1", "ORD-2"],
            order_date=pd.to_datetime(["2024-01-10", "2024-01-20"]),
            customer_id=["CUST-1", "CUST-2"],
            unit_price=pd.array([10.0, 20.0], dtype="Float64"),
        )
        report = validate(frame, default_validation_config())
        assert "quantity" in report.missing_columns
        assert report.rows_passed == 0
        assert report.rows_failed == 2
        assert report.pass_rate == 0.0

    def test_several_missing_required_columns_do_not_contradict_each_other(self) -> None:
        frame = _frame(customer_id=["CUST-1", "CUST-2"])
        report = validate(frame, default_validation_config())
        blocking = set(report.issues.loc[report.issues["severity"] == "error", "column"])
        assert {"order_id", "order_date", "quantity", "unit_price"} <= blocking
        assert report.rows_passed == 0
        assert report.rows_failed == report.rows_evaluated == 2
        assert report.pass_rate == 0.0
        # Each blocking column is named once on each rejected row.
        for reason in report.failing["dq_issues"]:
            assert reason.count("missing_column") == len(blocking)

    def test_missing_only_optional_columns_still_passes(self) -> None:
        frame = _frame(
            order_id=["ORD-1", "ORD-2"],
            order_date=pd.to_datetime(["2024-01-10", "2024-01-20"]),
            customer_id=["CUST-1", "CUST-2"],
            quantity=pd.array([2, 3], dtype="Int64"),
            unit_price=pd.array([10.0, 20.0], dtype="Float64"),
        )
        report = validate(frame, default_validation_config())
        assert set(report.missing_columns) == {
            "customer_name", "region", "channel", "product", "category", "discount_pct", "status"
        }
        assert _issue_types(report) == {"missing_optional_column"}
        assert report.error_count == 0
        assert report.rows_passed == 2
        assert report.pass_rate == 100.0

    def test_rows_affected_counts_every_evaluated_row(
        self, two_valid_rows: pd.DataFrame
    ) -> None:
        # A dataset-level issue has no source_row, so counting distinct source
        # rows used to report it as affecting none — while the same report said
        # both rows were rejected because of it.
        report = validate(two_valid_rows, default_validation_config())
        counts = report.issue_counts()
        row = counts[counts["issue_type"] == "missing_column"].iloc[0]
        assert row["issues"] == 1
        assert row["rows_affected"] == 2
        assert report.rows_failed == 2
        # The summary changed; the ledger did not.
        assert len(report.issues[report.issues["issue_type"] == "missing_column"]) == 1

    def test_row_level_issues_still_count_their_own_rows(self) -> None:
        frame = _frame(
            order_id=["ORD-1", "ORD-2", "ORD-3"],
            order_date=pd.to_datetime(["2024-01-10", "2024-01-20", "2024-01-30"]),
            customer_id=["CUST-1", None, None],
            quantity=pd.array([1, 1, 1], dtype="Int64"),
            unit_price=pd.array([10.0, 10.0, 10.0], dtype="Float64"),
        )
        report = validate(frame, default_validation_config())
        counts = report.issue_counts()
        required = counts[counts["issue_type"] == "missing_required"].iloc[0]
        assert required["issues"] == 2
        assert required["rows_affected"] == 2  # not the full 3 evaluated rows

    def test_rows_affected_is_zero_for_an_empty_dataset(self) -> None:
        frame = pd.DataFrame(
            {"source_row": pd.Series(dtype="int64"), "customer_id": pd.Series(dtype="string")}
        )
        report = validate(frame, default_validation_config())
        counts = report.issue_counts()
        assert report.rows_evaluated == 0
        assert (counts["rows_affected"] == 0).all()

    def test_an_empty_dataset_reports_the_error_without_inventing_rows(self) -> None:
        frame = pd.DataFrame({"source_row": pd.Series(dtype="int64"), "customer_id": pd.Series(dtype="string")})
        report = validate(frame, default_validation_config())
        assert "missing_column" in _issue_types(report)
        assert report.rows_evaluated == 0
        assert report.rows_failed == 0
        assert report.rows_passed == 0

    def test_required_field_blank(self) -> None:
        config = ValidationConfig(required_columns=("customer_id",))
        report = validate(_frame(customer_id=["CUST-1", None]), config)
        assert _issue_types(report) == {"missing_required"}
        assert report.issues["source_row"].tolist() == [3]

    def test_duplicate_business_key_flags_every_copy(self) -> None:
        config = ValidationConfig(unique_key="order_id")
        report = validate(_frame(order_id=["A", "B", "A"]), config)
        # Both copies are reported: a human has to decide which one is right.
        assert sorted(report.issues["source_row"]) == [2, 4]

    def test_a_null_key_is_a_missing_value_not_a_duplicate(self) -> None:
        config = ValidationConfig(unique_key="order_id")
        report = validate(_frame(order_id=[None, None]), config)
        assert report.issues.empty

    def test_unique_rule_is_skipped_and_reported_when_the_column_is_absent(self) -> None:
        config = ValidationConfig(unique_key="order_id")
        report = validate(_frame(quantity=[1]), config)
        assert any("unique key" in rule for rule in report.skipped_rules)

    def test_non_positive_values(self) -> None:
        config = ValidationConfig(positive_columns=("quantity",))
        report = validate(_frame(quantity=[1, 0, -2]), config)
        assert _issue_types(report) == {"non_positive"}
        assert sorted(report.issues["source_row"]) == [3, 4]

    def test_negative_values(self) -> None:
        config = ValidationConfig(non_negative_columns=("unit_price",))
        report = validate(_frame(unit_price=[10.0, -1.0, 0.0]), config)
        assert report.issues["source_row"].tolist() == [3]

    def test_out_of_range_values(self) -> None:
        config = ValidationConfig(ranges={"discount_pct": (0.0, 100.0)})
        report = validate(_frame(discount_pct=[0.0, 50.0, 150.0, -5.0]), config)
        assert sorted(report.issues["source_row"]) == [4, 5]

    def test_values_outside_the_controlled_vocabulary(self) -> None:
        config = ValidationConfig(allowed_values={"region": ("North", "South")})
        report = validate(_frame(region=["North", "Nrth", None]), config)
        assert report.issues["source_row"].tolist() == [3]
        assert report.issues["value"].tolist() == ["Nrth"]

    def test_a_null_category_is_not_an_invalid_category(self) -> None:
        config = ValidationConfig(allowed_values={"region": ("North",)})
        report = validate(_frame(region=[None]), config)
        assert report.issues.empty

    def test_outliers_are_warnings_that_do_not_reject_a_row(self) -> None:
        config = ValidationConfig(outlier_columns=("quantity",))
        report = validate(_frame(quantity=[1, 2, 3, 4, 5, 6, 7, 8, 4000]), config)
        assert _issue_types(report) == {"outlier"}
        assert report.rows_failed == 0
        assert report.rows_with_warnings == 1


class TestCoercionIntegration:
    def test_a_conversion_failure_becomes_a_validation_issue(self) -> None:
        config = ValidationConfig(numeric_columns=("quantity",), date_columns=("order_date",))
        coercions = pd.DataFrame(
            [
                {"source_row": 2, "column": "quantity", "original_value": "twelve",
                 "issue": "unparseable_number"},
                {"source_row": 3, "column": "order_date", "original_value": "not a date",
                 "issue": "unparseable_date"},
            ]
        )
        report = validate(
            _frame(quantity=[None, 1], order_date=[pd.Timestamp("2024-01-01"), pd.NaT]),
            config,
            coercions=coercions,
        )
        assert _issue_types(report) == {"invalid_number", "invalid_date"}
        # The original text is preserved; the cleaned frame only holds a null.
        assert set(report.issues["value"]) == {"twelve", "not a date"}

    def test_a_bad_value_is_not_double_reported_as_also_missing(self) -> None:
        # "twelve" is one problem, not two. Reporting it as both an invalid
        # number and a missing required field would inflate every issue count.
        config = ValidationConfig(
            required_columns=("quantity",), numeric_columns=("quantity",)
        )
        coercions = pd.DataFrame(
            [{"source_row": 2, "column": "quantity", "original_value": "twelve",
              "issue": "unparseable_number"}]
        )
        report = validate(_frame(quantity=[None]), config, coercions=coercions)
        assert _issue_types(report) == {"invalid_number"}
        assert len(report.issues) == 1

    def test_a_genuinely_blank_required_field_is_still_reported(self) -> None:
        config = ValidationConfig(
            required_columns=("quantity",), numeric_columns=("quantity",)
        )
        coercions = pd.DataFrame(
            [{"source_row": 2, "column": "quantity", "original_value": "twelve",
              "issue": "unparseable_number"}]
        )
        report = validate(_frame(quantity=[None, None]), config, coercions=coercions)
        assert set(report.issues["issue_type"]) == {"invalid_number", "missing_required"}


class TestReportSplits:
    @pytest.fixture
    def report(self) -> object:
        config = ValidationConfig(
            required_columns=("customer_id",),
            positive_columns=("quantity",),
            outlier_columns=("quantity",),
        )
        frame = _frame(
            customer_id=["A", None, "C", "D", "E", "F", "G", "H", "I"],
            quantity=[1, 2, 3, 4, 5, 6, 7, 8, 4000],
        )
        return validate(frame, config)

    def test_failing_rows_are_separated_not_deleted(self, report: object) -> None:
        assert report.rows_evaluated == 9  # type: ignore[attr-defined]
        assert report.rows_failed == 1  # type: ignore[attr-defined]
        assert report.rows_passed == 8  # type: ignore[attr-defined]
        assert len(report.passing) + len(report.failing) == report.rows_evaluated  # type: ignore[attr-defined]

    def test_rejected_rows_carry_the_reason(self, report: object) -> None:
        failing = report.failing  # type: ignore[attr-defined]
        assert "customer_id: missing_required" in failing.loc[0, "dq_issues"]
        assert failing.loc[0, "dq_issue_count"] == 1

    def test_a_warning_alone_never_rejects_a_row(self, report: object) -> None:
        # The 4000-quantity row is flagged but still passes.
        passing = report.passing  # type: ignore[attr-defined]
        assert 10 in passing["source_row"].tolist()

    def test_passing_strict_removes_warned_rows(self, report: object) -> None:
        strict = report.passing_strict  # type: ignore[attr-defined]
        assert len(strict) == len(report.passing) - 1  # type: ignore[attr-defined]
        assert 10 not in strict["source_row"].tolist()

    def test_pass_rate_matches_the_split(self, report: object) -> None:
        expected = report.rows_passed / report.rows_evaluated * 100  # type: ignore[attr-defined]
        assert report.pass_rate == pytest.approx(expected)  # type: ignore[attr-defined]


class TestAggregates:
    def test_issue_counts_agree_with_the_ledger(self, messy_csv_result: object) -> None:
        report = messy_csv_result.validation  # type: ignore[attr-defined]
        counts = report.issue_counts()
        assert int(counts["issues"].sum()) == len(report.issues)

    def test_issues_by_column_agree_with_the_ledger(self, messy_csv_result: object) -> None:
        report = messy_csv_result.validation  # type: ignore[attr-defined]
        assert int(report.issues_by_column()["issues"].sum()) == len(report.issues)

    def test_error_and_warning_counts_partition_the_ledger(self, messy_csv_result: object) -> None:
        report = messy_csv_result.validation  # type: ignore[attr-defined]
        assert report.error_count + report.warning_count == len(report.issues)

    def test_every_reported_severity_comes_from_the_catalogue(
        self, messy_csv_result: object
    ) -> None:
        report = messy_csv_result.validation  # type: ignore[attr-defined]
        for issue_type, severity in zip(
            report.issues["issue_type"], report.issues["severity"], strict=True
        ):
            assert ISSUE_SEVERITY[issue_type] == severity

    def test_example_failures_are_errors_only(self, messy_csv_result: object) -> None:
        report = messy_csv_result.validation  # type: ignore[attr-defined]
        assert set(report.example_failures(50)["severity"]) <= {"error"}

    def test_empty_aggregates_have_the_documented_shape(self) -> None:
        report = validate(_frame(order_id=["A"]), ValidationConfig())
        assert report.issues.empty
        assert list(report.issue_counts().columns) == [
            "issue_type", "severity", "issues", "rows_affected", "description"
        ]
        assert report.issues_by_column().empty

    def test_dict_form_reports_the_headline_numbers(self, messy_csv_result: object) -> None:
        payload = messy_csv_result.validation.to_dict()  # type: ignore[attr-defined]
        assert payload["rows_evaluated"] == messy_csv_result.validation.rows_evaluated  # type: ignore[attr-defined]
        assert payload["rows_passed"] + payload["rows_failed"] == payload["rows_evaluated"]


class TestRuleSummary:
    def test_lists_every_rule(self) -> None:
        summary = rule_summary_frame(default_validation_config())
        assert len(summary) == 10
        assert set(summary.columns) == {"rule", "columns", "detail", "applied"}

    def test_marks_rules_whose_columns_are_absent_as_not_applied(self) -> None:
        summary = rule_summary_frame(
            default_validation_config(), pd.DataFrame(columns=["source_row", "order_id"])
        )
        applied = dict(zip(summary["rule"], summary["applied"], strict=True))
        assert applied["Unique business key"] is True
        assert applied["Value ranges"] is False


class TestAgainstTheSample:
    def test_the_sample_exercises_every_issue_type(self, messy_csv_result: object) -> None:
        # The demo file is only convincing if it actually triggers every rule.
        found = set(messy_csv_result.validation.issues["issue_type"])  # type: ignore[attr-defined]
        expected = set(ISSUE_SEVERITY) - {"missing_column", "missing_optional_column"}
        assert expected <= found

    def test_validation_is_deterministic(self, messy_csv_source: object) -> None:
        config = default_validation_config()
        first = normalize(messy_csv_source.frame)  # type: ignore[attr-defined]
        second = normalize(messy_csv_source.frame)  # type: ignore[attr-defined]
        left = validate(first.frame, config, coercions=first.coercions)
        right = validate(second.frame, config, coercions=second.coercions)
        pd.testing.assert_frame_equal(left.issues, right.issues)
