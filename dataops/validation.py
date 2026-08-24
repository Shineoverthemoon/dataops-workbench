"""Declarative data-quality rule engine.

The engine turns a :class:`~dataops.schema.ValidationConfig` into a row-level
**issue ledger**: one row per (record, column, problem). Everything the UI shows
— pass rate, issue counts, example failures, the rejected-records export — is a
view over that single ledger, so the numbers can never disagree with each other.

Failing records are never dropped. They are separated so a human can fix them,
and they are exported alongside the reason they failed.

Issues come at two levels. Most are row-level. A few are dataset-level and carry
no ``source_row``: a required canonical column being absent is one, and it blocks
every record, because no row can be checked against a schema that is missing a
required field. Missing *optional* columns stay warnings and never block.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from dataops.schema import (
    COLUMN_SPECS,
    ISSUE_DESCRIPTIONS,
    ISSUE_SEVERITY,
    ValidationConfig,
    business_columns,
)

ISSUE_COLUMNS: tuple[str, ...] = (
    "source_row",
    "key",
    "column",
    "issue_type",
    "severity",
    "value",
    "detail",
)

#: How a coercion-ledger entry is reported as a validation issue.
_COERCION_TO_ISSUE: dict[str, tuple[str, str]] = {
    "unparseable_date": ("invalid_date", "Could not be read as a date in any supported format."),
    "unparseable_number": ("invalid_number", "Could not be read as a number."),
    "non_integer": ("invalid_number", "Whole number expected but a fractional value was supplied."),
}

#: Minimum sample size before the IQR outlier rule is meaningful.
MIN_ROWS_FOR_OUTLIERS = 8


@dataclass
class ValidationReport:
    """Outcome of running a rule set over one dataframe."""

    issues: pd.DataFrame
    rows_evaluated: int
    rows_passed: int
    rows_failed: int
    rows_with_warnings: int
    pass_rate: float
    missing_columns: list[str] = field(default_factory=list)
    skipped_rules: list[str] = field(default_factory=list)
    passing: pd.DataFrame = field(default_factory=pd.DataFrame)
    failing: pd.DataFrame = field(default_factory=pd.DataFrame)
    config: ValidationConfig | None = None
    warning_row_labels: list[object] = field(default_factory=list)

    @property
    def passing_strict(self) -> pd.DataFrame:
        """Passing rows minus those carrying a warning (e.g. flagged outliers).

        Analysts routinely quote headline numbers excluding values they have
        flagged for review, so the app offers this as the default KPI basis and
        always discloses how many rows it removed.
        """
        if not self.warning_row_labels or "source_row" not in self.passing.columns:
            return self.passing
        keep = ~self.passing["source_row"].isin(self.warning_row_labels)
        return self.passing.loc[keep.to_numpy(dtype=bool)].reset_index(drop=True)

    @property
    def error_count(self) -> int:
        if self.issues.empty:
            return 0
        return int((self.issues["severity"] == "error").sum())

    @property
    def warning_count(self) -> int:
        if self.issues.empty:
            return 0
        return int((self.issues["severity"] == "warning").sum())

    def issue_counts(self) -> pd.DataFrame:
        """Issue totals by type, ordered most frequent first.

        A dataset-level issue carries no ``source_row``, so counting distinct
        source rows would report it as affecting none. It is a property of the
        file: an absent column is missing from every record, so it affects every
        evaluated row. The ledger itself is untouched — this only changes how the
        existing single entry is summarised.
        """
        columns = ["issue_type", "severity", "issues", "rows_affected", "description"]
        if self.issues.empty:
            return pd.DataFrame(columns=columns)
        working = self.issues.assign(
            _dataset_level=self.issues["source_row"].map(_is_dataset_level)
        )
        grouped = (
            working.groupby(["issue_type", "severity"], dropna=False)
            .agg(
                issues=("issue_type", "size"),
                rows_affected=("source_row", "nunique"),
                _dataset_level=("_dataset_level", "any"),
            )
            .reset_index()
        )
        # An empty dataset has no evaluated rows, so this correctly stays 0.
        grouped.loc[grouped["_dataset_level"], "rows_affected"] = self.rows_evaluated
        grouped["description"] = grouped["issue_type"].map(ISSUE_DESCRIPTIONS).fillna("")
        return grouped.sort_values(["issues", "issue_type"], ascending=[False, True])[
            columns
        ].reset_index(drop=True)

    def issues_by_column(self) -> pd.DataFrame:
        columns = ["column", "issues", "rows_affected"]
        if self.issues.empty:
            return pd.DataFrame(columns=columns)
        grouped = (
            self.issues.groupby("column", dropna=False)
            .agg(issues=("column", "size"), rows_affected=("source_row", "nunique"))
            .reset_index()
            .sort_values("issues", ascending=False)
        )
        return grouped[columns].reset_index(drop=True)

    def example_failures(self, limit: int = 10) -> pd.DataFrame:
        errors = self.issues[self.issues["severity"] == "error"] if not self.issues.empty else self.issues
        return errors.head(limit).reset_index(drop=True)

    def to_dict(self) -> dict[str, object]:
        return {
            "rows_evaluated": self.rows_evaluated,
            "rows_passed": self.rows_passed,
            "rows_failed": self.rows_failed,
            "rows_with_warnings": self.rows_with_warnings,
            "pass_rate_pct": round(self.pass_rate, 2),
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "missing_columns": list(self.missing_columns),
            "skipped_rules": list(self.skipped_rules),
            "issue_counts": self.issue_counts().to_dict(orient="records"),
        }


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _format_value(value: object) -> str:
    if value is None or value is pd.NA:
        return ""
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()
    try:
        if pd.isna(value):  # type: ignore[arg-type]
            return ""
    except (TypeError, ValueError):
        pass
    return str(value)


class _IssueCollector:
    """Accumulates issue rows and knows how to label them with the business key."""

    def __init__(self, frame: pd.DataFrame, key_column: str | None) -> None:
        self._frame = frame
        self._rows: list[dict[str, object]] = []
        self._source_rows = (
            frame["source_row"].tolist() if "source_row" in frame.columns else list(frame.index)
        )
        self._keys = (
            frame[key_column].tolist()
            if key_column and key_column in frame.columns
            else [""] * len(frame)
        )
        self._key_by_source_row = {
            row: _format_value(k) for row, k in zip(self._source_rows, self._keys, strict=True)
        }

    def add_by_source_row(
        self, source_row: object, column: str, issue_type: str, detail: str, value: object
    ) -> None:
        """Record an issue located by spreadsheet row rather than frame position."""
        self._rows.append(
            {
                "source_row": source_row,
                "key": self._key_by_source_row.get(source_row, ""),
                "column": column,
                "issue_type": issue_type,
                "severity": ISSUE_SEVERITY.get(issue_type, "error"),
                "value": _format_value(value),
                "detail": detail,
            }
        )

    def add_dataset(self, column: str, issue_type: str, detail: str) -> None:
        self._rows.append(
            {
                "source_row": pd.NA,
                "key": "",
                "column": column,
                "issue_type": issue_type,
                "severity": ISSUE_SEVERITY.get(issue_type, "error"),
                "value": "",
                "detail": detail,
            }
        )

    def add_mask(
        self,
        mask: pd.Series[bool],
        column: str,
        issue_type: str,
        detail: str,
        values: pd.Series | None = None,
    ) -> None:
        if mask is None or not bool(mask.any()):
            return
        source = values if values is not None else self._frame.get(column)
        severity = ISSUE_SEVERITY.get(issue_type, "error")
        for position in np.flatnonzero(mask.to_numpy(dtype=bool)):
            self._rows.append(
                {
                    "source_row": self._source_rows[position],
                    "key": _format_value(self._keys[position]),
                    "column": column,
                    "issue_type": issue_type,
                    "severity": severity,
                    "value": "" if source is None else _format_value(source.iloc[position]),
                    "detail": detail,
                }
            )

    def add_row(
        self, position: int, column: str, issue_type: str, detail: str, value: object
    ) -> None:
        self._rows.append(
            {
                "source_row": self._source_rows[position],
                "key": _format_value(self._keys[position]),
                "column": column,
                "issue_type": issue_type,
                "severity": ISSUE_SEVERITY.get(issue_type, "error"),
                "value": _format_value(value),
                "detail": detail,
            }
        )

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self._rows, columns=list(ISSUE_COLUMNS))


def _is_dataset_level(source_row: object) -> bool:
    """True when an issue carries no source row, i.e. it describes the dataset.

    The missing marker has to be recognised in every spelling it can arrive in:
    ``add_dataset`` writes ``pd.NA``, but a round trip through ``DataFrame`` and
    ``to_dict`` can hand it back as ``None`` or as a float ``NaN`` depending on
    the column's inferred dtype.
    """
    if source_row is None or source_row is pd.NA:
        return True
    try:
        return bool(pd.isna(source_row))
    except (TypeError, ValueError):  # pragma: no cover - array-like values
        return False


def _numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype("Float64")


def iqr_outlier_mask(series: pd.Series, multiplier: float = 3.0) -> tuple[pd.Series, float, float]:
    """Boolean mask of values outside ``[Q1 - k*IQR, Q3 + k*IQR]``.

    Returns ``(mask, lower_bound, upper_bound)``. When the sample is too small or
    the interquartile range collapses to zero, an all-false mask is returned so
    the rule simply does not fire.
    """
    values = _numeric(series)
    valid = values.dropna()
    empty = pd.Series(False, index=series.index)
    if len(valid) < MIN_ROWS_FOR_OUTLIERS:
        return empty, float("nan"), float("nan")

    numeric_valid = valid.astype("float64")
    q1 = float(numeric_valid.quantile(0.25))
    q3 = float(numeric_valid.quantile(0.75))
    iqr = q3 - q1
    if iqr <= 0:
        return empty, float("nan"), float("nan")

    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr
    mask = ((values < lower) | (values > upper)).fillna(False)
    return mask.astype(bool), lower, upper


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #
def validate(
    frame: pd.DataFrame,
    config: ValidationConfig,
    *,
    coercions: pd.DataFrame | None = None,
) -> ValidationReport:
    """Run ``config`` over ``frame`` and return the issue ledger and splits.

    ``coercions`` is the ledger produced by :func:`dataops.normalization.normalize`.
    Passing it lets the report distinguish "the cell was blank" from "the cell
    held ``twelve`` and could not be converted", which the cleaned frame alone
    cannot express.
    """
    collector = _IssueCollector(frame, config.unique_key)
    skipped: list[str] = []
    missing_columns: list[str] = []
    coerced_cells: set[tuple[object, str]] = set()

    # Rule: schema completeness -------------------------------------------- #
    for column in config.expected_columns:
        if column not in frame.columns:
            missing_columns.append(column)
            spec = COLUMN_SPECS.get(column)
            required = bool(spec and spec.required)
            collector.add_dataset(
                column,
                "missing_column" if required else "missing_optional_column",
                f"Expected column {column!r} was not found in the source data.",
            )

    # Rule: conversion failures (from the normalisation ledger) ------------- #
    if coercions is not None and not coercions.empty:
        reportable = set(config.date_columns) | set(config.numeric_columns)
        for record in coercions.to_dict(orient="records"):
            column = str(record["column"])
            if reportable and column not in reportable:
                continue
            issue_type, detail = _COERCION_TO_ISSUE.get(
                str(record["issue"]), ("invalid_number", "Value could not be converted.")
            )
            coerced_cells.add((record["source_row"], column))
            collector.add_by_source_row(
                record["source_row"], column, issue_type, detail, record["original_value"]
            )

    # Rule: required fields -------------------------------------------------- #
    for column in config.required_columns:
        if column not in frame.columns:
            continue
        mask = frame[column].isna()
        if coerced_cells and "source_row" in frame.columns:
            already = frame["source_row"].map(lambda r, c=column: (r, c) in coerced_cells)
            mask = mask & ~already.astype(bool)
        collector.add_mask(
            mask, column, "missing_required", f"{column} is required but no value was supplied."
        )

    # Rule: unique business key --------------------------------------------- #
    key = config.unique_key
    if key and key in frame.columns:
        keys = frame[key]
        duplicated = keys.duplicated(keep=False) & keys.notna()
        collector.add_mask(
            duplicated,
            key,
            "duplicate_key",
            f"{key} must be unique but this value appears on more than one row.",
        )
    elif key:
        skipped.append(f"unique key ({key}) — column not present")

    # Rule: positive / non-negative / range ---------------------------------- #
    for column in config.positive_columns:
        if column not in frame.columns:
            continue
        values = _numeric(frame[column])
        collector.add_mask(
            (values <= 0).fillna(False).astype(bool),
            column,
            "non_positive",
            f"{column} must be greater than zero.",
            values,
        )

    for column in config.non_negative_columns:
        if column not in frame.columns:
            continue
        values = _numeric(frame[column])
        collector.add_mask(
            (values < 0).fillna(False).astype(bool),
            column,
            "negative",
            f"{column} must not be negative.",
            values,
        )

    for column, (low, high) in config.ranges.items():
        if column not in frame.columns:
            continue
        values = _numeric(frame[column])
        collector.add_mask(
            ((values < low) | (values > high)).fillna(False).astype(bool),
            column,
            "out_of_range",
            f"{column} must be between {low:g} and {high:g}.",
            values,
        )

    # Rule: controlled vocabularies ------------------------------------------ #
    for column, allowed in config.allowed_values.items():
        if column not in frame.columns:
            continue
        values = frame[column]
        mask = values.notna() & ~values.astype("string").isin(list(allowed))
        collector.add_mask(
            mask.fillna(False).astype(bool),
            column,
            "invalid_category",
            f"{column} must be one of: {', '.join(allowed)}.",
            values,
        )

    # Rule: outliers ---------------------------------------------------------- #
    for column in config.outlier_columns:
        if column not in frame.columns:
            skipped.append(f"outlier detection ({column}) — column not present")
            continue
        mask, low, high = iqr_outlier_mask(frame[column], config.outlier_iqr_multiplier)
        if not bool(mask.any()):
            continue
        collector.add_mask(
            mask,
            column,
            "outlier",
            f"Outside the expected range {low:,.2f} to {high:,.2f} "
            f"({config.outlier_iqr_multiplier:g}x IQR); worth a human check.",
            _numeric(frame[column]),
        )

    issues = collector.frame()
    return _build_report(frame, issues, config, missing_columns, skipped)


def _build_report(
    frame: pd.DataFrame,
    issues: pd.DataFrame,
    config: ValidationConfig,
    missing_columns: list[str],
    skipped: list[str],
) -> ValidationReport:
    rows_evaluated = len(frame)
    row_labels = frame["source_row"] if "source_row" in frame.columns else pd.Series(frame.index)

    error_rows: set[object] = set()
    warning_rows: set[object] = set()
    summaries: dict[object, list[str]] = {}

    # Dataset-level errors describe the file as a whole, so they carry no
    # source_row. A required canonical column being absent is the only one, and
    # it blocks every record: no row can be validated against a schema that is
    # missing a required field, and calling rows "passing" while an error sits in
    # the ledger would make the report contradict itself. Missing *optional*
    # columns are warnings and deliberately do not block — the public API source
    # supplies no region, channel or status and must still validate.
    blocking_dataset_issues: list[str] = []

    if not issues.empty:
        for record in issues.to_dict(orient="records"):
            row = record["source_row"]
            label = f"{record['column']}: {record['issue_type']}"
            if _is_dataset_level(row):
                if record["severity"] == "error":
                    blocking_dataset_issues.append(label)
                continue
            if record["severity"] == "error":
                error_rows.add(row)
            else:
                warning_rows.add(row)
            summaries.setdefault(row, []).append(label)

    if blocking_dataset_issues and rows_evaluated:
        failing_mask = pd.Series(True, index=frame.index)
    elif error_rows:
        failing_mask = row_labels.isin(list(error_rows))
    else:
        failing_mask = pd.Series(False, index=frame.index)

    failing = frame.loc[failing_mask.to_numpy(dtype=bool)].copy()
    passing = frame.loc[~failing_mask.to_numpy(dtype=bool)].copy()

    if not failing.empty:
        labels = failing["source_row"] if "source_row" in failing.columns else failing.index
        # The dataset-level reason is repeated on each rejected row so the
        # exported CSV explains itself without a second lookup, while the ledger
        # still holds exactly one row per dataset-level problem.
        failing["dq_issues"] = [
            " | ".join([*blocking_dataset_issues, *summaries.get(r, [])]) for r in labels
        ]
        failing["dq_issue_count"] = [
            len(blocking_dataset_issues) + len(summaries.get(r, [])) for r in labels
        ]
    else:
        failing = failing.assign(dq_issues=pd.Series(dtype="string"), dq_issue_count=pd.Series(dtype="Int64"))

    rows_failed = len(failing)
    rows_passed = rows_evaluated - rows_failed
    pass_rate = (rows_passed / rows_evaluated * 100) if rows_evaluated else 0.0

    # Nothing passed, so nothing "passed with a warning" either.
    warning_only = set() if blocking_dataset_issues else warning_rows - error_rows

    return ValidationReport(
        issues=issues.reset_index(drop=True),
        rows_evaluated=rows_evaluated,
        rows_passed=rows_passed,
        rows_failed=rows_failed,
        rows_with_warnings=len(warning_only),
        pass_rate=pass_rate,
        missing_columns=missing_columns,
        skipped_rules=skipped,
        passing=passing.reset_index(drop=True),
        failing=failing.reset_index(drop=True),
        config=config,
        warning_row_labels=sorted(warning_only, key=str),
    )


def rule_summary_frame(config: ValidationConfig, frame: pd.DataFrame | None = None) -> pd.DataFrame:
    """Human-readable listing of the active rules, for the UI and the report."""
    available = set(business_columns(frame.columns)) if frame is not None else None
    rows: list[dict[str, object]] = []

    def add(rule: str, columns: tuple[str, ...] | list[str], detail: str) -> None:
        applicable = [c for c in columns if available is None or c in available]
        rows.append(
            {
                "rule": rule,
                "columns": ", ".join(columns) if columns else "—",
                "detail": detail,
                "applied": bool(applicable) or not columns,
            }
        )

    add("Schema completeness", config.expected_columns, "Every canonical column must be present.")
    add("Required fields", config.required_columns, "Must not be blank.")
    add(
        "Unique business key",
        (config.unique_key,) if config.unique_key else (),
        "No value may appear on more than one row.",
    )
    add("Date parseability", config.date_columns, "Must parse with a supported date format.")
    add("Numeric parseability", config.numeric_columns, "Must parse as a number.")
    add("Positive values", config.positive_columns, "Must be greater than zero.")
    add("Non-negative values", config.non_negative_columns, "Must not be negative.")
    add(
        "Value ranges",
        tuple(config.ranges),
        "; ".join(f"{c} in [{lo:g}, {hi:g}]" for c, (lo, hi) in config.ranges.items()) or "—",
    )
    add("Allowed categories", tuple(config.allowed_values), "Must match the controlled vocabulary.")
    add(
        "Outlier detection",
        config.outlier_columns,
        f"Flags values beyond {config.outlier_iqr_multiplier:g}x the interquartile range (warning only).",
    )
    return pd.DataFrame(rows, columns=["rule", "columns", "detail", "applied"])
