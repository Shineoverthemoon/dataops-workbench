"""Dataset and column level profiling.

Profiling answers the first question anyone asks about an unfamiliar file:
how big is it, what is in it, and how much of it is missing. It is run twice by
the pipeline — once on the raw upload and once after cleaning — so the UI can
show the before/after difference.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from dataops.normalization import is_null_token
from dataops.schema import business_columns

#: Categorical columns with more distinct values than this are summarised by
#: count only; listing them would be noise rather than insight.
MAX_CATEGORY_VALUES = 25
TOP_VALUES = 5


@dataclass(frozen=True)
class ColumnProfile:
    column: str
    dtype: str
    non_null: int
    missing: int
    missing_pct: float
    unique: int
    top_values: tuple[tuple[str, int], ...] = ()
    minimum: float | None = None
    maximum: float | None = None
    mean: float | None = None
    median: float | None = None
    std: float | None = None

    def top_values_text(self) -> str:
        return ", ".join(f"{value} ({count})" for value, count in self.top_values)


@dataclass
class DatasetProfile:
    row_count: int
    column_count: int
    total_cells: int
    missing_cells: int
    missing_pct: float
    duplicate_rows: int
    duplicate_row_pct: float
    columns: list[ColumnProfile] = field(default_factory=list)

    def to_frame(self) -> pd.DataFrame:
        """Column-level profile as a display/export ready table."""
        rows = [
            {
                "column": c.column,
                "inferred_type": c.dtype,
                "non_null": c.non_null,
                "missing": c.missing,
                "missing_%": round(c.missing_pct, 2),
                "unique": c.unique,
                "min": c.minimum,
                "max": c.maximum,
                "mean": None if c.mean is None else round(c.mean, 2),
                "median": None if c.median is None else round(c.median, 2),
                "std": None if c.std is None else round(c.std, 2),
                "top_values": c.top_values_text(),
            }
            for c in self.columns
        ]
        return pd.DataFrame(
            rows,
            columns=[
                "column",
                "inferred_type",
                "non_null",
                "missing",
                "missing_%",
                "unique",
                "min",
                "max",
                "mean",
                "median",
                "std",
                "top_values",
            ],
        )

    def summary_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {"metric": "Rows", "value": self.row_count},
                {"metric": "Columns", "value": self.column_count},
                {"metric": "Total cells", "value": self.total_cells},
                {"metric": "Missing cells", "value": self.missing_cells},
                {"metric": "Missing %", "value": round(self.missing_pct, 2)},
                {"metric": "Exact duplicate rows", "value": self.duplicate_rows},
                {"metric": "Duplicate rows %", "value": round(self.duplicate_row_pct, 2)},
            ],
            columns=["metric", "value"],
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "row_count": self.row_count,
            "column_count": self.column_count,
            "total_cells": self.total_cells,
            "missing_cells": self.missing_cells,
            "missing_pct": round(self.missing_pct, 4),
            "duplicate_rows": self.duplicate_rows,
            "columns": [
                {
                    "column": c.column,
                    "inferred_type": c.dtype,
                    "non_null": c.non_null,
                    "missing": c.missing,
                    "unique": c.unique,
                }
                for c in self.columns
            ],
        }


def _friendly_dtype(series: pd.Series) -> str:
    if pd.api.types.is_datetime64_any_dtype(series):
        return "date"
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_integer_dtype(series):
        return "integer"
    if pd.api.types.is_float_dtype(series):
        return "decimal"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    return "text"


def _numeric_stats(series: pd.Series) -> dict[str, float | None]:
    numeric = pd.to_numeric(series, errors="coerce").astype("Float64").dropna()
    if numeric.empty:
        return {"minimum": None, "maximum": None, "mean": None, "median": None, "std": None}
    values = numeric.astype("float64")
    return {
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "mean": float(values.mean()),
        "median": float(values.median()),
        "std": float(values.std()) if len(values) > 1 else 0.0,
    }


def profile_column(series: pd.Series, name: str) -> ColumnProfile:
    total = len(series)
    missing = int(series.isna().sum())
    non_null = total - missing
    unique = int(series.nunique(dropna=True))
    dtype = _friendly_dtype(series)

    stats: dict[str, float | None] = {
        "minimum": None,
        "maximum": None,
        "mean": None,
        "median": None,
        "std": None,
    }
    top: tuple[tuple[str, int], ...] = ()

    if dtype in {"integer", "decimal", "numeric"}:
        stats = _numeric_stats(series)
    elif dtype == "date":
        valid = series.dropna()
        if not valid.empty:
            first = pd.Timestamp(valid.min()).date()
            last = pd.Timestamp(valid.max()).date()
            top = ((f"{first} to {last}", non_null),)
    elif non_null and unique <= MAX_CATEGORY_VALUES:
        counts = series.dropna().astype("string").value_counts().head(TOP_VALUES)
        top = tuple((str(value), int(count)) for value, count in counts.items())

    return ColumnProfile(
        column=name,
        dtype=dtype,
        non_null=non_null,
        missing=missing,
        missing_pct=(missing / total * 100) if total else 0.0,
        unique=unique,
        top_values=top,
        **stats,  # type: ignore[arg-type]
    )


def _blank_aware(frame: pd.DataFrame) -> pd.DataFrame:
    """Treat null spellings ('', 'N/A', '-') as missing for profiling purposes.

    Raw CSV columns arrive as strings where "missing" is an empty string, so
    without this the before/after missing-value comparison would be meaningless.
    """
    result = frame.copy()
    for column in result.columns:
        if result[column].dtype == object or pd.api.types.is_string_dtype(result[column]):
            result[column] = result[column].map(lambda v: pd.NA if is_null_token(v) else v)
    return result


def profile_dataframe(frame: pd.DataFrame) -> DatasetProfile:
    """Summarise a dataframe. Pipeline bookkeeping columns are ignored."""
    columns = business_columns(frame.columns)
    subject = _blank_aware(frame[columns]) if columns else frame.iloc[:, :0]

    row_count = len(subject)
    column_count = len(columns)
    total_cells = row_count * column_count
    missing_cells = int(subject.isna().sum().sum()) if column_count else 0
    duplicates = (
        int(subject.astype("string").duplicated(keep="first").sum())
        if column_count and row_count
        else 0
    )

    return DatasetProfile(
        row_count=row_count,
        column_count=column_count,
        total_cells=total_cells,
        missing_cells=missing_cells,
        missing_pct=(missing_cells / total_cells * 100) if total_cells else 0.0,
        duplicate_rows=duplicates,
        duplicate_row_pct=(duplicates / row_count * 100) if row_count else 0.0,
        columns=[profile_column(subject[c], str(c)) for c in columns],
    )
