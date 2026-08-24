"""Key-based reconciliation between two snapshots of the same dataset.

This is the "which rows changed between last month's export and this one?"
question that turns up constantly in operations and finance work. The answer is
split four ways — only in current, only in comparison, changed, unchanged — plus
a field-level diff so a human can see exactly what moved.

The comparison is deterministic: keys are compared as trimmed strings, numbers
with a relative tolerance, dates at day granularity, and two nulls are equal.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from dataops.schema import DERIVED_COLUMNS, business_columns

#: Relative tolerance when comparing numbers, so 10.00 and 10.000000001 match.
FLOAT_TOLERANCE = 1e-9

#: Columns skipped by default when the caller does not name a column set.
#: Revenue is a function of quantity, price and discount, so comparing it as
#: well would report the same change three or four times over.
DEFAULT_EXCLUDED_COLUMNS: frozenset[str] = frozenset(DERIVED_COLUMNS)


class ReconciliationError(ValueError):
    """Raised when the two datasets cannot be compared at all."""


@dataclass
class ReconciliationResult:
    key: str
    compared_columns: list[str]
    only_in_current: pd.DataFrame
    only_in_comparison: pd.DataFrame
    changed: pd.DataFrame
    unchanged: pd.DataFrame
    changes: pd.DataFrame
    duplicate_keys_current: list[str] = field(default_factory=list)
    duplicate_keys_comparison: list[str] = field(default_factory=list)
    null_keys_current: int = 0
    null_keys_comparison: int = 0
    warnings: list[str] = field(default_factory=list)

    @property
    def counts(self) -> dict[str, int]:
        return {
            "only_in_current": len(self.only_in_current),
            "only_in_comparison": len(self.only_in_comparison),
            "changed": len(self.changed),
            "unchanged": len(self.unchanged),
            "field_changes": len(self.changes),
        }

    def summary_frame(self) -> pd.DataFrame:
        counts = self.counts
        return pd.DataFrame(
            [
                {
                    "bucket": "Only in current",
                    "records": counts["only_in_current"],
                    "meaning": "Present in the current dataset, absent from the comparison file.",
                },
                {
                    "bucket": "Only in comparison",
                    "records": counts["only_in_comparison"],
                    "meaning": "Present in the comparison file, absent from the current dataset.",
                },
                {
                    "bucket": "Changed",
                    "records": counts["changed"],
                    "meaning": f"Same {self.key}, at least one compared field differs.",
                },
                {
                    "bucket": "Unchanged",
                    "records": counts["unchanged"],
                    "meaning": f"Same {self.key}, every compared field matches.",
                },
                {
                    "bucket": "Field-level changes",
                    "records": counts["field_changes"],
                    "meaning": "Individual cells that differ across all changed records.",
                },
            ],
            columns=["bucket", "records", "meaning"],
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "key": self.key,
            "compared_columns": list(self.compared_columns),
            "counts": self.counts,
            "duplicate_keys_current": list(self.duplicate_keys_current),
            "duplicate_keys_comparison": list(self.duplicate_keys_comparison),
            "null_keys_current": self.null_keys_current,
            "null_keys_comparison": self.null_keys_comparison,
            "warnings": list(self.warnings),
        }


# --------------------------------------------------------------------------- #
# Value comparison
# --------------------------------------------------------------------------- #
def _is_null(value: object) -> bool:
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):  # pragma: no cover - array-like values
        return False


def _as_number(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return None if pd.isna(number) else number


def values_equal(left: object, right: object, tolerance: float = FLOAT_TOLERANCE) -> bool:
    """Compare two cells the way a person would when eyeballing two exports."""
    left_null, right_null = _is_null(left), _is_null(right)
    if left_null and right_null:
        return True
    if left_null or right_null:
        return False

    if isinstance(left, (pd.Timestamp,)) or isinstance(right, (pd.Timestamp,)):
        try:
            return pd.Timestamp(left).normalize() == pd.Timestamp(right).normalize()
        except (TypeError, ValueError):
            return str(left) == str(right)

    left_number, right_number = _as_number(left), _as_number(right)
    if left_number is not None and right_number is not None:
        scale = max(1.0, abs(left_number), abs(right_number))
        return abs(left_number - right_number) <= tolerance * scale

    return str(left).strip() == str(right).strip()


def _display(value: object) -> str:
    if _is_null(value):
        return ""
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()
    return str(value)


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #
def _prepare(frame: pd.DataFrame, key: str, label: str) -> tuple[pd.DataFrame, list[str], int]:
    """Index by trimmed string key; report null and duplicate keys."""
    working = frame.copy()
    keys = working[key].astype("string").str.strip()
    null_mask = keys.isna() | (keys == "")
    null_count = int(null_mask.sum())
    working = working.loc[~null_mask.to_numpy(dtype=bool)].copy()
    keys = keys.loc[~null_mask.to_numpy(dtype=bool)]

    duplicated = keys.duplicated(keep="first")
    duplicate_keys = sorted({str(k) for k in keys[keys.duplicated(keep=False)].tolist()})
    working = working.loc[~duplicated.to_numpy(dtype=bool)].copy()
    working[key] = keys.loc[~duplicated.to_numpy(dtype=bool)]
    working = working.set_index(key, drop=False)
    working.index.name = f"_{label}_key"
    return working, duplicate_keys, null_count


def reconcile(
    current: pd.DataFrame,
    comparison: pd.DataFrame,
    *,
    key: str,
    columns: list[str] | None = None,
    tolerance: float = FLOAT_TOLERANCE,
) -> ReconciliationResult:
    """Diff two dataframes on ``key``.

    ``current`` is treated as the newer snapshot, so "only in current" reads as
    added records and "only in comparison" as removed ones.
    """
    for name, frame in (("current", current), ("comparison", comparison)):
        if key not in frame.columns:
            raise ReconciliationError(
                f"Key column {key!r} is not present in the {name} dataset. "
                f"Available columns: {', '.join(map(str, frame.columns)) or 'none'}"
            )

    warnings: list[str] = []
    left, dup_left, null_left = _prepare(current, key, "current")
    right, dup_right, null_right = _prepare(comparison, key, "comparison")

    if dup_left:
        warnings.append(
            f"{len(dup_left)} duplicate key(s) in the current dataset; the first row of each "
            f"was used: {', '.join(dup_left[:5])}{'...' if len(dup_left) > 5 else ''}"
        )
    if dup_right:
        warnings.append(
            f"{len(dup_right)} duplicate key(s) in the comparison dataset; the first row of each "
            f"was used: {', '.join(dup_right[:5])}{'...' if len(dup_right) > 5 else ''}"
        )
    if null_left or null_right:
        warnings.append(
            f"Rows with a blank {key} were excluded from the comparison "
            f"({null_left} current, {null_right} comparison)."
        )

    if columns is None:
        right_columns = set(business_columns(right.columns))
        shared = [
            c
            for c in business_columns(left.columns)
            if c != key and c in right_columns and c not in DEFAULT_EXCLUDED_COLUMNS
        ]
        only_left = sorted(
            set(business_columns(left.columns))
            - set(right.columns)
            - {key}
            - DEFAULT_EXCLUDED_COLUMNS
        )
        only_right = sorted(
            set(business_columns(right.columns))
            - set(left.columns)
            - {key}
            - DEFAULT_EXCLUDED_COLUMNS
        )
        if only_left or only_right:
            warnings.append(
                "Columns present in only one dataset were skipped: "
                + ", ".join(sorted(only_left + only_right))
            )
    else:
        shared = [c for c in columns if c in left.columns and c in right.columns and c != key]
    if not shared:
        warnings.append(
            "No shared non-key columns, so every matching key is reported as unchanged."
        )

    left_keys = list(left.index)
    right_keys = list(right.index)
    left_set, right_set = set(left_keys), set(right_keys)
    common = [k for k in left_keys if k in right_set]

    only_current = left.loc[[k for k in left_keys if k not in right_set]].reset_index(drop=True)
    only_comparison = right.loc[[k for k in right_keys if k not in left_set]].reset_index(drop=True)

    change_rows: list[dict[str, object]] = []
    changed_keys: list[object] = []

    for identifier in common:
        left_row = left.loc[identifier]
        right_row = right.loc[identifier]
        differences = [
            column
            for column in shared
            if not values_equal(left_row[column], right_row[column], tolerance)
        ]
        if not differences:
            continue
        changed_keys.append(identifier)
        for column in differences:
            change_rows.append(
                {
                    key: str(identifier),
                    "column": column,
                    "current_value": _display(left_row[column]),
                    "comparison_value": _display(right_row[column]),
                }
            )

    changed_set = set(changed_keys)
    unchanged_keys = [k for k in common if k not in changed_set]

    changes = pd.DataFrame(
        change_rows, columns=[key, "column", "current_value", "comparison_value"]
    )
    changed_wide = _changed_wide(left, right, changed_keys, shared, key, changes)
    unchanged = left.loc[unchanged_keys].reset_index(drop=True)

    return ReconciliationResult(
        key=key,
        compared_columns=shared,
        only_in_current=only_current,
        only_in_comparison=only_comparison,
        changed=changed_wide,
        unchanged=unchanged,
        changes=changes,
        duplicate_keys_current=dup_left,
        duplicate_keys_comparison=dup_right,
        null_keys_current=null_left,
        null_keys_comparison=null_right,
        warnings=warnings,
    )


def _changed_wide(
    left: pd.DataFrame,
    right: pd.DataFrame,
    changed_keys: list[object],
    shared: list[str],
    key: str,
    changes: pd.DataFrame,
) -> pd.DataFrame:
    """One row per changed record with before/after columns side by side."""
    columns = [key, "changed_fields", "change_count"]
    for column in shared:
        columns.extend([f"{column}__current", f"{column}__comparison"])
    if not changed_keys:
        return pd.DataFrame(columns=columns)

    changed_by_key = changes.groupby(key)["column"].apply(list).to_dict()
    rows: list[dict[str, object]] = []
    for identifier in changed_keys:
        left_row = left.loc[identifier]
        right_row = right.loc[identifier]
        fields = changed_by_key.get(str(identifier), [])
        record: dict[str, object] = {
            key: str(identifier),
            "changed_fields": ", ".join(fields),
            "change_count": len(fields),
        }
        for column in shared:
            record[f"{column}__current"] = _display(left_row[column])
            record[f"{column}__comparison"] = _display(right_row[column])
        rows.append(record)
    return pd.DataFrame(rows, columns=columns)
