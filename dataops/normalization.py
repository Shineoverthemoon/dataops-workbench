"""Deterministic normalisation of a raw dataframe onto the canonical schema.

Design rules that the rest of the project depends on:

1. **Nothing is invented.** A value that cannot be converted becomes null *and*
   gains a row in the coercion ledger, so it is always visible downstream.
2. **Nothing is silently dropped.** The only rows removed are entirely blank
   ones, and the count is reported.
3. **The same input always produces the same output.** No inference that
   depends on row order, locale or pandas version heuristics.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime

import pandas as pd

from dataops.schema import (
    CANONICAL_COLUMNS,
    CATEGORICAL_SYNONYMS,
    COLUMN_ALIASES,
    COLUMN_SPECS,
    DATE_FORMATS,
    NULL_TOKENS,
    ColumnSpec,
    slugify,
)

#: Columns whose string values are upper-cased so identifiers match reliably.
ID_COLUMNS: tuple[str, ...] = ("order_id", "customer_id")

#: Excel stores dates as days since 1899-12-30. Five-digit serials in this
#: window cover 1954-2065, which is wide enough for business data and narrow
#: enough not to collide with real numbers such as prices.
_EXCEL_EPOCH = pd.Timestamp("1899-12-30")
_EXCEL_SERIAL_MIN = 20000
_EXCEL_SERIAL_MAX = 60000

_CURRENCY_TOKENS = re.compile(r"(?i)(usd|eur|gbp|aud|cad)")
_CURRENCY_SYMBOLS = re.compile(r"[$€£¥₹]")
_THOUSANDS = re.compile(r"(?<=\d)[,\s](?=\d{3}\b)")
_NUMERIC_RE = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")
_UNNAMED_RE = re.compile(r"^unnamed(_\d+)?$")
_WHITESPACE_RUN = re.compile(r"\s+")

COERCION_COLUMNS: tuple[str, ...] = ("source_row", "column", "original_value", "issue")


# --------------------------------------------------------------------------- #
# Result containers
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class NormalizationStep:
    """One human-readable line of the "what was done to your file" log."""

    name: str
    detail: str
    affected: int = 0


@dataclass
class NormalizationResult:
    """Everything the UI and the validator need after cleaning."""

    frame: pd.DataFrame
    column_pairs: list[tuple[str, str]] = field(default_factory=list)
    matched_columns: dict[str, str] = field(default_factory=dict)
    missing_columns: list[str] = field(default_factory=list)
    extra_columns: list[str] = field(default_factory=list)
    coercions: pd.DataFrame = field(default_factory=lambda: _empty_coercions())
    steps: list[NormalizationStep] = field(default_factory=list)
    input_rows: int = 0
    dropped_empty_rows: int = 0
    dropped_empty_columns: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def output_rows(self) -> int:
        return len(self.frame)

    @property
    def coercion_count(self) -> int:
        return len(self.coercions)

    @property
    def column_mapping(self) -> dict[str, str]:
        """``source header -> canonical column`` (last wins on repeated headers)."""
        return dict(self.column_pairs)

    def mapping_frame(self) -> pd.DataFrame:
        """Source-header → canonical-column table for display and export."""
        rows = [
            {
                "source_column": source,
                "canonical_column": target,
                "in_schema": target in CANONICAL_COLUMNS,
            }
            for source, target in self.column_pairs
        ]
        return pd.DataFrame(rows, columns=["source_column", "canonical_column", "in_schema"])

    def steps_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [{"step": s.name, "detail": s.detail, "values_affected": s.affected} for s in self.steps],
            columns=["step", "detail", "values_affected"],
        )


def _empty_coercions() -> pd.DataFrame:
    return pd.DataFrame(columns=list(COERCION_COLUMNS))


# --------------------------------------------------------------------------- #
# Scalar parsers (pure functions, individually unit tested)
# --------------------------------------------------------------------------- #
def _is_text_column(series: pd.Series) -> bool:
    """True for columns holding text, whichever string dtype pandas chose.

    Reading a CSV yields pandas' native string dtype once ``future.infer_string``
    is on (the default from pandas 3), while reading a workbook with
    ``dtype=object`` yields ``object``. Testing for ``object`` alone would silently
    skip whitespace and null-token cleaning for every CSV column, so both spellings
    are accepted — the same guard :func:`dataops.profiling._blank_aware` uses.
    """
    return series.dtype == object or pd.api.types.is_string_dtype(series)


def is_null_token(value: object) -> bool:
    """True when ``value`` is missing or one of the recognised null spellings."""
    if value is None or value is pd.NA:
        return True
    if isinstance(value, float) and pd.isna(value):
        return True
    if isinstance(value, str):
        return value.strip().lower() in NULL_TOKENS
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return False


def clean_text(value: object) -> str | None:
    """Trim, collapse internal whitespace runs and map null spellings to None.

    Whole-number floats are rendered without a trailing ``.0`` so identifiers
    read from Excel (where everything arrives as a float) stay recognisable.
    """
    if is_null_token(value):
        return None
    if not isinstance(value, str) and not isinstance(value, bool):
        try:
            number = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            pass
        else:
            if number.is_integer():
                return str(int(number))
    text = _WHITESPACE_RUN.sub(" ", str(value).strip())
    return None if text.lower() in NULL_TOKENS else text


def parse_numeric(value: object) -> float | None:
    """Parse a business-formatted number, or return ``None``.

    Handles currency symbols and codes, thousands separators, percent signs and
    accountancy negatives. Deliberately refuses ambiguous forms such as
    ``"1 299,00"`` so they surface as data-quality issues rather than guesses.
    """
    if is_null_token(value) or isinstance(value, bool):
        return None
    if not isinstance(value, str):
        try:
            return float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None

    text = value.strip()
    if not text:
        return None

    negative = False
    if text.startswith("(") and text.endswith(")"):
        negative = True
        text = text[1:-1].strip()

    text = _CURRENCY_TOKENS.sub("", text)
    text = _CURRENCY_SYMBOLS.sub("", text)
    text = text.strip()
    if text.endswith("%"):
        text = text[:-1].strip()
    text = _THOUSANDS.sub("", text).replace(" ", "")

    if not _NUMERIC_RE.match(text):
        return None
    number = float(text)
    return -number if negative else number


def parse_date(value: object) -> pd.Timestamp | None:
    """Parse a date using a fixed format precedence, or return ``None``.

    Formats are tried in the order declared by :data:`dataops.schema.DATE_FORMATS`
    so that ambiguous input is resolved the same way on every run. Excel serial
    numbers are recognised. No locale-dependent or row-order-dependent inference
    is used.
    """
    if is_null_token(value) or isinstance(value, bool):
        return None
    if isinstance(value, pd.Timestamp):
        return value.normalize()
    if isinstance(value, datetime):
        return pd.Timestamp(value).normalize()
    if isinstance(value, date):
        return pd.Timestamp(value)

    if not isinstance(value, str):
        try:
            serial = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None
        if serial.is_integer() and _EXCEL_SERIAL_MIN <= serial <= _EXCEL_SERIAL_MAX:
            return _EXCEL_EPOCH + pd.Timedelta(days=int(serial))
        return None

    text = value.strip()
    if not text or text.lower() in NULL_TOKENS:
        return None

    if text.isdigit() and len(text) == 5:
        serial = int(text)
        if _EXCEL_SERIAL_MIN <= serial <= _EXCEL_SERIAL_MAX:
            return _EXCEL_EPOCH + pd.Timedelta(days=serial)

    candidates = [text]
    if " " in text or "T" in text:
        # Strip an appended time component, e.g. "2024-03-15 00:00:00".
        candidates.append(re.split(r"[ T]", text, maxsplit=1)[0])

    for candidate in candidates:
        for fmt in DATE_FORMATS:
            try:
                return pd.Timestamp(datetime.strptime(candidate, fmt))
            except ValueError:
                continue
    return None


def canonicalise_category(value: object, synonyms: dict[str, str]) -> str | None:
    """Map a messy label onto its controlled vocabulary entry.

    Unknown labels are returned trimmed but otherwise untouched so that the
    validator can report them rather than the cleaner hiding them.
    """
    text = clean_text(value)
    if text is None:
        return None
    return synonyms.get(slugify(text), text)


# --------------------------------------------------------------------------- #
# Header handling
# --------------------------------------------------------------------------- #
def standardise_headers(columns: object) -> tuple[list[tuple[str, str]], list[str]]:
    """Map raw headers to canonical (or slugified) names.

    Returns ``(pairs, warnings)`` where ``pairs`` is ``[(raw_header, target)]`` in
    source order. Pairs rather than a dict, because real spreadsheets do ship
    repeated header text. Two source columns that resolve to the same canonical
    name are disambiguated with a numeric suffix and a warning; the first
    occurrence keeps the canonical name so behaviour is order-stable.
    """
    pairs: list[tuple[str, str]] = []
    warnings: list[str] = []
    used: set[str] = set()

    for position, original in enumerate(columns):
        raw = "" if original is None else str(original)
        slug = slugify(raw)
        if not slug or _UNNAMED_RE.match(slug):
            slug = f"unnamed_{position + 1}"
            target = slug
        else:
            target = COLUMN_ALIASES.get(slug, slug)

        if target in used:
            suffix = 2
            while f"{target}_{suffix}" in used:
                suffix += 1
            warnings.append(
                f"Column {raw!r} also maps to {target!r}; kept as {target}_{suffix} "
                f"and excluded from schema checks."
            )
            target = f"{target}_{suffix}"

        used.add(target)
        pairs.append((raw, target))

    return pairs, warnings


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def normalize(
    frame: pd.DataFrame,
    *,
    expected_columns: tuple[str, ...] = CANONICAL_COLUMNS,
    specs: dict[str, ColumnSpec] | None = None,
) -> NormalizationResult:
    """Clean ``frame`` onto the canonical schema and report everything done."""
    specs = COLUMN_SPECS if specs is None else specs
    steps: list[NormalizationStep] = []
    coercion_rows: list[dict[str, object]] = []

    working = frame.copy()
    input_rows = len(working)

    # 1. Headers -------------------------------------------------------------
    pairs, warnings = standardise_headers(working.columns)
    working.columns = [target for _, target in pairs]
    renamed = sum(1 for src, dst in pairs if slugify(src) != dst)
    steps.append(
        NormalizationStep(
            "Standardise headers",
            f"{len(pairs)} columns mapped to snake_case canonical names.",
            renamed,
        )
    )

    # 2. Trace column, added before any rows are removed ----------------------
    # Row 1 is the header in a spreadsheet, so data starts at row 2.
    working.insert(0, "source_row", range(2, len(working) + 2))

    # 3. Whitespace + null tokens -------------------------------------------
    text_columns = [c for c in working.columns if c != "source_row"]
    whitespace_hits = 0
    null_token_hits = 0
    for column in text_columns:
        series = working[column]
        if not _is_text_column(series):
            continue
        # A list comprehension, not Series.map: map collapses an all-None result
        # to float NaN, which destroys the None/value distinction the coercion
        # ledger depends on.
        cleaned = [clean_text(v) for v in series]
        whitespace_hits += sum(
            1
            for original, new in zip(series, cleaned, strict=True)
            if isinstance(original, str) and new is not None and original != new
        )
        null_token_hits += sum(
            1
            for original, new in zip(series, cleaned, strict=True)
            if isinstance(original, str) and original.strip() != "" and new is None
        )
        working[column] = pd.Series(cleaned, index=working.index, dtype="object")
    steps.append(
        NormalizationStep(
            "Trim whitespace",
            "Leading/trailing spaces removed and internal runs collapsed.",
            whitespace_hits,
        )
    )
    steps.append(
        NormalizationStep(
            "Standardise nulls",
            "Tokens such as 'N/A', 'null' and '-' converted to a true null.",
            null_token_hits,
        )
    )

    # 4. Drop structural emptiness ------------------------------------------
    dropped_columns: list[str] = []
    for column in list(working.columns):
        if column == "source_row":
            continue
        if _UNNAMED_RE.match(str(column)) and working[column].isna().all():
            dropped_columns.append(str(column))
            working = working.drop(columns=[column])
    if dropped_columns:
        steps.append(
            NormalizationStep(
                "Drop blank columns",
                f"Removed unnamed, entirely empty columns: {', '.join(dropped_columns)}.",
                len(dropped_columns),
            )
        )

    data_columns = [c for c in working.columns if c != "source_row"]
    if data_columns:
        empty_mask = working[data_columns].isna().all(axis=1)
        dropped_rows = int(empty_mask.sum())
        if dropped_rows:
            working = working.loc[~empty_mask]
    else:  # pragma: no cover - a file with no data columns
        dropped_rows = 0
    steps.append(
        NormalizationStep(
            "Drop blank rows",
            "Rows with no values in any column were removed.",
            dropped_rows,
        )
    )

    # 5. Types ---------------------------------------------------------------
    numeric_converted = 0
    date_converted = 0
    for column in data_columns:
        spec = specs.get(column)
        if spec is None:
            working[column] = _string_series(working, column)
            continue

        if spec.dtype in {"integer", "float"}:
            working[column] = _coerce_numeric_column(working, column, spec, coercion_rows)
            numeric_converted += 1
        elif spec.dtype == "date":
            working[column] = _coerce_date_column(working, column, coercion_rows)
            date_converted += 1
        elif spec.dtype == "category":
            synonyms = CATEGORICAL_SYNONYMS.get(column, {})
            values = [canonicalise_category(v, synonyms) for v in working[column]]
            working[column] = pd.Series(values, index=working.index, dtype="string")
        else:
            working[column] = _string_series(working, column)

    steps.append(
        NormalizationStep(
            "Convert numeric columns",
            "Currency symbols, thousands separators, percent signs and "
            "accountancy negatives removed before conversion.",
            numeric_converted,
        )
    )
    steps.append(
        NormalizationStep(
            "Parse dates",
            f"Tried {len(DATE_FORMATS)} fixed formats plus Excel serial numbers, in a set order.",
            date_converted,
        )
    )
    steps.append(
        NormalizationStep(
            "Canonicalise categories",
            "Known label variants folded onto the controlled vocabulary; "
            "unknown labels left intact for the validator to report.",
            len([c for c in data_columns if c in CATEGORICAL_SYNONYMS]),
        )
    )

    # 6. Identifiers ---------------------------------------------------------
    id_hits = 0
    for column in ID_COLUMNS:
        if column in working.columns:
            before = working[column].copy()
            working[column] = working[column].str.upper().str.replace(" ", "", regex=False)
            id_hits += int((before.fillna("") != working[column].fillna("")).sum())
    steps.append(
        NormalizationStep(
            "Normalise identifiers",
            "Identifier columns upper-cased with internal spaces removed.",
            id_hits,
        )
    )

    # 7. Column order --------------------------------------------------------
    present_canonical = [c for c in expected_columns if c in working.columns]
    extras = [c for c in working.columns if c not in present_canonical and c != "source_row"]
    working = working[["source_row", *present_canonical, *extras]]
    missing = [c for c in expected_columns if c not in working.columns]

    coercions = (
        pd.DataFrame(coercion_rows, columns=list(COERCION_COLUMNS))
        if coercion_rows
        else _empty_coercions()
    )

    return NormalizationResult(
        frame=working.reset_index(drop=True),
        column_pairs=pairs,
        matched_columns={
            target: source for source, target in pairs if target in present_canonical
        },
        missing_columns=missing,
        extra_columns=extras,
        coercions=coercions,
        steps=steps,
        input_rows=input_rows,
        dropped_empty_rows=dropped_rows,
        dropped_empty_columns=dropped_columns,
        warnings=warnings,
    )


# --------------------------------------------------------------------------- #
# Column coercion helpers
# --------------------------------------------------------------------------- #
def _string_series(frame: pd.DataFrame, column: str) -> pd.Series:
    return pd.Series(
        [clean_text(v) for v in frame[column]], index=frame.index, dtype="string"
    )


def _coerce_numeric_column(
    frame: pd.DataFrame,
    column: str,
    spec: ColumnSpec,
    ledger: list[dict[str, object]],
) -> pd.Series:
    source = list(frame[column])
    parsed = [parse_numeric(v) for v in source]

    for row, original, value in zip(frame["source_row"], source, parsed, strict=True):
        if value is None and not is_null_token(original):
            ledger.append(
                {
                    "source_row": int(row),
                    "column": column,
                    "original_value": str(original),
                    "issue": "unparseable_number",
                }
            )

    if spec.dtype == "integer":
        integral: list[object] = []
        for row, original, value in zip(frame["source_row"], source, parsed, strict=True):
            if value is None:
                integral.append(pd.NA)
            elif float(value).is_integer():
                integral.append(int(value))
            else:
                ledger.append(
                    {
                        "source_row": int(row),
                        "column": column,
                        "original_value": str(original),
                        "issue": "non_integer",
                    }
                )
                integral.append(pd.NA)
        return pd.Series(integral, index=frame.index, dtype="Int64")

    return pd.Series(
        [pd.NA if v is None else v for v in parsed], index=frame.index, dtype="Float64"
    )


def _coerce_date_column(
    frame: pd.DataFrame,
    column: str,
    ledger: list[dict[str, object]],
) -> pd.Series:
    source = list(frame[column])
    parsed = [parse_date(v) for v in source]

    for row, original, value in zip(frame["source_row"], source, parsed, strict=True):
        if value is None and not is_null_token(original):
            ledger.append(
                {
                    "source_row": int(row),
                    "column": column,
                    "original_value": str(original),
                    "issue": "unparseable_date",
                }
            )

    return pd.Series(
        [pd.NaT if v is None else v for v in parsed], index=frame.index, dtype="datetime64[ns]"
    )
