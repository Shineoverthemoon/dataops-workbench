"""Canonical order-line schema plus the deterministic maps used to reach it.

Everything in this module is data, not behaviour: the column contract, the
source-header aliases, the controlled vocabularies and the default validation
configuration. Keeping it in one place means a reviewer can see the entire
"what good looks like" definition without reading any transformation code.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

ColumnType = Literal["string", "integer", "float", "date", "category"]


# --------------------------------------------------------------------------- #
# Canonical column contract
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ColumnSpec:
    """One column of the canonical schema."""

    name: str
    dtype: ColumnType
    description: str
    required: bool = False
    unique: bool = False
    allowed_values: tuple[str, ...] | None = None
    min_value: float | None = None
    max_value: float | None = None


REGIONS: tuple[str, ...] = ("North", "South", "East", "West")
CHANNELS: tuple[str, ...] = ("online", "retail", "partner")
CATEGORIES: tuple[str, ...] = (
    "Electronics",
    "Furniture",
    "Office Supplies",
    "Apparel",
    "Home & Kitchen",
    "Jewellery",
)
STATUSES: tuple[str, ...] = ("completed", "pending", "cancelled", "refunded")


ORDER_COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec(
        "order_id",
        "string",
        "Unique business key for the order line.",
        required=True,
        unique=True,
    ),
    ColumnSpec("order_date", "date", "Date the order was placed.", required=True),
    ColumnSpec("customer_id", "string", "Customer account identifier.", required=True),
    ColumnSpec("customer_name", "string", "Customer display name."),
    ColumnSpec("region", "category", "Sales region.", allowed_values=REGIONS),
    ColumnSpec("channel", "category", "Sales channel.", allowed_values=CHANNELS),
    ColumnSpec("product", "string", "Product name."),
    ColumnSpec("category", "category", "Product category.", allowed_values=CATEGORIES),
    ColumnSpec(
        "quantity",
        "integer",
        "Units ordered; must be a positive whole number.",
        required=True,
        min_value=1,
    ),
    ColumnSpec(
        "unit_price",
        "float",
        "Price per unit before discount.",
        required=True,
        min_value=0.0,
    ),
    ColumnSpec(
        "discount_pct",
        "float",
        "Line discount as a percentage between 0 and 100.",
        min_value=0.0,
        max_value=100.0,
    ),
    ColumnSpec("status", "category", "Order status.", allowed_values=STATUSES),
)

CANONICAL_COLUMNS: tuple[str, ...] = tuple(spec.name for spec in ORDER_COLUMNS)
COLUMN_SPECS: dict[str, ColumnSpec] = {spec.name: spec for spec in ORDER_COLUMNS}

#: Columns added by :func:`dataops.analytics.derive_order_metrics`.
DERIVED_COLUMNS: tuple[str, ...] = (
    "gross_revenue",
    "discount_amount",
    "net_revenue",
    "order_month",
)

#: Bookkeeping columns added by the pipeline. They trace a row back to its
#: position in the uploaded file and are excluded from profiling duplicates,
#: validation and reconciliation.
META_COLUMNS: tuple[str, ...] = ("source_row",)


def business_columns(columns: object) -> list[str]:
    """Return ``columns`` with pipeline bookkeeping columns removed."""
    return [str(c) for c in columns if str(c) not in META_COLUMNS]


# --------------------------------------------------------------------------- #
# Header handling
# --------------------------------------------------------------------------- #
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_NON_ALNUM = re.compile(r"[^0-9a-z]+")


def slugify(value: object) -> str:
    """Fold a header or label into a lowercase ``snake_case`` token.

    ``"Order ID"``, ``"order-id"``, ``"OrderID"`` and ``" ORDER  ID "`` all
    collapse to ``"order_id"``. Returns ``""`` for blank input.
    """
    text = "" if value is None else str(value)
    text = _CAMEL_BOUNDARY.sub("_", text.strip())
    text = _NON_ALNUM.sub("_", text.lower())
    return text.strip("_")


def _alias_map() -> dict[str, str]:
    """Build ``slug -> canonical column`` from a readable alias listing."""
    aliases: dict[str, tuple[str, ...]] = {
        "order_id": ("order_id", "order_no", "order_number", "order_ref", "order_key"),
        "order_date": (
            "order_date",
            "date",
            "order_dt",
            "purchase_date",
            "created_at",
            "transaction_date",
        ),
        "customer_id": ("customer_id", "cust_id", "client_id", "customer_code", "account_id"),
        "customer_name": ("customer_name", "customer", "cust_name", "client_name", "account_name"),
        "region": ("region", "sales_region", "territory", "area"),
        "channel": ("channel", "sales_channel", "order_channel", "source_channel"),
        "product": ("product", "product_name", "item", "item_name", "title", "sku_name"),
        "category": ("category", "product_category", "item_category", "cat"),
        "quantity": ("quantity", "qty", "units", "quantity_ordered", "unit_count"),
        "unit_price": ("unit_price", "price", "price_per_unit", "item_price", "rate"),
        "discount_pct": (
            "discount_pct",
            "discount",
            "discount_percent",
            "discount_percentage",
            "disc_pct",
        ),
        "status": ("status", "order_status", "state"),
    }
    mapping: dict[str, str] = {}
    for canonical, names in aliases.items():
        for name in names:
            mapping[slugify(name)] = canonical
    return mapping


#: ``slugified source header -> canonical column name``.
COLUMN_ALIASES: dict[str, str] = _alias_map()


# --------------------------------------------------------------------------- #
# Controlled vocabularies
# --------------------------------------------------------------------------- #
def _synonyms(pairs: dict[str, tuple[str, ...]]) -> dict[str, str]:
    return {slugify(alias): canonical for canonical, aliases in pairs.items() for alias in aliases}


REGION_SYNONYMS: dict[str, str] = _synonyms(
    {
        "North": ("north", "n", "northern", "nth"),
        "South": ("south", "s", "southern", "sth"),
        "East": ("east", "e", "eastern"),
        "West": ("west", "w", "western"),
    }
)

CHANNEL_SYNONYMS: dict[str, str] = _synonyms(
    {
        "online": ("online", "web", "ecommerce", "e-commerce", "internet"),
        "retail": ("retail", "in-store", "in store", "store", "shop"),
        "partner": ("partner", "reseller", "distributor", "wholesale"),
    }
)

CATEGORY_SYNONYMS: dict[str, str] = _synonyms(
    {
        "Electronics": ("electronics", "electronic", "electricals", "tech"),
        "Furniture": ("furniture", "furnishings"),
        "Office Supplies": ("office supplies", "office supply", "office-supplies", "stationery"),
        # The public API ships its own vocabulary ("men's clothing", "jewelery");
        # folding it onto the internal one is exactly the normalisation this tool
        # is meant to demonstrate.
        "Apparel": (
            "apparel",
            "clothing",
            "clothes",
            "fashion",
            "men's clothing",
            "women's clothing",
            "mens clothing",
            "womens clothing",
        ),
        "Home & Kitchen": ("home & kitchen", "home and kitchen", "home kitchen", "homeware"),
        "Jewellery": ("jewellery", "jewelry", "jewelery", "accessories"),
    }
)

STATUS_SYNONYMS: dict[str, str] = _synonyms(
    {
        "completed": ("completed", "complete", "fulfilled", "closed"),
        "pending": ("pending", "open", "in progress", "processing"),
        "cancelled": ("cancelled", "canceled", "cancel", "void"),
        "refunded": ("refunded", "refund", "returned"),
    }
)

#: ``canonical column -> synonym table`` used during value canonicalisation.
CATEGORICAL_SYNONYMS: dict[str, dict[str, str]] = {
    "region": REGION_SYNONYMS,
    "channel": CHANNEL_SYNONYMS,
    "category": CATEGORY_SYNONYMS,
    "status": STATUS_SYNONYMS,
}


#: Case-insensitive tokens treated as "no value supplied".
NULL_TOKENS: frozenset[str] = frozenset(
    {
        "",
        "-",
        "--",
        "?",
        "n/a",
        "n.a.",
        "na",
        "nil",
        "none",
        "null",
        "nan",
        "not available",
        "#n/a",
    }
)


#: Date formats attempted in order. ISO first, then unambiguous month-name
#: formats, then US-style numeric. The order is fixed so parsing is
#: reproducible; ``03/04/2024`` is therefore always read as 4 March 2024.
DATE_FORMATS: tuple[str, ...] = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%d-%b-%Y",
    "%d %b %Y",
    "%b %d, %Y",
    "%B %d, %Y",
    "%m/%d/%Y",
    "%m-%d-%Y",
    "%d.%m.%Y",
    "%Y%m%d",
)


# --------------------------------------------------------------------------- #
# Default validation configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ValidationConfig:
    """Declarative rule set consumed by :func:`dataops.validation.validate`.

    Every field is a plain tuple/dict so the Streamlit sidebar can rebuild a
    modified config without touching validation logic.
    """

    required_columns: tuple[str, ...] = ()
    unique_key: str | None = None
    date_columns: tuple[str, ...] = ()
    numeric_columns: tuple[str, ...] = ()
    positive_columns: tuple[str, ...] = ()
    non_negative_columns: tuple[str, ...] = ()
    ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    allowed_values: dict[str, tuple[str, ...]] = field(default_factory=dict)
    outlier_columns: tuple[str, ...] = ()
    outlier_iqr_multiplier: float = 3.0
    expected_columns: tuple[str, ...] = ()

    def enabled_rule_names(self) -> tuple[str, ...]:
        """Human-readable list of the rules this config will actually run."""
        names: list[str] = []
        if self.expected_columns:
            names.append("schema completeness")
        if self.required_columns:
            names.append("required fields")
        if self.unique_key:
            names.append(f"unique key ({self.unique_key})")
        if self.date_columns:
            names.append("date parseability")
        if self.numeric_columns:
            names.append("numeric parseability")
        if self.positive_columns:
            names.append("positive values")
        if self.non_negative_columns:
            names.append("non-negative values")
        if self.ranges:
            names.append("value ranges")
        if self.allowed_values:
            names.append("allowed categories")
        if self.outlier_columns:
            names.append("outlier detection")
        return tuple(names)


def default_validation_config() -> ValidationConfig:
    """Rule set derived from :data:`ORDER_COLUMNS` for the orders domain."""
    return ValidationConfig(
        required_columns=tuple(s.name for s in ORDER_COLUMNS if s.required),
        unique_key="order_id",
        date_columns=tuple(s.name for s in ORDER_COLUMNS if s.dtype == "date"),
        numeric_columns=tuple(s.name for s in ORDER_COLUMNS if s.dtype in {"integer", "float"}),
        positive_columns=("quantity",),
        non_negative_columns=("unit_price",),
        ranges={"discount_pct": (0.0, 100.0)},
        allowed_values={
            s.name: s.allowed_values for s in ORDER_COLUMNS if s.allowed_values is not None
        },
        # Outliers are checked on the raw inputs rather than on derived revenue:
        # a multi-category catalogue has a genuinely wide revenue spread, so an
        # IQR rule there flags legitimate large orders. Quantity and unit price
        # are tight enough for the rule to mean something.
        outlier_columns=("quantity", "unit_price"),
        outlier_iqr_multiplier=3.0,
        expected_columns=CANONICAL_COLUMNS,
    )


#: Issue types emitted by the validation engine, mapped to their severity.
ISSUE_SEVERITY: dict[str, str] = {
    "missing_column": "error",
    "missing_optional_column": "warning",
    "missing_required": "error",
    "duplicate_key": "error",
    "invalid_date": "error",
    "invalid_number": "error",
    "non_positive": "error",
    "negative": "error",
    "out_of_range": "error",
    "invalid_category": "error",
    "outlier": "warning",
}

ISSUE_DESCRIPTIONS: dict[str, str] = {
    "missing_column": "A required canonical column was absent from the source file.",
    "missing_optional_column": "An optional canonical column was absent from the source file.",
    "missing_required": "A required field was blank or could not be read.",
    "duplicate_key": "The business key appears on more than one row.",
    "invalid_date": "The value could not be parsed as a date in any supported format.",
    "invalid_number": "The value could not be parsed as a number.",
    "non_positive": "The value must be greater than zero.",
    "negative": "The value must not be negative.",
    "out_of_range": "The value falls outside its allowed range.",
    "invalid_category": "The value is not part of the controlled vocabulary.",
    "outlier": "The value is a statistical outlier and is worth a human check.",
}
