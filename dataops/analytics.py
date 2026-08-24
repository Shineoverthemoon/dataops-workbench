"""Derived business columns, KPIs and chart-ready aggregates.

Analytics deliberately runs on the **passing** subset of the data. Reporting
revenue that includes rows the validator rejected would defeat the point of the
tool, so the UI always states how many rows a number is based on.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

MONEY_COLUMNS: tuple[str, ...] = ("gross_revenue", "discount_amount", "net_revenue")


# --------------------------------------------------------------------------- #
# Derivation
# --------------------------------------------------------------------------- #
def derive_order_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    """Add revenue and month columns without mutating the input.

    Assumptions, both surfaced in the UI by :func:`derivation_notes`:

    * a blank ``discount_pct`` means no discount was applied;
    * if ``discount_pct`` is absent entirely, net revenue equals gross revenue.
    """
    result = frame.copy()

    if "quantity" in result.columns and "unit_price" in result.columns:
        quantity = pd.to_numeric(result["quantity"], errors="coerce").astype("Float64")
        unit_price = pd.to_numeric(result["unit_price"], errors="coerce").astype("Float64")
        gross = quantity * unit_price
    else:
        gross = pd.Series(pd.NA, index=result.index, dtype="Float64")

    if "discount_pct" in result.columns:
        discount_pct = pd.to_numeric(result["discount_pct"], errors="coerce").astype("Float64")
        discount_amount = gross * discount_pct.fillna(0) / 100
    else:
        discount_amount = pd.Series(0.0, index=result.index, dtype="Float64")
        discount_amount = discount_amount.where(gross.notna(), pd.NA)

    result["gross_revenue"] = gross
    result["discount_amount"] = discount_amount
    result["net_revenue"] = gross - discount_amount

    if "order_date" in result.columns:
        dates = pd.to_datetime(result["order_date"], errors="coerce")
        result["order_month"] = dates.dt.to_period("M").dt.to_timestamp()
    else:
        result["order_month"] = pd.Series(pd.NaT, index=result.index, dtype="datetime64[ns]")

    return result


def derivation_notes(frame: pd.DataFrame) -> list[str]:
    """Plain-English list of assumptions made while deriving metrics."""
    notes: list[str] = []
    if "quantity" not in frame.columns or "unit_price" not in frame.columns:
        notes.append(
            "Revenue could not be derived: both `quantity` and `unit_price` are required."
        )
        return notes
    notes.append("Gross revenue = quantity x unit_price.")
    if "discount_pct" not in frame.columns:
        notes.append("No `discount_pct` column in this source, so net revenue equals gross revenue.")
    else:
        blanks = int(pd.to_numeric(frame["discount_pct"], errors="coerce").isna().sum())
        notes.append(
            f"Net revenue = gross revenue less `discount_pct`; "
            f"{blanks} row(s) with no discount value are treated as 0% discount."
        )
    if "order_date" not in frame.columns:
        notes.append("No `order_date` column, so time-series charts are unavailable.")
    return notes


# --------------------------------------------------------------------------- #
# KPIs
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class KpiSet:
    """Headline numbers for the orders domain."""

    rows_analysed: int
    total_revenue: float
    order_count: int
    line_count: int
    average_order_value: float
    unique_customers: int
    units_sold: float
    first_order_date: str | None = None
    last_order_date: str | None = None
    top_category: str | None = None
    top_category_revenue: float = 0.0
    top_product: str | None = None
    top_product_revenue: float = 0.0
    latest_month: str | None = None
    latest_month_revenue: float = 0.0
    previous_month_revenue: float = 0.0
    mom_change_pct: float | None = None
    quality_pass_rate: float | None = None

    def tiles(self) -> list[tuple[str, str, str]]:
        """``(label, value, caption)`` triples for the metric row in the UI."""
        mom = "n/a" if self.mom_change_pct is None else f"{self.mom_change_pct:+.1f}%"
        return [
            ("Total revenue", f"${self.total_revenue:,.2f}", f"{self.rows_analysed:,} valid rows"),
            ("Orders", f"{self.order_count:,}", f"{self.line_count:,} order lines"),
            ("Average order value", f"${self.average_order_value:,.2f}", "revenue / orders"),
            ("Unique customers", f"{self.unique_customers:,}", "distinct customer_id"),
            ("Month over month", mom, self.latest_month or "no dated rows"),
            (
                "Data-quality pass rate",
                "n/a" if self.quality_pass_rate is None else f"{self.quality_pass_rate:.1f}%",
                "rows with no blocking issue",
            ),
        ]

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {"kpi": "Rows analysed", "value": self.rows_analysed},
                {"kpi": "Total net revenue", "value": round(self.total_revenue, 2)},
                {"kpi": "Orders", "value": self.order_count},
                {"kpi": "Order lines", "value": self.line_count},
                {"kpi": "Average order value", "value": round(self.average_order_value, 2)},
                {"kpi": "Unique customers", "value": self.unique_customers},
                {"kpi": "Units sold", "value": round(self.units_sold, 2)},
                {"kpi": "First order date", "value": self.first_order_date},
                {"kpi": "Last order date", "value": self.last_order_date},
                {"kpi": "Top category", "value": self.top_category},
                {"kpi": "Top category revenue", "value": round(self.top_category_revenue, 2)},
                {"kpi": "Top product", "value": self.top_product},
                {"kpi": "Top product revenue", "value": round(self.top_product_revenue, 2)},
                {"kpi": "Latest month", "value": self.latest_month},
                {"kpi": "Latest month revenue", "value": round(self.latest_month_revenue, 2)},
                {"kpi": "Previous month revenue", "value": round(self.previous_month_revenue, 2)},
                {
                    "kpi": "Month-over-month change %",
                    "value": None if self.mom_change_pct is None else round(self.mom_change_pct, 2),
                },
                {
                    "kpi": "Data-quality pass rate %",
                    "value": None
                    if self.quality_pass_rate is None
                    else round(self.quality_pass_rate, 2),
                },
            ],
            columns=["kpi", "value"],
        )

    def to_dict(self) -> dict[str, object]:
        return {row["kpi"]: row["value"] for row in self.to_frame().to_dict(orient="records")}


def _float_column(frame: pd.DataFrame, column: str) -> pd.Series:
    """Numeric view of ``column``, or an all-null column when it is absent."""
    if column not in frame.columns:
        return pd.Series(pd.NA, index=frame.index, dtype="Float64")
    return pd.to_numeric(frame[column], errors="coerce").astype("Float64")


def _sum(series: pd.Series | None) -> float:
    if series is None:
        return 0.0
    numeric = pd.to_numeric(series, errors="coerce").astype("Float64")
    total = numeric.sum()
    return 0.0 if pd.isna(total) else float(total)


def _top_by_revenue(frame: pd.DataFrame, column: str) -> tuple[str | None, float]:
    if column not in frame.columns or "net_revenue" not in frame.columns or frame.empty:
        return None, 0.0
    grouped = frame.dropna(subset=[column]).groupby(column, dropna=True)["net_revenue"].sum()
    if grouped.empty:
        return None, 0.0
    grouped = grouped.sort_values(ascending=False)
    return str(grouped.index[0]), float(grouped.iloc[0])


def compute_kpis(frame: pd.DataFrame, *, quality_pass_rate: float | None = None) -> KpiSet:
    """Headline metrics for a (normally validated) order-line dataframe."""
    if "net_revenue" not in frame.columns:
        frame = derive_order_metrics(frame)

    total_revenue = _sum(frame.get("net_revenue"))
    line_count = len(frame)
    order_count = (
        int(frame["order_id"].nunique(dropna=True)) if "order_id" in frame.columns else line_count
    )
    unique_customers = (
        int(frame["customer_id"].nunique(dropna=True)) if "customer_id" in frame.columns else 0
    )

    first_date = last_date = None
    if "order_date" in frame.columns:
        dates = pd.to_datetime(frame["order_date"], errors="coerce").dropna()
        if not dates.empty:
            first_date = str(dates.min().date())
            last_date = str(dates.max().date())

    latest_month = None
    latest_revenue = previous_revenue = 0.0
    mom = None
    monthly = revenue_over_time(frame)
    if len(monthly) >= 1:
        latest_month = str(monthly.iloc[-1]["month_label"])
        latest_revenue = float(monthly.iloc[-1]["net_revenue"])
    if len(monthly) >= 2:
        previous_revenue = float(monthly.iloc[-2]["net_revenue"])
        if previous_revenue:
            mom = (latest_revenue - previous_revenue) / previous_revenue * 100

    top_category, top_category_revenue = _top_by_revenue(frame, "category")
    top_product, top_product_revenue = _top_by_revenue(frame, "product")

    return KpiSet(
        rows_analysed=line_count,
        total_revenue=total_revenue,
        order_count=order_count,
        line_count=line_count,
        average_order_value=(total_revenue / order_count) if order_count else 0.0,
        unique_customers=unique_customers,
        units_sold=_sum(frame.get("quantity")),
        first_order_date=first_date,
        last_order_date=last_date,
        top_category=top_category,
        top_category_revenue=top_category_revenue,
        top_product=top_product,
        top_product_revenue=top_product_revenue,
        latest_month=latest_month,
        latest_month_revenue=latest_revenue,
        previous_month_revenue=previous_revenue,
        mom_change_pct=mom,
        quality_pass_rate=quality_pass_rate,
    )


# --------------------------------------------------------------------------- #
# Chart-ready aggregates
# --------------------------------------------------------------------------- #
def revenue_over_time(frame: pd.DataFrame) -> pd.DataFrame:
    """Monthly revenue, order count and units, oldest month first."""
    columns = ["month", "month_label", "net_revenue", "order_count", "units"]
    if "order_month" not in frame.columns or frame.empty:
        return pd.DataFrame(columns=columns)

    working = frame.dropna(subset=["order_month"]).copy()
    if working.empty:
        return pd.DataFrame(columns=columns)

    working["net_revenue"] = _float_column(working, "net_revenue")
    working["quantity"] = _float_column(working, "quantity")
    if "order_id" not in working.columns:
        working["order_id"] = working.index.astype(str)

    grouped = (
        working.groupby("order_month", dropna=True)
        .agg(
            net_revenue=("net_revenue", "sum"),
            order_count=("order_id", "nunique"),
            units=("quantity", "sum"),
        )
        .reset_index()
        .rename(columns={"order_month": "month"})
        .sort_values("month")
    )
    grouped["month_label"] = grouped["month"].dt.strftime("%Y-%m")
    grouped["net_revenue"] = grouped["net_revenue"].astype("float64").round(2)
    grouped["units"] = grouped["units"].astype("float64")
    return grouped[columns].reset_index(drop=True)


def _revenue_by(frame: pd.DataFrame, column: str, limit: int | None = None) -> pd.DataFrame:
    columns = [column, "net_revenue", "order_count", "share_pct"]
    if column not in frame.columns or "net_revenue" not in frame.columns or frame.empty:
        return pd.DataFrame(columns=columns)

    working = frame.dropna(subset=[column]).copy()
    if working.empty:
        return pd.DataFrame(columns=columns)
    working["net_revenue"] = pd.to_numeric(working["net_revenue"], errors="coerce").astype("Float64")
    if "order_id" not in working.columns:
        working["order_id"] = working.index.astype(str)

    grouped = (
        working.groupby(column, dropna=True)
        .agg(net_revenue=("net_revenue", "sum"), order_count=("order_id", "nunique"))
        .reset_index()
    )
    grouped["net_revenue"] = grouped["net_revenue"].astype("float64").round(2)
    total = float(grouped["net_revenue"].sum())
    grouped["share_pct"] = (grouped["net_revenue"] / total * 100).round(2) if total else 0.0
    grouped = grouped.sort_values("net_revenue", ascending=False).reset_index(drop=True)
    grouped[column] = grouped[column].astype("string")
    return grouped[columns].head(limit) if limit else grouped[columns]


def revenue_by_category(frame: pd.DataFrame) -> pd.DataFrame:
    return _revenue_by(frame, "category")


def revenue_by_region(frame: pd.DataFrame) -> pd.DataFrame:
    return _revenue_by(frame, "region")


def top_products(frame: pd.DataFrame, limit: int = 10) -> pd.DataFrame:
    return _revenue_by(frame, "product", limit=limit)


def status_breakdown(frame: pd.DataFrame) -> pd.DataFrame:
    columns = ["status", "orders", "net_revenue"]
    if "status" not in frame.columns or frame.empty:
        return pd.DataFrame(columns=columns)
    working = frame.copy()
    working["net_revenue"] = _float_column(working, "net_revenue")
    working["status_label"] = working["status"].astype("string").fillna("(missing)")
    grouped = (
        working.groupby("status_label", dropna=False)
        .agg(orders=("status_label", "size"), net_revenue=("net_revenue", "sum"))
        .reset_index()
        .rename(columns={"status_label": "status"})
    )
    grouped["net_revenue"] = grouped["net_revenue"].astype("float64").round(2)
    grouped["status"] = grouped["status"].astype("string")
    return grouped[columns].sort_values("orders", ascending=False).reset_index(drop=True)
