"""Derived business columns, KPIs and chart-ready aggregates."""

from __future__ import annotations

import pandas as pd
import pytest

from dataops.analytics import (
    compute_kpis,
    derivation_notes,
    derive_order_metrics,
    revenue_by_category,
    revenue_by_region,
    revenue_over_time,
    status_breakdown,
    top_products,
)


class TestDeriveOrderMetrics:
    def test_computes_gross_discount_and_net(self, clean_orders: pd.DataFrame) -> None:
        frame = derive_order_metrics(clean_orders)
        # Row 0: 2 x 100.00 less 10% = 180.00
        assert frame.loc[0, "gross_revenue"] == pytest.approx(200.0)
        assert frame.loc[0, "discount_amount"] == pytest.approx(20.0)
        assert frame.loc[0, "net_revenue"] == pytest.approx(180.0)

    def test_net_equals_gross_when_there_is_no_discount(self, clean_orders: pd.DataFrame) -> None:
        frame = derive_order_metrics(clean_orders)
        assert frame.loc[1, "net_revenue"] == pytest.approx(frame.loc[1, "gross_revenue"])

    def test_a_blank_discount_is_treated_as_zero(self) -> None:
        frame = derive_order_metrics(
            pd.DataFrame({"quantity": [2], "unit_price": [100.0], "discount_pct": [None]})
        )
        assert frame.loc[0, "net_revenue"] == pytest.approx(200.0)

    def test_revenue_is_null_when_an_input_is_null(self) -> None:
        # A missing quantity must not silently become zero revenue.
        frame = derive_order_metrics(
            pd.DataFrame({"quantity": [None], "unit_price": [100.0], "discount_pct": [0.0]})
        )
        assert pd.isna(frame.loc[0, "net_revenue"])

    def test_adds_a_month_column_for_grouping(self, clean_orders: pd.DataFrame) -> None:
        frame = derive_order_metrics(clean_orders)
        assert frame.loc[0, "order_month"] == pd.Timestamp("2024-01-01")

    def test_missing_discount_column_means_net_equals_gross(self) -> None:
        frame = derive_order_metrics(pd.DataFrame({"quantity": [2], "unit_price": [50.0]}))
        assert frame.loc[0, "net_revenue"] == pytest.approx(100.0)
        assert frame.loc[0, "discount_amount"] == pytest.approx(0.0)

    def test_missing_price_columns_yield_null_revenue_not_an_error(self) -> None:
        frame = derive_order_metrics(pd.DataFrame({"order_id": ["A"]}))
        assert pd.isna(frame.loc[0, "gross_revenue"])
        assert pd.isna(frame.loc[0, "order_month"])

    def test_does_not_mutate_the_input(self, clean_orders: pd.DataFrame) -> None:
        before = clean_orders.copy(deep=True)
        derive_order_metrics(clean_orders)
        pd.testing.assert_frame_equal(clean_orders, before)

    def test_handles_an_empty_frame(self) -> None:
        frame = derive_order_metrics(pd.DataFrame(columns=["quantity", "unit_price"]))
        assert "net_revenue" in frame.columns
        assert frame.empty


class TestDerivationNotes:
    def test_states_the_discount_assumption(self, clean_orders: pd.DataFrame) -> None:
        notes = derivation_notes(clean_orders)
        assert any("quantity x unit_price" in n for n in notes)
        assert any("0% discount" in n for n in notes)

    def test_says_when_revenue_cannot_be_derived(self) -> None:
        notes = derivation_notes(pd.DataFrame({"order_id": ["A"]}))
        assert notes == ["Revenue could not be derived: both `quantity` and `unit_price` are required."]

    def test_says_when_there_is_no_discount_column(self) -> None:
        notes = derivation_notes(pd.DataFrame({"quantity": [1], "unit_price": [1.0]}))
        assert any("net revenue equals gross revenue" in n for n in notes)


class TestComputeKpis:
    def test_headline_numbers(self, clean_orders: pd.DataFrame) -> None:
        kpis = compute_kpis(derive_order_metrics(clean_orders))
        # 180 + 200 + 300 + 100 = 780
        assert kpis.total_revenue == pytest.approx(780.0)
        assert kpis.order_count == 4
        assert kpis.line_count == 4
        assert kpis.unique_customers == 3
        assert kpis.units_sold == pytest.approx(10.0)
        assert kpis.average_order_value == pytest.approx(195.0)

    def test_derives_metrics_when_they_are_not_already_present(
        self, clean_orders: pd.DataFrame
    ) -> None:
        assert compute_kpis(clean_orders).total_revenue == pytest.approx(780.0)

    def test_reports_the_date_span(self, clean_orders: pd.DataFrame) -> None:
        kpis = compute_kpis(clean_orders)
        assert kpis.first_order_date == "2024-01-10"
        assert kpis.last_order_date == "2024-02-25"

    def test_identifies_the_top_category_and_product(self, clean_orders: pd.DataFrame) -> None:
        kpis = compute_kpis(clean_orders)
        # Electronics: 180 + 300 = 480, the largest.
        assert kpis.top_category == "Electronics"
        assert kpis.top_category_revenue == pytest.approx(480.0)
        assert kpis.top_product == "Mouse"

    def test_month_over_month_change(self, clean_orders: pd.DataFrame) -> None:
        kpis = compute_kpis(clean_orders)
        # January 380, February 400 → +5.26%
        assert kpis.latest_month == "2024-02"
        assert kpis.latest_month_revenue == pytest.approx(400.0)
        assert kpis.previous_month_revenue == pytest.approx(380.0)
        assert kpis.mom_change_pct == pytest.approx((400 - 380) / 380 * 100)

    def test_month_over_month_is_none_with_a_single_month(self) -> None:
        frame = pd.DataFrame(
            {
                "order_id": ["A"],
                "order_date": pd.to_datetime(["2024-01-05"]),
                "quantity": [1],
                "unit_price": [10.0],
            }
        )
        assert compute_kpis(frame).mom_change_pct is None

    def test_carries_the_quality_pass_rate_through(self, clean_orders: pd.DataFrame) -> None:
        assert compute_kpis(clean_orders, quality_pass_rate=81.5).quality_pass_rate == 81.5

    def test_an_empty_frame_yields_zeros_not_an_error(self) -> None:
        kpis = compute_kpis(pd.DataFrame(columns=["order_id", "quantity", "unit_price"]))
        assert kpis.total_revenue == 0.0
        assert kpis.order_count == 0
        assert kpis.average_order_value == 0.0

    def test_order_count_counts_orders_not_lines(self) -> None:
        # Two lines of one order is one order, or average order value is wrong.
        frame = pd.DataFrame(
            {"order_id": ["A", "A"], "quantity": [1, 1], "unit_price": [10.0, 10.0]}
        )
        kpis = compute_kpis(frame)
        assert kpis.order_count == 1
        assert kpis.line_count == 2
        assert kpis.average_order_value == pytest.approx(20.0)

    def test_tiles_and_frame_are_render_ready(self, clean_orders: pd.DataFrame) -> None:
        kpis = compute_kpis(clean_orders, quality_pass_rate=90.0)
        assert len(kpis.tiles()) == 6
        assert all(len(tile) == 3 for tile in kpis.tiles())
        assert list(kpis.to_frame().columns) == ["kpi", "value"]
        assert kpis.to_dict()["Orders"] == 4


class TestRevenueOverTime:
    def test_groups_by_month_oldest_first(self, clean_orders: pd.DataFrame) -> None:
        monthly = revenue_over_time(derive_order_metrics(clean_orders))
        assert monthly["month_label"].tolist() == ["2024-01", "2024-02"]
        assert monthly["net_revenue"].tolist() == [380.0, 400.0]
        assert monthly["order_count"].tolist() == [2, 2]

    def test_totals_match_the_headline(self, clean_orders: pd.DataFrame) -> None:
        frame = derive_order_metrics(clean_orders)
        assert revenue_over_time(frame)["net_revenue"].sum() == pytest.approx(
            compute_kpis(frame).total_revenue
        )

    def test_rows_without_a_date_are_excluded(self) -> None:
        frame = derive_order_metrics(
            pd.DataFrame(
                {
                    "order_id": ["A", "B"],
                    "order_date": [pd.Timestamp("2024-01-05"), pd.NaT],
                    "quantity": [1, 1],
                    "unit_price": [10.0, 10.0],
                }
            )
        )
        assert len(revenue_over_time(frame)) == 1

    def test_returns_the_documented_shape_when_undated(self) -> None:
        result = revenue_over_time(pd.DataFrame({"order_id": ["A"]}))
        assert result.empty
        assert list(result.columns) == ["month", "month_label", "net_revenue", "order_count", "units"]


class TestBreakdowns:
    def test_revenue_by_category_is_sorted_and_shares_sum_to_100(
        self, clean_orders: pd.DataFrame
    ) -> None:
        result = revenue_by_category(derive_order_metrics(clean_orders))
        assert result["category"].tolist() == ["Electronics", "Furniture", "Apparel"]
        assert result["net_revenue"].tolist() == [480.0, 200.0, 100.0]
        assert result["share_pct"].sum() == pytest.approx(100.0, abs=0.05)

    def test_revenue_by_region(self, clean_orders: pd.DataFrame) -> None:
        result = revenue_by_region(derive_order_metrics(clean_orders))
        assert result.loc[0, "region"] == "North"
        assert result.loc[0, "net_revenue"] == pytest.approx(480.0)

    def test_top_products_respects_the_limit(self, clean_orders: pd.DataFrame) -> None:
        result = top_products(derive_order_metrics(clean_orders), limit=2)
        assert len(result) == 2
        assert result.loc[0, "product"] == "Mouse"

    def test_null_dimension_values_are_excluded(self) -> None:
        frame = derive_order_metrics(
            pd.DataFrame(
                {
                    "order_id": ["A", "B"],
                    "category": pd.array(["Electronics", None], dtype="string"),
                    "quantity": [1, 1],
                    "unit_price": [10.0, 10.0],
                }
            )
        )
        assert revenue_by_category(frame)["category"].tolist() == ["Electronics"]

    def test_status_breakdown_labels_missing_values(self) -> None:
        frame = derive_order_metrics(
            pd.DataFrame(
                {
                    "order_id": ["A", "B", "C"],
                    "status": pd.array(["completed", "completed", None], dtype="string"),
                    "quantity": [1, 1, 1],
                    "unit_price": [10.0, 10.0, 10.0],
                }
            )
        )
        result = status_breakdown(frame)
        assert result.loc[0, "status"] == "completed"
        assert result.loc[0, "orders"] == 2
        assert "(missing)" in result["status"].tolist()

    @pytest.mark.parametrize(
        "function", [revenue_by_category, revenue_by_region, top_products, status_breakdown]
    )
    def test_absent_columns_yield_an_empty_frame_not_an_error(self, function: object) -> None:
        result = function(pd.DataFrame({"order_id": ["A"]}))  # type: ignore[operator]
        assert result.empty
