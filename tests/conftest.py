"""Shared fixtures.

Two kinds of input are used deliberately:

* small hand-built frames, where the expected answer can be stated exactly and a
  failure points at one rule;
* the committed sample files, where the assertions are invariants rather than
  magic numbers, so regenerating the samples does not invalidate the suite.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from dataops.ingestion import LoadResult, load_sample
from dataops.pipeline import PipelineResult, run_pipeline

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"


@pytest.fixture(scope="session")
def data_dir() -> Path:
    return DATA_DIR


@pytest.fixture
def raw_orders() -> pd.DataFrame:
    """A tiny messy dataset exercising one instance of each defect class.

    Eight rows, each with a known problem, so a failing assertion names the rule
    that broke rather than "something in the pipeline changed".
    """
    return pd.DataFrame(
        {
            "Order ID": [
                " ord-0001 ",
                "ORD-0002",
                "ORD-0003",
                "ORD-0004",
                "ORD-0002",  # duplicate business key
                "ORD-0006",
                "ORD-0007",
                "ORD-0008",
            ],
            " Order Date ": [
                "2024-01-15",
                "02/20/2024",  # US numeric
                "15-Mar-2024",
                "not a date",  # unparseable
                "2024-05-01",
                "2024-06-10",
                "",  # missing, required
                "2024-06-30",
            ],
            "Cust ID": [
                "cust-1",
                "CUST-2",
                "CUST-3",
                "CUST-4",
                "CUST-2",
                "N/A",  # null token in a required column
                "CUST-7",
                "CUST-8",
            ],
            "Region": ["north", "SOUTH", "Eastern", "west", "Nrth", "North", "South", "East"],
            "Sales Channel": ["web", "in-store", "partner", "online", "retail", "online", "retail", "online"],
            "Product Name": ["Mouse", "Desk", "Paper", "Lamp", "Desk", "Chair", "Mouse", "Lamp"],
            "Category": [
                "electronics",
                "furniture",
                "office-supplies",
                "Gadgets",  # outside the vocabulary
                "furniture",
                "Furniture",
                "Electronics",
                "Home & Kitchen",
            ],
            "QTY": ["2", "1", "twelve", "3", "-4", "5", "2", "0"],
            "Unit Price": ["$24.99", "1,299.00", "6.75", "42.30", "289.00", "USD 165.00", "24.99", "19.95"],
            "Discount %": ["10%", "0", "5", "150", "", "20", "0", "0"],
            "Order Status": ["completed", "Complete", "canceled", "pending", "REFUNDED", "open", "completed", "completed"],
        }
    )


@pytest.fixture
def clean_orders() -> pd.DataFrame:
    """A canonical, already-normalised frame for analytics and reconciliation."""
    return pd.DataFrame(
        {
            "source_row": [2, 3, 4, 5],
            "order_id": ["ORD-1", "ORD-2", "ORD-3", "ORD-4"],
            "order_date": pd.to_datetime(["2024-01-10", "2024-01-20", "2024-02-05", "2024-02-25"]),
            "customer_id": ["CUST-1", "CUST-2", "CUST-1", "CUST-3"],
            "region": pd.array(["North", "South", "North", "West"], dtype="string"),
            "category": pd.array(
                ["Electronics", "Furniture", "Electronics", "Apparel"], dtype="string"
            ),
            "product": pd.array(["Mouse", "Desk", "Mouse", "Polo"], dtype="string"),
            "quantity": pd.array([2, 1, 3, 4], dtype="Int64"),
            "unit_price": pd.array([100.0, 200.0, 100.0, 50.0], dtype="Float64"),
            "discount_pct": pd.array([10.0, 0.0, 0.0, 50.0], dtype="Float64"),
            "status": pd.array(
                ["completed", "completed", "pending", "completed"], dtype="string"
            ),
        }
    )


@pytest.fixture(scope="session")
def messy_csv_source() -> LoadResult:
    return load_sample("sample_orders_messy.csv")


@pytest.fixture(scope="session")
def messy_csv_result(messy_csv_source: LoadResult) -> PipelineResult:
    """One full pipeline run over the committed CSV sample, shared by the suite."""
    return run_pipeline(messy_csv_source)
