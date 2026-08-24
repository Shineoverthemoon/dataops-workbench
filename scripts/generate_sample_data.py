"""Generate the synthetic sample datasets shipped with the demo.

Run from the repository root::

    python scripts/generate_sample_data.py

The **data content** is deterministic: the fixed seed always produces the same
records, in the same order, with the same values, so the committed samples can be
regenerated and diffed on their content. File *container* metadata is not
guaranteed to be byte-identical across platforms — CSV line endings differ
between Windows and POSIX, and an ``.xlsx`` is a zip archive carrying a creation
timestamp in ``docProps/core.xml``. Compare regenerated samples by parsed content
(or after normalising line endings), not by raw file hash.

No real customer, employer or personal data is used — every name, product and
identifier here is invented.

Three files are produced in ``data/``:

``sample_orders_messy.csv``
    The headline demo file: 300 clean base records, which defect injection grows
    to 317 source rows by appending 8 exact duplicates, 6 rows that reuse an
    existing ``order_id`` with different values, and 3 entirely blank rows. Every
    defect class the workbench is built to find is represented, under untidy
    human-written headers.
``sample_orders_messy.xlsx``
    The same 317 rows exported from "a different system": camelCase headers,
    native Excel dates and numbers, and a stray blank trailing column.
``sample_orders_prior_snapshot.csv``
    Last month's export for the reconciliation demo: 298 rows, built from the
    300 base records less 10 that did not exist yet, plus 8 since archived.
"""

from __future__ import annotations

import contextlib
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

SEED = 20240501
BASE_ROWS = 300
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

START_DATE = date(2024, 1, 1)
END_DATE = date(2024, 6, 30)

# --------------------------------------------------------------------------- #
# Catalogue
# --------------------------------------------------------------------------- #
CATALOGUE: dict[str, list[tuple[str, float]]] = {
    "Electronics": [
        ("Wireless Mouse", 24.99),
        ("USB-C Docking Hub", 89.50),
        ("27in 4K Monitor", 379.00),
        ("Mechanical Keyboard", 119.95),
        ("Noise Cancelling Headset", 199.00),
    ],
    "Furniture": [
        ("Ergonomic Task Chair", 289.00),
        ("Sit-Stand Desk 140cm", 549.00),
        ("Two-Drawer Filing Cabinet", 165.00),
        ("Open Bookshelf", 132.50),
    ],
    "Office Supplies": [
        ("A4 Paper Ream", 6.75),
        ("Whiteboard Marker Pack", 11.40),
        ("Heavy Duty Stapler", 18.20),
        ("Desk Organiser Tray", 22.00),
    ],
    "Apparel": [
        ("Branded Polo Shirt", 27.50),
        ("Softshell Fleece Jacket", 64.00),
    ],
    "Home & Kitchen": [
        ("Filter Coffee Machine", 74.99),
        ("Insulated Water Bottle", 19.95),
        ("LED Desk Lamp", 42.30),
    ],
}

REGIONS = ["North", "South", "East", "West"]
CHANNELS = ["online", "retail", "partner"]
STATUS_WEIGHTS = [("completed", 72), ("pending", 14), ("cancelled", 9), ("refunded", 5)]
DISCOUNTS = [0.0, 0.0, 0.0, 5.0, 5.0, 10.0, 15.0, 20.0]

FIRST_NAMES = [
    "Amara", "Bea", "Caleb", "Dilan", "Elena", "Farid", "Greta", "Hana", "Ivo", "Jonas",
    "Kiara", "Liam", "Mira", "Nadia", "Omar", "Petra", "Quinn", "Rosa", "Sami", "Tomas",
]
LAST_NAMES = [
    "Alvarez", "Bell", "Cortez", "Duarte", "Engel", "Farrow", "Gupta", "Hollis", "Iversen",
    "Jansen", "Kowal", "Lindqvist", "Moreau", "Novak", "Okafor", "Pereira", "Rossi", "Sandoval",
    "Takeda", "Vance",
]


def weighted_choice(rng: random.Random, options: list[tuple[str, int]]) -> str:
    total = sum(weight for _, weight in options)
    pick = rng.randrange(total)
    running = 0
    for value, weight in options:
        running += weight
        if pick < running:
            return value
    return options[-1][0]  # pragma: no cover - unreachable with positive weights


# --------------------------------------------------------------------------- #
# Clean base records
# --------------------------------------------------------------------------- #
def build_customers(rng: random.Random, count: int = 60) -> list[tuple[str, str]]:
    customers: list[tuple[str, str]] = []
    for index in range(1, count + 1):
        name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
        customers.append((f"CUST-{index:04d}", name))
    return customers


def build_base_records(rng: random.Random) -> list[dict[str, Any]]:
    """Clean, internally consistent order lines before any defects are added."""
    customers = build_customers(rng)
    span = (END_DATE - START_DATE).days
    records: list[dict[str, Any]] = []

    for index in range(BASE_ROWS):
        category = rng.choice(list(CATALOGUE))
        product, price = rng.choice(CATALOGUE[category])
        customer_id, customer_name = rng.choice(customers)
        # A mild upward trend over the half-year keeps the time series readable.
        day_offset = int(rng.triangular(0, span, span * 0.65))
        records.append(
            {
                "order_id": f"ORD-{10001 + index}",
                "order_date": START_DATE + timedelta(days=day_offset),
                "customer_id": customer_id,
                "customer_name": customer_name,
                "region": rng.choice(REGIONS),
                "channel": rng.choice(CHANNELS),
                "product": product,
                "category": category,
                "quantity": rng.randint(1, 8),
                "unit_price": price,
                "discount_pct": rng.choice(DISCOUNTS),
                "status": weighted_choice(rng, STATUS_WEIGHTS),
                "internal_notes": "",
            }
        )
    return records


# --------------------------------------------------------------------------- #
# Defect injection
# --------------------------------------------------------------------------- #
DATE_RENDERERS = (
    lambda d: d.isoformat(),
    lambda d: d.strftime("%m/%d/%Y"),
    lambda d: d.strftime("%d-%b-%Y"),
    lambda d: d.strftime("%B %d, %Y"),
    lambda d: d.strftime("%Y/%m/%d"),
)

PRICE_RENDERERS = (
    lambda p: f"{p:.2f}",
    lambda p: f"${p:,.2f}",
    lambda p: f"  {p:.2f} ",
    lambda p: f"USD {p:.2f}",
)


def _pad(rng: random.Random, text: str) -> str:
    return f"{' ' * rng.randint(1, 3)}{text}{' ' * rng.randint(0, 2)}"


def apply_defects(records: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    """Turn clean records into the kind of file that actually lands in an inbox."""
    messy: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        row = dict(record)

        # Dates arrive in whatever format the exporting system felt like using.
        row["order_date"] = DATE_RENDERERS[index % len(DATE_RENDERERS)](record["order_date"])
        row["unit_price"] = PRICE_RENDERERS[index % len(PRICE_RENDERERS)](record["unit_price"])
        row["quantity"] = str(record["quantity"])
        row["discount_pct"] = (
            f"{record['discount_pct']:.0f}%" if index % 5 == 0 else f"{record['discount_pct']:g}"
        )

        # Inconsistent casing and stray whitespace from manual editing.
        if index % 4 == 0:
            row["region"] = row["region"].upper()
        elif index % 7 == 0:
            row["region"] = row["region"].lower()
        if index % 3 == 0:
            row["category"] = row["category"].lower()
        elif index % 11 == 0:
            row["category"] = row["category"].replace(" ", "-")
        if index % 6 == 0:
            row["status"] = row["status"].capitalize()
        elif index % 13 == 0:
            row["status"] = "canceled" if row["status"] == "cancelled" else row["status"].upper()
        if index % 5 == 0:
            row["channel"] = "in-store" if row["channel"] == "retail" else row["channel"].title()
        if index % 8 == 0:
            row["customer_name"] = _pad(rng, str(row["customer_name"]))
        if index % 9 == 0:
            row["product"] = _pad(rng, str(row["product"]))
        if index % 10 == 0:
            row["order_id"] = _pad(rng, str(row["order_id"]))

        messy.append(row)

    _inject_missing_values(messy)
    _inject_malformed_values(messy)
    _inject_impossible_values(messy)
    _inject_unknown_categories(messy)
    _inject_outliers(messy)
    _inject_notes(messy, rng)
    return messy


def _inject_missing_values(rows: list[dict[str, Any]]) -> None:
    """Blank cells, spelled the six different ways real exports spell them."""
    blanks = ["", "  ", "N/A", "null", "-", "NULL"]
    optional_targets = [
        (4, "customer_name"), (17, "region"), (23, "channel"), (31, "status"),
        (46, "discount_pct"), (58, "region"), (67, "customer_name"), (79, "channel"),
        (88, "status"), (94, "discount_pct"), (112, "category"), (127, "product"),
        (140, "region"), (156, "channel"), (171, "customer_name"), (188, "status"),
        (203, "discount_pct"), (219, "category"),
    ]
    for position, (index, column) in enumerate(optional_targets):
        rows[index][column] = blanks[position % len(blanks)]

    required_targets = [
        (12, "customer_id"), (55, "order_date"), (101, "quantity"),
        (149, "unit_price"), (207, "customer_id"), (263, "order_date"),
    ]
    for position, (index, column) in enumerate(required_targets):
        rows[index][column] = blanks[position % len(blanks)]


def _inject_malformed_values(rows: list[dict[str, Any]]) -> None:
    """Values that look like data but cannot be converted."""
    rows[33]["quantity"] = "twelve"
    rows[74]["quantity"] = "3.5"
    rows[161]["unit_price"] = "1.2.3"
    rows[198]["unit_price"] = "price on request"
    rows[241]["discount_pct"] = "ten percent"

    rows[21]["order_date"] = "2024-13-45"
    rows[96]["order_date"] = "not a date"
    rows[177]["order_date"] = "31/02/2024"


def _inject_impossible_values(rows: list[dict[str, Any]]) -> None:
    """Values that parse fine but cannot be true for an order."""
    for index in (39, 118, 231):
        rows[index]["quantity"] = "-2"
    for index in (64, 190):
        rows[index]["quantity"] = "0"
    for index in (85, 244):
        rows[index]["unit_price"] = "-49.99"
    rows[52]["discount_pct"] = "150"
    rows[173]["discount_pct"] = "-5"


def _inject_unknown_categories(rows: list[dict[str, Any]]) -> None:
    """Labels outside the controlled vocabulary — typos and rogue values."""
    rows[27]["region"] = "Nrth"
    rows[142]["region"] = "Central"
    rows[70]["category"] = "Gadgets"
    rows[215]["category"] = "Misc"
    rows[133]["status"] = "backordered"
    rows[249]["channel"] = "telesales"


def _inject_outliers(rows: list[dict[str, Any]]) -> None:
    """Two order lines that are almost certainly a keying error."""
    rows[108]["quantity"] = "4000"
    rows[256]["unit_price"] = "$189,999.99"


def _inject_notes(rows: list[dict[str, Any]], rng: random.Random) -> None:
    """An unexpected free-text column, as every real export seems to have."""
    notes = ["", "", "", "", "", "check PO", "priority", "call back", "", "resend invoice"]
    for index, row in enumerate(rows):
        row["internal_notes"] = notes[(index * 3 + rng.randint(0, 1)) % len(notes)]


def append_structural_defects(rows: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    """Exact duplicates, conflicting duplicate keys and blank rows."""
    result = list(rows)

    # Eight rows pasted in twice — the classic spreadsheet merge accident.
    for index in (3, 45, 91, 137, 168, 202, 235, 271):
        result.append(dict(rows[index]))

    # Six rows that reuse an existing order_id with different values, which is
    # worse than a duplicate: two versions of the truth for one key.
    for index in (8, 60, 115, 159, 210, 258):
        conflicting = dict(rows[index])
        conflicting["quantity"] = str(int(rng.randint(1, 9)))
        conflicting["status"] = "pending"
        conflicting["internal_notes"] = "amended"
        result.append(conflicting)

    blank = dict.fromkeys(rows[0], "")
    result.extend([dict(blank), dict(blank), dict(blank)])
    return result


# --------------------------------------------------------------------------- #
# Prior snapshot for the reconciliation demo
# --------------------------------------------------------------------------- #
ONLY_IN_CURRENT = (5, 29, 66, 104, 145, 181, 222, 267, 289, 297)
CHANGED_ROWS = (
    2, 14, 26, 38, 50, 62, 75, 87, 99, 111, 123, 135, 147, 158, 170,
    182, 194, 206, 218, 229, 240, 252, 264, 276, 288,
)
ONLY_IN_COMPARISON_COUNT = 8


def build_prior_snapshot(messy: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    """Last month's export: mostly the same rows, with realistic drift.

    Built from the *same strings* as the current file so that rows nobody
    touched reconcile as unchanged once both sides are normalised.
    """
    prior: list[dict[str, Any]] = []
    for index, row in enumerate(messy):
        if index in ONLY_IN_CURRENT:
            continue  # the row did not exist last month
        record = dict(row)
        if index in CHANGED_ROWS:
            # Statuses progress and quantities get corrected between exports.
            record["status"] = "pending"
            record["quantity"] = str(max(1, rng.randint(1, 6)))
            if index % 3 == 0:
                record["discount_pct"] = "0"
        prior.append(record)

    # Rows that were cancelled out of the source system since last month.
    for offset in range(ONLY_IN_COMPARISON_COUNT):
        template = dict(messy[offset * 7 + 1])
        template["order_id"] = f"ORD-99{offset:03d}"
        template["status"] = "cancelled"
        template["internal_notes"] = "archived"
        prior.append(template)

    return prior


# --------------------------------------------------------------------------- #
# Writers
# --------------------------------------------------------------------------- #
CSV_HEADERS = {
    "order_id": "Order ID",
    "order_date": " Order Date",
    "customer_id": "Cust ID",
    "customer_name": "Customer Name ",
    "region": "Region",
    "channel": "Sales Channel",
    "product": "Product Name",
    "category": "Category",
    "quantity": "QTY",
    "unit_price": "Unit Price",
    "discount_pct": "Discount %",
    "status": "Order Status",
    "internal_notes": "internal notes",
}

XLSX_HEADERS = {
    "order_id": "orderId",
    "order_date": "orderDate",
    "customer_id": "customerId",
    "customer_name": "customerName",
    "region": "region",
    "channel": "salesChannel",
    "product": "productName",
    "category": "category",
    "quantity": "qty",
    "unit_price": "unitPrice",
    "discount_pct": "discountPercent",
    "status": "orderStatus",
    "internal_notes": "internalNotes",
}

PRIOR_HEADERS = {
    "order_id": "order_id",
    "order_date": "order_date",
    "customer_id": "customer_id",
    "customer_name": "customer_name",
    "region": "region",
    "channel": "channel",
    "product": "product",
    "category": "category",
    "quantity": "quantity",
    "unit_price": "unit_price",
    "discount_pct": "discount_pct",
    "status": "status",
    "internal_notes": "internal_notes",
}


def to_frame(rows: list[dict[str, Any]], headers: dict[str, str]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=list(headers))
    return frame.rename(columns=headers)


def write_xlsx(rows: list[dict[str, Any]], path: Path) -> None:
    """Write the Excel variant with native types and a stray blank column."""
    frame = to_frame(rows, XLSX_HEADERS).astype(object)

    # Excel would have stored well-formed dates and prices as real values.
    for position in range(0, len(frame), 3):
        raw_date = frame.iat[position, frame.columns.get_loc("orderDate")]
        parsed = pd.to_datetime(raw_date, errors="coerce", format="%Y-%m-%d")
        if not pd.isna(parsed):
            frame.iat[position, frame.columns.get_loc("orderDate")] = parsed.to_pydatetime()
        raw_price = str(frame.iat[position, frame.columns.get_loc("unitPrice")]).strip()
        # Prices carrying a currency symbol stay as text, exactly as they would.
        with contextlib.suppress(ValueError):
            frame.iat[position, frame.columns.get_loc("unitPrice")] = float(raw_price)

    frame[""] = ""  # the empty trailing column every export seems to grow
    frame.to_excel(path, index=False, engine="openpyxl")


def main() -> None:
    rng = random.Random(SEED)
    base = build_base_records(rng)
    messy = apply_defects(base, rng)
    prior = build_prior_snapshot(messy, rng)
    current = append_structural_defects(messy, rng)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = DATA_DIR / "sample_orders_messy.csv"
    xlsx_path = DATA_DIR / "sample_orders_messy.xlsx"
    prior_path = DATA_DIR / "sample_orders_prior_snapshot.csv"

    to_frame(current, CSV_HEADERS).to_csv(csv_path, index=False)
    write_xlsx(current, xlsx_path)
    to_frame(prior, PRIOR_HEADERS).to_csv(prior_path, index=False)

    print(f"Wrote {csv_path} ({len(current)} rows)")
    print(f"Wrote {xlsx_path} ({len(current)} rows)")
    print(f"Wrote {prior_path} ({len(prior)} rows)")


if __name__ == "__main__":
    main()
