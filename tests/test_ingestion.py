"""Loading from CSV, Excel and the public API — including the failure modes."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, ClassVar

import pandas as pd
import pytest

from dataops import ingestion
from dataops.ingestion import (
    IngestionError,
    _api_payload_to_frame,
    fetch_orders_from_api,
    list_excel_sheets,
    load_api_fixture,
    load_csv,
    load_excel,
    load_sample,
    sniff_delimiter,
)

CSV_TEXT = "Order ID,QTY,Unit Price\nORD-1,2,24.99\nORD-2,1,10.00\n"


class TestSniffDelimiter:
    @pytest.mark.parametrize(
        ("sample", "expected"),
        [
            ("a,b,c\n1,2,3\n", ","),
            ("a;b;c\n1;2;3\n", ";"),
            ("a\tb\tc\n1\t2\t3\n", "\t"),
            ("a|b|c\n1|2|3\n", "|"),
        ],
    )
    def test_detects_the_common_delimiters(self, sample: str, expected: str) -> None:
        assert sniff_delimiter(sample) == expected

    def test_defaults_to_comma_when_there_is_nothing_to_go_on(self) -> None:
        assert sniff_delimiter("") == ","
        assert sniff_delimiter("single_column\nvalue\n") == ","


class TestLoadCsv:
    def test_reads_values_as_raw_strings(self) -> None:
        # Type inference belongs to normalisation; ingestion must not pre-empt it.
        result = load_csv(CSV_TEXT.encode(), name="orders.csv")
        assert result.frame["QTY"].tolist() == ["2", "1"]
        assert result.row_count == 2
        assert result.source_type == "csv"

    def test_accepts_bytes_paths_and_file_objects(self, tmp_path: Path) -> None:
        path = tmp_path / "orders.csv"
        path.write_text(CSV_TEXT, encoding="utf-8")
        by_path = load_csv(path)
        by_bytes = load_csv(CSV_TEXT.encode())
        by_buffer = load_csv(io.BytesIO(CSV_TEXT.encode()), name="orders.csv")
        for result in (by_path, by_bytes, by_buffer):
            assert result.row_count == 2
        assert by_path.source_name == "orders.csv"

    def test_reads_a_semicolon_file(self) -> None:
        result = load_csv(b"Order ID;QTY\nORD-1;2\n")
        assert list(result.frame.columns) == ["Order ID", "QTY"]

    def test_strips_a_utf8_bom(self) -> None:
        result = load_csv(CSV_TEXT.encode("utf-8-sig"))
        assert next(iter(result.frame.columns)) == "Order ID"

    def test_falls_back_through_encodings_and_warns(self) -> None:
        # cp1252 bytes that are not valid UTF-8.
        data = "Order ID,Customer\nORD-1,Café Ø\n".encode("cp1252")
        result = load_csv(data)
        assert result.row_count == 1
        assert any("decoded as" in w for w in result.warnings)

    def test_skips_ragged_rows_and_reports_them(self) -> None:
        data = b"Order ID,QTY\nORD-1,2\nORD-2,3,STRAY\nORD-3,4\n"
        result = load_csv(data)
        assert result.row_count == 2
        assert any("malformed" in w for w in result.warnings)

    def test_empty_input_is_a_user_facing_error(self) -> None:
        with pytest.raises(IngestionError, match="empty"):
            load_csv(b"   ", name="orders.csv")

    def test_missing_file_is_a_user_facing_error(self, tmp_path: Path) -> None:
        with pytest.raises(IngestionError, match="File not found"):
            load_csv(tmp_path / "nope.csv")

    def test_records_provenance(self) -> None:
        result = load_csv(CSV_TEXT.encode(), name="orders.csv")
        assert "Delimiter" in result.detail
        assert "3 columns" in result.detail


class TestLoadExcel:
    @pytest.fixture
    def workbook(self, tmp_path: Path) -> Path:
        path = tmp_path / "orders.xlsx"
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            pd.DataFrame({"orderId": ["ORD-1"], "qty": [2]}).to_excel(
                writer, sheet_name="Orders", index=False
            )
            pd.DataFrame({"note": ["ignore me"]}).to_excel(
                writer, sheet_name="Notes", index=False
            )
        return path

    def test_lists_sheets_in_workbook_order(self, workbook: Path) -> None:
        assert list_excel_sheets(workbook) == ["Orders", "Notes"]

    def test_reads_the_first_sheet_by_default(self, workbook: Path) -> None:
        result = load_excel(workbook)
        assert list(result.frame.columns) == ["orderId", "qty"]
        assert result.source_type == "xlsx"

    def test_reads_a_named_sheet(self, workbook: Path) -> None:
        result = load_excel(workbook, sheet="Notes")
        assert list(result.frame.columns) == ["note"]

    def test_unknown_sheet_lists_what_is_available(self, workbook: Path) -> None:
        with pytest.raises(IngestionError, match="Available: Orders, Notes"):
            load_excel(workbook, sheet="Missing")

    def test_a_non_workbook_is_a_user_facing_error(self) -> None:
        with pytest.raises(IngestionError):
            load_excel(b"this is not a zip archive at all", name="orders.xlsx")


class TestSamples:
    @pytest.mark.parametrize(
        "filename",
        ["sample_orders_messy.csv", "sample_orders_messy.xlsx", "sample_orders_prior_snapshot.csv"],
    )
    def test_every_bundled_sample_loads(self, filename: str) -> None:
        result = load_sample(filename)
        assert result.row_count > 0
        assert result.source_type == "sample"
        assert "Bundled synthetic sample" in result.detail

    def test_a_missing_sample_says_how_to_regenerate_it(self) -> None:
        with pytest.raises(IngestionError, match="generate_sample_data"):
            load_sample("does_not_exist.csv")


class TestApiPayloadFlattening:
    CARTS: ClassVar[list[dict[str, Any]]] = [
        {
            "id": 1,
            "userId": 3,
            "date": "2024-03-02",
            "products": [{"productId": 10, "quantity": 2}, {"productId": 11, "quantity": 1}],
        }
    ]
    PRODUCTS: ClassVar[list[dict[str, Any]]] = [
        {"id": 10, "title": "Mouse", "category": "electronics", "price": 24.99},
        {"id": 11, "title": "Shirt", "category": "men's clothing", "price": 15.5},
    ]

    def test_expands_one_row_per_order_line(self) -> None:
        frame = _api_payload_to_frame(self.CARTS, self.PRODUCTS)
        assert len(frame) == 2
        assert frame["orderId"].tolist() == ["FS-0001-01", "FS-0001-02"]
        assert frame["quantity"].tolist() == [2, 1]

    def test_keeps_the_apis_own_header_casing(self) -> None:
        # camelCase headers are kept deliberately so the alias mapping is exercised.
        frame = _api_payload_to_frame(self.CARTS, self.PRODUCTS)
        assert list(frame.columns) == [
            "orderId", "orderDate", "customerId", "productName", "category", "quantity", "unitPrice"
        ]

    def test_keeps_the_apis_own_vocabulary_for_normalisation_to_fold(self) -> None:
        frame = _api_payload_to_frame(self.CARTS, self.PRODUCTS)
        assert frame["category"].tolist() == ["electronics", "men's clothing"]

    def test_an_unknown_product_reference_is_left_blank_not_guessed(self) -> None:
        carts = [{"id": 2, "userId": 1, "date": "2024-03-02", "products": [{"productId": 999, "quantity": 1}]}]
        frame = _api_payload_to_frame(carts, self.PRODUCTS)
        assert len(frame) == 1
        assert frame["productName"].isna().all()

    def test_tolerates_malformed_entries(self) -> None:
        carts = [{"id": 3, "userId": 1, "date": "2024-03-02", "products": ["nonsense", None]}, "junk"]
        frame = _api_payload_to_frame(carts, self.PRODUCTS)  # type: ignore[arg-type]
        assert frame.empty

    def test_an_empty_payload_still_has_the_expected_shape(self) -> None:
        frame = _api_payload_to_frame([], [])
        assert frame.empty
        assert "orderId" in frame.columns


class TestApiFetch:
    def test_fixture_is_committed_and_readable(self) -> None:
        carts, products, captured_at = load_api_fixture()
        assert carts and products
        assert captured_at

    def test_network_disabled_uses_the_snapshot_and_says_so(self) -> None:
        result = fetch_orders_from_api(allow_network=False)
        assert result.source_type == "api_fixture"
        assert result.row_count > 0
        assert any("offline snapshot" in w for w in result.warnings)

    def test_an_unreachable_api_degrades_instead_of_raising(self) -> None:
        # A third-party outage must never take down a page a client is looking at.
        result = fetch_orders_from_api(base_url="http://127.0.0.1:9", timeout=0.05)
        assert result.source_type == "api_fixture"
        assert result.row_count > 0
        assert any("Live API unavailable" in w for w in result.warnings)

    def test_a_successful_fetch_is_used(self, monkeypatch: pytest.MonkeyPatch) -> None:
        payloads = {
            "/carts": [{"id": 1, "userId": 2, "date": "2024-03-02",
                        "products": [{"productId": 10, "quantity": 2}]}],
            "/products": [{"id": 10, "title": "Mouse", "category": "electronics", "price": 24.99}],
        }

        class FakeResponse:
            def __init__(self, payload: object) -> None:
                self._payload = payload

            def raise_for_status(self) -> None:
                return None

            def json(self) -> object:
                return self._payload

        class FakeSession:
            def __enter__(self) -> FakeSession:
                return self

            def __exit__(self, *exc: object) -> None:
                return None

            def get(self, url: str, **_: object) -> FakeResponse:
                key = "/carts" if url.endswith("/carts") else "/products"
                return FakeResponse(payloads[key])

        import requests

        monkeypatch.setattr(requests, "Session", FakeSession)
        result = fetch_orders_from_api()
        assert result.source_type == "api"
        assert result.row_count == 1
        assert result.warnings == []

    def test_an_unexpected_payload_shape_falls_back(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class FakeResponse:
            def raise_for_status(self) -> None:
                return None

            def json(self) -> object:
                return {"unexpected": "shape"}

        class FakeSession:
            def __enter__(self) -> FakeSession:
                return self

            def __exit__(self, *exc: object) -> None:
                return None

            def get(self, *_: object, **__: object) -> FakeResponse:
                return FakeResponse()

        import requests

        monkeypatch.setattr(requests, "Session", FakeSession)
        result = fetch_orders_from_api()
        assert result.source_type == "api_fixture"

    def test_a_missing_fixture_says_how_to_regenerate_it(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(ingestion, "FIXTURE_PATH", tmp_path / "absent.json")
        with pytest.raises(IngestionError, match="refresh_api_fixture"):
            load_api_fixture()

    def test_fixture_file_is_valid_json_with_the_expected_keys(self) -> None:
        payload = json.loads(ingestion.FIXTURE_PATH.read_text(encoding="utf-8"))
        assert {"source", "captured_at", "carts", "products"} <= set(payload)

    @pytest.mark.integration
    def test_live_api_returns_order_lines(self) -> None:
        result = fetch_orders_from_api(limit=5)
        assert result.source_type in {"api", "api_fixture"}
        assert result.row_count > 0
