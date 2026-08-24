"""Loading data from the three supported sources: CSV, XLSX and one public API.

Ingestion deliberately does **no** cleaning. Its only jobs are to get bytes into
a dataframe without losing fidelity, and to fail with a message a non-technical
user can act on. All type inference is left to :mod:`dataops.normalization`,
which is why CSV values are read as raw strings.
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Literal

import pandas as pd

SourceType = Literal["csv", "xlsx", "api", "api_fixture", "sample"]

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FIXTURE_PATH = DATA_DIR / "fixtures" / "fakestore_snapshot.json"

#: The single external API used by the demo. No key, no account, public docs.
API_BASE_URL = "https://fakestoreapi.com"
API_TIMEOUT_SECONDS = 8.0
API_DEFAULT_LIMIT = 25

_ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")
_DELIMITERS = ",;\t|"
_MAX_BAD_LINES_REPORTED = 5


class IngestionError(RuntimeError):
    """Raised when a source cannot be read at all, with a user-facing message."""


@dataclass
class LoadResult:
    """A raw dataframe plus provenance for the audit trail."""

    frame: pd.DataFrame
    source_name: str
    source_type: SourceType
    detail: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def row_count(self) -> int:
        return len(self.frame)


# --------------------------------------------------------------------------- #
# Byte plumbing
# --------------------------------------------------------------------------- #
def _read_bytes(source: str | Path | bytes | BinaryIO) -> bytes:
    if isinstance(source, bytes):
        return source
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise IngestionError(f"File not found: {path}")
        return path.read_bytes()
    if hasattr(source, "read"):
        if hasattr(source, "seek"):
            # A non-seekable stream is read from wherever it already is.
            with contextlib.suppress(OSError, ValueError):
                source.seek(0)
        data = source.read()
        return data if isinstance(data, bytes) else str(data).encode("utf-8")
    raise IngestionError(f"Unsupported source type: {type(source).__name__}")


def _source_name(source: object, fallback: str) -> str:
    for attr in ("name", "filename"):
        value = getattr(source, attr, None)
        if isinstance(value, str) and value:
            return Path(value).name
    if isinstance(source, (str, Path)):
        return Path(source).name
    return fallback


def _decode(data: bytes) -> tuple[str, str]:
    """Decode bytes with a fixed encoding precedence; latin-1 always succeeds."""
    for encoding in _ENCODINGS:
        try:
            return data.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1", errors="replace"), "latin-1 (with replacements)"


def sniff_delimiter(sample: str) -> str:
    """Pick the field delimiter deterministically, defaulting to a comma."""
    if not sample.strip():
        return ","
    try:
        return csv.Sniffer().sniff(sample, delimiters=_DELIMITERS).delimiter
    except csv.Error:
        first_line = sample.splitlines()[0] if sample.splitlines() else ""
        counts = {d: first_line.count(d) for d in _DELIMITERS}
        best = max(counts, key=lambda d: counts[d])
        return best if counts[best] > 0 else ","


# --------------------------------------------------------------------------- #
# CSV
# --------------------------------------------------------------------------- #
def load_csv(source: str | Path | bytes | BinaryIO, *, name: str | None = None) -> LoadResult:
    """Read a CSV into raw string columns, tolerating ragged rows.

    Rows with the wrong number of fields are skipped and reported rather than
    raising, because a client's export very often has a stray line in it.
    """
    data = _read_bytes(source)
    display_name = name or _source_name(source, "uploaded.csv")
    if not data.strip():
        raise IngestionError(f"{display_name} is empty — there is nothing to read.")

    text, encoding = _decode(data)
    warnings: list[str] = []
    if encoding != "utf-8-sig" and encoding != "utf-8":
        warnings.append(f"File decoded as {encoding} (not valid UTF-8).")

    delimiter = sniff_delimiter(text[:8192])
    bad_lines: list[list[str]] = []

    def _collect_bad_line(line: list[str]) -> None:
        bad_lines.append(line)
        return None

    try:
        frame = pd.read_csv(
            io.StringIO(text),
            sep=delimiter,
            dtype=str,
            keep_default_na=False,
            engine="python",
            on_bad_lines=_collect_bad_line,
            skip_blank_lines=True,
        )
    except pd.errors.EmptyDataError as exc:
        raise IngestionError(f"{display_name} contains no columns to parse.") from exc
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        raise IngestionError(f"{display_name} could not be parsed as CSV: {exc}") from exc

    if bad_lines:
        preview = "; ".join(delimiter.join(line)[:60] for line in bad_lines[:_MAX_BAD_LINES_REPORTED])
        warnings.append(
            f"{len(bad_lines)} malformed row(s) skipped because the field count did not "
            f"match the header. First examples: {preview}"
        )

    detail = f"Delimiter {delimiter!r}, encoding {encoding}, {len(frame.columns)} columns."
    return LoadResult(frame, display_name, "csv", detail, warnings)


# --------------------------------------------------------------------------- #
# Excel
# --------------------------------------------------------------------------- #
def list_excel_sheets(source: str | Path | bytes | BinaryIO) -> list[str]:
    """Sheet names in workbook order."""
    data = _read_bytes(source)
    try:
        with pd.ExcelFile(io.BytesIO(data), engine="openpyxl") as book:
            return [str(s) for s in book.sheet_names]
    except (zipfile.BadZipFile, ValueError, KeyError) as exc:
        raise IngestionError(f"Could not open the workbook: {exc}") from exc


def load_excel(
    source: str | Path | bytes | BinaryIO,
    *,
    sheet: str | int | None = None,
    name: str | None = None,
) -> LoadResult:
    """Read one worksheet, keeping Excel's own types for dates and numbers."""
    data = _read_bytes(source)
    display_name = name or _source_name(source, "uploaded.xlsx")
    if not data.strip():
        raise IngestionError(f"{display_name} is empty — there is nothing to read.")

    try:
        with pd.ExcelFile(io.BytesIO(data), engine="openpyxl") as book:
            sheet_names = [str(s) for s in book.sheet_names]
            target: str | int = sheet if sheet is not None else 0
            if isinstance(target, str) and target not in sheet_names:
                raise IngestionError(
                    f"Sheet {target!r} is not in {display_name}. Available: {', '.join(sheet_names)}"
                )
            frame = book.parse(target, dtype=object)
            resolved = target if isinstance(target, str) else sheet_names[target]
    except IngestionError:
        raise
    except (zipfile.BadZipFile, KeyError, ValueError, TypeError) as exc:
        raise IngestionError(f"{display_name} could not be read as an Excel workbook: {exc}") from exc

    detail = f"Sheet {resolved!r} of {len(sheet_names)}, {len(frame.columns)} columns."
    return LoadResult(frame, display_name, "xlsx", detail)


# --------------------------------------------------------------------------- #
# Bundled samples
# --------------------------------------------------------------------------- #
SAMPLE_FILES: dict[str, str] = {
    "Messy orders (CSV)": "sample_orders_messy.csv",
    "Messy orders (XLSX)": "sample_orders_messy.xlsx",
    "Prior snapshot for reconciliation (CSV)": "sample_orders_prior_snapshot.csv",
}


def sample_path(filename: str) -> Path:
    path = DATA_DIR / filename
    if not path.exists():
        raise IngestionError(
            f"Sample file {filename} is missing. Regenerate it with "
            f"`python scripts/generate_sample_data.py`."
        )
    return path


def load_sample(filename: str) -> LoadResult:
    """Load one of the bundled synthetic datasets."""
    path = sample_path(filename)
    result = load_excel(path) if path.suffix.lower() in {".xlsx", ".xlsm"} else load_csv(path)
    result.source_type = "sample"
    result.detail = f"Bundled synthetic sample. {result.detail}"
    return result


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def _api_payload_to_frame(carts: list[dict[str, Any]], products: list[dict[str, Any]]) -> pd.DataFrame:
    """Flatten cart + product JSON into one row per order line.

    Only fields the API actually provides are emitted. Headers deliberately keep
    the API's camelCase so the normalisation layer's alias mapping is exercised.
    Missing product references are left blank rather than guessed.
    """
    catalogue = {
        int(p["id"]): p for p in products if isinstance(p, dict) and p.get("id") is not None
    }
    rows: list[dict[str, Any]] = []

    for cart in carts:
        if not isinstance(cart, dict):
            continue
        cart_id = cart.get("id")
        lines = cart.get("products") or []
        for position, line in enumerate(lines, start=1):
            if not isinstance(line, dict):
                continue
            product = catalogue.get(_as_int(line.get("productId")), {})
            rows.append(
                {
                    "orderId": f"FS-{_as_int(cart_id):04d}-{position:02d}"
                    if cart_id is not None
                    else None,
                    "orderDate": cart.get("date"),
                    "customerId": f"CUST-{_as_int(cart.get('userId')):04d}"
                    if cart.get("userId") is not None
                    else None,
                    "productName": product.get("title"),
                    "category": product.get("category"),
                    "quantity": line.get("quantity"),
                    "unitPrice": product.get("price"),
                }
            )

    columns = [
        "orderId",
        "orderDate",
        "customerId",
        "productName",
        "category",
        "quantity",
        "unitPrice",
    ]
    return pd.DataFrame(rows, columns=columns)


def _as_int(value: object) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return -1


def load_api_fixture() -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Read the committed API snapshot used when the network is unavailable."""
    if not FIXTURE_PATH.exists():
        raise IngestionError(
            "The offline API snapshot is missing. Regenerate it with "
            "`python scripts/refresh_api_fixture.py`."
        )
    payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    return (
        list(payload.get("carts", [])),
        list(payload.get("products", [])),
        str(payload.get("captured_at", "unknown date")),
    )


def fetch_orders_from_api(
    *,
    limit: int = API_DEFAULT_LIMIT,
    timeout: float = API_TIMEOUT_SECONDS,
    allow_network: bool = True,
    base_url: str = API_BASE_URL,
) -> LoadResult:
    """Fetch order lines from the public store API, falling back to a fixture.

    The public demo must never show an error page because a third-party service
    is down, so any failure — network, HTTP status, malformed JSON, unexpected
    shape — degrades to the committed snapshot and says so in ``warnings``.
    """
    warnings: list[str] = []

    if allow_network:
        try:
            import requests

            with requests.Session() as session:
                carts_response = session.get(
                    f"{base_url}/carts", params={"limit": limit}, timeout=timeout
                )
                carts_response.raise_for_status()
                products_response = session.get(f"{base_url}/products", timeout=timeout)
                products_response.raise_for_status()
                carts = carts_response.json()
                products = products_response.json()

            if not isinstance(carts, list) or not isinstance(products, list) or not carts:
                raise ValueError("API returned an unexpected payload shape")

            frame = _api_payload_to_frame(carts, products)
            return LoadResult(
                frame,
                f"{base_url}/carts",
                "api",
                f"Live fetch: {len(carts)} carts expanded to {len(frame)} order lines.",
                warnings,
            )
        except Exception as exc:
            warnings.append(f"Live API unavailable ({type(exc).__name__}: {exc}). Using the offline snapshot.")
    else:
        warnings.append("Network access disabled for this run. Using the offline snapshot.")

    carts, products, captured_at = load_api_fixture()
    frame = _api_payload_to_frame(carts[:limit], products)
    return LoadResult(
        frame,
        f"{base_url}/carts (offline snapshot)",
        "api_fixture",
        f"Committed snapshot captured {captured_at}: "
        f"{min(len(carts), limit)} carts expanded to {len(frame)} order lines.",
        warnings,
    )
