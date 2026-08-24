"""Capture a snapshot of the public API so the demo works offline.

Run from the repository root::

    python scripts/refresh_api_fixture.py

The snapshot is committed to the repository. Streamlit Community Cloud can reach
the internet, but a third-party demo API going down should never break a page a
client is looking at, so ``dataops.ingestion.fetch_orders_from_api`` falls back
to this file automatically and says so in the UI.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import requests

BASE_URL = "https://fakestoreapi.com"
CART_LIMIT = 25
TIMEOUT = 20.0
OUTPUT = Path(__file__).resolve().parent.parent / "data" / "fixtures" / "fakestore_snapshot.json"


def main() -> None:
    with requests.Session() as session:
        carts = session.get(f"{BASE_URL}/carts", params={"limit": CART_LIMIT}, timeout=TIMEOUT)
        carts.raise_for_status()
        products = session.get(f"{BASE_URL}/products", timeout=TIMEOUT)
        products.raise_for_status()

    payload = {
        "source": BASE_URL,
        "captured_at": datetime.now(UTC).date().isoformat(),
        "note": "Public demo API with no authentication. Synthetic catalogue data.",
        "carts": carts.json(),
        "products": products.json(),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote {OUTPUT} ({len(payload['carts'])} carts, {len(payload['products'])} products)")


if __name__ == "__main__":
    main()
