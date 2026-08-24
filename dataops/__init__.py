"""DataOps Workbench — deterministic ingestion, cleaning, validation and reporting.

The package is deliberately layered so the Streamlit UI stays thin:

``schema``          canonical column contract, aliases, controlled vocabularies
``ingestion``       CSV / XLSX / public-API loading with explicit failure modes
``normalization``   header mapping, whitespace, null and type canonicalisation
``profiling``       dataset and column level summaries
``validation``      declarative rule engine producing a row-level issue ledger
``analytics``       derived business columns, KPIs and chart-ready frames
``reconciliation``  key-based diff between two dataset snapshots
``reporting``       CSV / JSON / Markdown / ZIP export artefacts
``pipeline``        single tested entry point wiring the stages together
"""

from __future__ import annotations

__version__ = "1.0.0"

__all__ = ["__version__"]
