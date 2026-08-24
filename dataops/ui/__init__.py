"""Streamlit presentation layer.

Everything in this package renders objects that :mod:`dataops.pipeline` and its
siblings have already computed. No business rule, threshold or derived number is
defined here — that logic lives in the tested core so it can be exercised without
starting a browser.
"""

from __future__ import annotations

__all__ = ["components", "sections", "state"]
