"""Smoke tests that the Streamlit app renders without raising.

These deliberately assert almost nothing about *content* — the business numbers
are asserted in the other modules, against the core, without a Streamlit runtime.
What they cover is the seam the unit tests cannot reach: that `app.py` wires the
sidebar to the pipeline correctly and that every widget call is valid for the
installed Streamlit version.

That seam is worth a test. An earlier revision passed ``height=None`` to
``st.dataframe``, which is rejected at runtime: the whole app crashed on every
data source while the module still imported cleanly and the server still served
its index page.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = 180


def _run() -> AppTest:
    return AppTest.from_file(APP, default_timeout=TIMEOUT).run()


def _assert_clean(app: AppTest) -> None:
    """No uncaught exception, and no error widget rendered to the user."""
    assert not app.exception, [str(e.value) for e in app.exception]
    assert not app.error, [e.value for e in app.error]


@pytest.fixture(scope="module")
def default_app() -> AppTest:
    """The landing state: bundled CSV sample plus the bundled prior snapshot."""
    return _run()


class TestDefaultRun:
    def test_renders_without_error(self, default_app: AppTest) -> None:
        _assert_clean(default_app)

    def test_shows_the_title_and_every_tab(self, default_app: AppTest) -> None:
        assert [t.value for t in default_app.title] == ["DataOps Workbench"]
        # Seven top-level tabs, plus the nested tabs inside validation and
        # reconciliation, all of which render on the same pass.
        assert len(default_app.tabs) >= 7

    def test_renders_the_kpi_tiles(self, default_app: AppTest) -> None:
        assert len(default_app.metric) >= 6

    def test_renders_charts_and_their_table_twins(self, default_app: AppTest) -> None:
        # Every figure is paired with the frame it was drawn from.
        assert len(default_app.get("plotly_chart")) >= 6
        assert len(default_app.dataframe) >= len(default_app.get("plotly_chart"))

    def test_offers_the_export_artefacts(self, default_app: AppTest) -> None:
        labels = [b.label for b in default_app.get("download_button")]
        assert any("Download everything" in label for label in labels)
        assert any(label == "01_cleaned_dataset.csv" for label in labels)


class TestSourceSwitching:
    def test_the_xlsx_sample_renders(self) -> None:
        app = _run()
        app.selectbox(key="sample_choice").set_value("Messy orders (XLSX)").run()
        _assert_clean(app)

    def test_the_public_api_source_renders_offline(self) -> None:
        app = _run()
        app.radio(key="source_choice").set_value("Public API").run()
        app.checkbox(key="api_live").set_value(False).run()
        _assert_clean(app)

    def test_choosing_upload_before_uploading_explains_itself(self) -> None:
        app = _run()
        app.radio(key="source_choice").set_value("Upload a file").run()
        _assert_clean(app)
        assert any("Choose a data source" in i.value for i in app.info)


class TestUploadFormats:
    def test_only_formats_the_reader_supports_are_offered(self) -> None:
        # Ingestion forces the openpyxl engine, which cannot read legacy .xls.
        # Advertising it would only produce a confusing failure at read time, and
        # this demo does not take an xlrd dependency to fix that.
        from dataops.ui.state import EXCEL_SUFFIXES

        assert "xls" not in EXCEL_SUFFIXES
        assert set(EXCEL_SUFFIXES) == {"xlsx", "xlsm"}

    def test_the_uploader_advertises_exactly_those_formats(self) -> None:
        app = _run()
        app.radio(key="source_choice").set_value("Upload a file").run()
        _assert_clean(app)
        captions = " ".join(c.value for c in app.caption)
        assert "CSV, XLSX or XLSM" in captions
        assert ".xls," not in captions


class TestControls:
    def test_skipping_reconciliation_renders(self) -> None:
        app = _run()
        app.radio(key="comparison_choice").set_value("Skip reconciliation").run()
        _assert_clean(app)
        assert any("reconciliation baseline" in i.value for i in app.info)

    def test_changing_outlier_sensitivity_renders(self) -> None:
        app = _run()
        app.slider(key="outlier_multiplier").set_value(1.5).run()
        _assert_clean(app)

    def test_including_outliers_in_the_metrics_renders(self) -> None:
        app = _run()
        app.checkbox(key="exclude_outliers").set_value(False).run()
        _assert_clean(app)
