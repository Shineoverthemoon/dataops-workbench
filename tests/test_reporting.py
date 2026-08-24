"""Export artefacts: bytes, contents and reproducibility."""

from __future__ import annotations

import io
import json
import zipfile

import pandas as pd
import pytest

from dataops.pipeline import PipelineResult
from dataops.reporting import (
    build_export_bundle,
    build_quality_report,
    bundle_to_zip,
    frame_to_csv_bytes,
    frame_to_json_bytes,
    quality_report_markdown,
    to_json_bytes,
)

GENERATED_AT = "2024-01-01T00:00:00Z"


@pytest.fixture
def bundle(messy_csv_result: PipelineResult) -> dict[str, bytes]:
    return build_export_bundle(
        source_name=messy_csv_result.source.source_name,
        source_type=messy_csv_result.source.source_type,
        source_detail=messy_csv_result.source.detail,
        cleaned=messy_csv_result.cleaned,
        normalization=messy_csv_result.normalization,
        profile_raw=messy_csv_result.profile_raw,
        profile_clean=messy_csv_result.profile_clean,
        validation=messy_csv_result.validation,
        kpis=messy_csv_result.kpis,
        generated_at=GENERATED_AT,
    )


class TestSerialisationHelpers:
    def test_csv_carries_a_bom_so_excel_opens_it_correctly(self) -> None:
        data = frame_to_csv_bytes(pd.DataFrame({"customer": ["Café"]}))
        assert data.startswith(b"\xef\xbb\xbf")
        assert "Café" in data.decode("utf-8-sig")

    def test_csv_round_trips(self) -> None:
        frame = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
        restored = pd.read_csv(io.BytesIO(frame_to_csv_bytes(frame)), encoding="utf-8-sig")
        pd.testing.assert_frame_equal(restored, frame)

    def test_json_converts_pandas_types_to_plain_values(self) -> None:
        frame = pd.DataFrame(
            {
                "when": [pd.Timestamp("2024-03-15")],
                "count": pd.array([5], dtype="Int64"),
                "missing": pd.array([None], dtype="Float64"),
            }
        )
        records = json.loads(frame_to_json_bytes(frame))
        assert records[0]["when"].startswith("2024-03-15")
        assert records[0]["count"] == 5
        assert records[0]["missing"] is None

    def test_json_replaces_non_finite_numbers_with_null(self) -> None:
        # NaN and Infinity are not valid JSON, and a strict parser would reject them.
        payload = to_json_bytes({"a": float("nan"), "b": float("inf")})
        assert json.loads(payload) == {"a": None, "b": None}

    def test_json_handles_nested_structures(self) -> None:
        payload = to_json_bytes({"outer": {"inner": [pd.Timestamp("2024-01-01"), pd.NA]}})
        assert json.loads(payload)["outer"]["inner"][1] is None


class TestQualityReport:
    def test_contains_every_documented_section(self, messy_csv_result: PipelineResult) -> None:
        report = build_quality_report(
            source_name="orders.csv",
            source_type="csv",
            normalization=messy_csv_result.normalization,
            profile_raw=messy_csv_result.profile_raw,
            profile_clean=messy_csv_result.profile_clean,
            validation=messy_csv_result.validation,
            kpis=messy_csv_result.kpis,
            generated_at=GENERATED_AT,
        )
        assert {
            "source", "ingestion", "normalization", "profile_before", "profile_after",
            "validation", "kpis",
        } <= set(report)
        assert report["generated_at"] == GENERATED_AT

    def test_numbers_match_the_objects_it_was_built_from(
        self, messy_csv_result: PipelineResult
    ) -> None:
        report = build_quality_report(
            source_name="orders.csv",
            source_type="csv",
            normalization=messy_csv_result.normalization,
            profile_raw=messy_csv_result.profile_raw,
            profile_clean=messy_csv_result.profile_clean,
            validation=messy_csv_result.validation,
            generated_at=GENERATED_AT,
        )
        assert report["ingestion"]["rows_read"] == messy_csv_result.normalization.input_rows
        assert report["validation"]["rows_passed"] == messy_csv_result.validation.rows_passed

    def test_is_valid_json(self, messy_csv_result: PipelineResult) -> None:
        report = build_quality_report(
            source_name="orders.csv",
            source_type="csv",
            normalization=messy_csv_result.normalization,
            profile_raw=messy_csv_result.profile_raw,
            profile_clean=messy_csv_result.profile_clean,
            validation=messy_csv_result.validation,
        )
        assert json.loads(to_json_bytes(report))

    def test_markdown_reports_the_headline(self, messy_csv_result: PipelineResult) -> None:
        text = quality_report_markdown(
            source_name="orders.csv",
            source_type="csv",
            normalization=messy_csv_result.normalization,
            profile_clean=messy_csv_result.profile_clean,
            validation=messy_csv_result.validation,
            kpis=messy_csv_result.kpis,
            generated_at=GENERATED_AT,
        )
        assert text.startswith("# Data-quality report")
        assert f"{messy_csv_result.validation.rows_passed:,}" in text
        assert "## Cleaning steps applied" in text
        assert "## Column mapping" in text

    def test_markdown_escapes_pipes_so_tables_stay_valid(self) -> None:
        from dataops.reporting import _markdown_table

        text = _markdown_table(pd.DataFrame({"note": ["a|b"]}))
        assert r"a\|b" in text

    def test_markdown_handles_an_empty_table(self) -> None:
        from dataops.reporting import _markdown_table

        assert _markdown_table(pd.DataFrame()) == "_No rows._\n"


class TestBundle:
    def test_contains_the_core_artefacts(self, bundle: dict[str, bytes]) -> None:
        expected = {
            "01_cleaned_dataset.csv",
            "02_passing_records.csv",
            "03_rejected_records.csv",
            "04_validation_issues.csv",
            "05_column_profile.csv",
            "06_conversion_failures.csv",
            "07_data_quality_report.json",
            "08_data_quality_report.md",
            "09_business_metrics.csv",
        }
        assert expected <= set(bundle)

    def test_every_artefact_has_content(self, bundle: dict[str, bytes]) -> None:
        for name, payload in bundle.items():
            assert payload, name

    def test_rejected_records_carry_their_reasons(
        self, bundle: dict[str, bytes], messy_csv_result: PipelineResult
    ) -> None:
        rejected = pd.read_csv(
            io.BytesIO(bundle["03_rejected_records.csv"]), encoding="utf-8-sig"
        )
        assert len(rejected) == messy_csv_result.validation.rows_failed
        assert "dq_issues" in rejected.columns
        assert rejected["dq_issues"].notna().all()

    def test_passing_and_rejected_account_for_every_row(
        self, bundle: dict[str, bytes], messy_csv_result: PipelineResult
    ) -> None:
        passing = pd.read_csv(io.BytesIO(bundle["02_passing_records.csv"]), encoding="utf-8-sig")
        rejected = pd.read_csv(io.BytesIO(bundle["03_rejected_records.csv"]), encoding="utf-8-sig")
        assert len(passing) + len(rejected) == messy_csv_result.validation.rows_evaluated

    def test_the_json_report_parses(self, bundle: dict[str, bytes]) -> None:
        payload = json.loads(bundle["07_data_quality_report.json"])
        assert payload["report"].startswith("DataOps Workbench")

    def test_reconciliation_artefacts_appear_only_when_reconciled(
        self, messy_csv_result: PipelineResult
    ) -> None:
        from dataops.ingestion import load_sample
        from dataops.pipeline import prepare_comparison
        from dataops.reconciliation import reconcile

        prior = prepare_comparison(load_sample("sample_orders_prior_snapshot.csv").frame)
        result = reconcile(messy_csv_result.cleaned, prior, key="order_id")
        with_recon = build_export_bundle(
            source_name="orders.csv",
            source_type="sample",
            cleaned=messy_csv_result.cleaned,
            normalization=messy_csv_result.normalization,
            profile_raw=messy_csv_result.profile_raw,
            profile_clean=messy_csv_result.profile_clean,
            validation=messy_csv_result.validation,
            reconciliation=result,
            generated_at=GENERATED_AT,
        )
        assert "13_reconciliation_changed.csv" in with_recon
        assert "10_reconciliation_summary.csv" in with_recon


class TestZip:
    def test_contains_every_artefact(self, bundle: dict[str, bytes]) -> None:
        with zipfile.ZipFile(io.BytesIO(bundle_to_zip(bundle))) as archive:
            assert set(archive.namelist()) == set(bundle)

    def test_contents_survive_the_round_trip(self, bundle: dict[str, bytes]) -> None:
        with zipfile.ZipFile(io.BytesIO(bundle_to_zip(bundle))) as archive:
            for name in bundle:
                assert archive.read(name) == bundle[name]

    def test_is_byte_for_byte_reproducible(self, bundle: dict[str, bytes]) -> None:
        # Timestamps are injected by the caller and zip entries carry a fixed
        # date, so the same inputs always produce the same archive.
        assert bundle_to_zip(bundle) == bundle_to_zip(bundle)

    def test_is_a_valid_archive(self, bundle: dict[str, bytes]) -> None:
        with zipfile.ZipFile(io.BytesIO(bundle_to_zip(bundle))) as archive:
            assert archive.testzip() is None
