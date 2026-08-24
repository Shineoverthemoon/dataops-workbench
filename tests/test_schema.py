"""The column contract and the maps that reach it."""

from __future__ import annotations

import pytest

from dataops.schema import (
    CANONICAL_COLUMNS,
    CATEGORICAL_SYNONYMS,
    COLUMN_ALIASES,
    COLUMN_SPECS,
    ISSUE_DESCRIPTIONS,
    ISSUE_SEVERITY,
    ORDER_COLUMNS,
    business_columns,
    default_validation_config,
    slugify,
)


class TestSlugify:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("Order ID", "order_id"),
            ("order-id", "order_id"),
            ("OrderID", "order_id"),
            ("  ORDER  ID  ", "order_id"),
            ("order.id", "order_id"),
            ("Discount %", "discount"),
            ("unitPrice", "unit_price"),
            ("HTTPResponse", "http_response"),
            ("", ""),
            ("   ", ""),
            (None, ""),
            ("___", ""),
        ],
    )
    def test_folds_headers_onto_snake_case(self, value: object, expected: str) -> None:
        assert slugify(value) == expected

    def test_is_idempotent(self) -> None:
        for header in ("Order ID", "unitPrice", "Discount %", "sales-region"):
            once = slugify(header)
            assert slugify(once) == once


class TestAliases:
    def test_every_canonical_column_maps_to_itself(self) -> None:
        for column in CANONICAL_COLUMNS:
            assert COLUMN_ALIASES[column] == column

    def test_every_alias_target_is_canonical(self) -> None:
        assert set(COLUMN_ALIASES.values()) <= set(CANONICAL_COLUMNS)

    def test_alias_keys_are_already_slugified(self) -> None:
        # A key that is not its own slug can never be matched at lookup time.
        for key in COLUMN_ALIASES:
            assert slugify(key) == key

    @pytest.mark.parametrize(
        ("header", "expected"),
        [
            ("Order No", "order_id"),
            ("purchase date", "order_date"),
            ("Cust ID", "customer_id"),
            ("Sales Channel", "channel"),
            ("QTY", "quantity"),
            ("price per unit", "unit_price"),
            ("Discount Percentage", "discount_pct"),
            ("order status", "status"),
        ],
    )
    def test_real_world_headers_resolve(self, header: str, expected: str) -> None:
        assert COLUMN_ALIASES[slugify(header)] == expected


class TestVocabularies:
    def test_synonym_targets_are_allowed_values(self) -> None:
        for column, synonyms in CATEGORICAL_SYNONYMS.items():
            allowed = set(COLUMN_SPECS[column].allowed_values or ())
            assert set(synonyms.values()) <= allowed, column

    def test_synonym_keys_are_slugified(self) -> None:
        for synonyms in CATEGORICAL_SYNONYMS.values():
            for key in synonyms:
                assert slugify(key) == key

    def test_each_allowed_value_is_reachable_from_its_own_name(self) -> None:
        for column, synonyms in CATEGORICAL_SYNONYMS.items():
            for value in COLUMN_SPECS[column].allowed_values or ():
                assert synonyms[slugify(value)] == value

    def test_api_vocabulary_folds_onto_the_internal_one(self) -> None:
        # The public API ships "men's clothing" and "jewelery"; normalising those
        # is the whole point of having a synonym table.
        category = CATEGORICAL_SYNONYMS["category"]
        assert category[slugify("men's clothing")] == "Apparel"
        assert category[slugify("jewelery")] == "Jewellery"


class TestDefaultConfig:
    def test_derived_from_the_column_specs(self) -> None:
        config = default_validation_config()
        assert set(config.required_columns) == {s.name for s in ORDER_COLUMNS if s.required}
        assert config.unique_key == "order_id"
        assert set(config.date_columns) == {s.name for s in ORDER_COLUMNS if s.dtype == "date"}
        assert set(config.expected_columns) == set(CANONICAL_COLUMNS)

    def test_targets_only_real_columns(self) -> None:
        config = default_validation_config()
        targets = {
            *config.required_columns,
            *config.date_columns,
            *config.numeric_columns,
            *config.positive_columns,
            *config.non_negative_columns,
            *config.ranges,
            *config.allowed_values,
            *config.outlier_columns,
        }
        assert targets <= set(CANONICAL_COLUMNS)

    def test_enabled_rule_names_describe_the_active_rules(self) -> None:
        names = default_validation_config().enabled_rule_names()
        assert "required fields" in names
        assert "unique key (order_id)" in names
        assert "outlier detection" in names


class TestIssueCatalogue:
    def test_every_issue_type_has_a_severity_and_a_description(self) -> None:
        assert set(ISSUE_SEVERITY) == set(ISSUE_DESCRIPTIONS)

    def test_severities_are_known_values(self) -> None:
        assert set(ISSUE_SEVERITY.values()) <= {"error", "warning"}

    def test_outliers_never_reject_a_row(self) -> None:
        assert ISSUE_SEVERITY["outlier"] == "warning"


def test_business_columns_hides_bookkeeping() -> None:
    assert business_columns(["source_row", "order_id", "quantity"]) == ["order_id", "quantity"]
    assert business_columns([]) == []
