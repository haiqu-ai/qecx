"""
test_features.py

Tests for qecx.validation.features (the format feature table and the document queries built on it).
"""
from __future__ import annotations

import copy
import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import pytest

from qecx import minimum_version, required_features
from qecx.validation import features
from qecx.validation.features import iter_variant_dicts

from ..conftest import SampleFormatFeatures, feature_version


def _variant_bodies(document: Mapping[str, Any]) -> list[Any]:
    """Every operation variant body of a document whose containers all have the format's JSON types.

    Missing containers count as empty. The variants sit in the flat
    syndrome-measurement container, in the keyed state-preparation, reset
    and data-measurement containers, and in the operand groups of logical
    gates and logical measurements.
    """
    operations = document.get("operations", {})
    bodies = list(operations.get("syndrome_measurement", {}).get("variants", {}).values())
    for kind in ("state_preparation", "reset", "data_measurement"):
        for group in operations.get(kind, {}).values():
            bodies.extend(group.get("variants", {}).values())
    for kind in ("logical_gates", "logical_measurement"):
        for groups in operations.get(kind, {}).values():
            for group in groups:
                bodies.extend(group.get("variants", {}).values())
    return bodies


def _multiset(bodies: list[Any]) -> Counter[str]:
    """The variant bodies as a multiset of their canonical JSON texts, so a repeated body counts twice."""
    return Counter(json.dumps(body, sort_keys=True) for body in bodies)


# Feature table


def test_feature_table_names_are_unique_and_ordered_by_version() -> None:
    """The bundled feature table names each feature once and lists the features by the version that introduced them."""
    table = features.FORMAT_FEATURES
    names = [feature.name for feature in table]
    versions = [feature.since for feature in table]
    assert len(set(names)) == len(names)
    assert versions == sorted(versions)


# Documents whose parts have JSON types the format does not give them.
_MISTYPED_DOCUMENTS = [
    pytest.param({}, id="empty"),
    pytest.param(
        {"qec_version": 1, "code": [], "register_template": [], "operations": [], "error_correction_cycle": [],
         "decoder_config": [], "qubit_layout": [], "properties": [], "required_features": {}},
        id="mistyped_sections"),
    pytest.param(
        {"operations": {kind: [] for kind in (
            "state_preparation", "reset", "syndrome_measurement", "data_measurement", "logical_gates",
            "logical_measurement")}},
        id="mistyped_operation_containers"),
]


@pytest.mark.parametrize("document", _MISTYPED_DOCUMENTS)
def test_feature_tests_return_false_on_mistyped_documents(document: dict) -> None:
    """Every feature test of the bundled table returns ``False`` on a document whose parts have the wrong JSON types."""
    assert [feature.used_in(document) for feature in features.FORMAT_FEATURES] == [False] * len(features.FORMAT_FEATURES)


# Operation variants


def test_iter_variant_dicts_yields_every_operation_variant_once(css_qecx_dict: dict) -> None:
    """``iter_variant_dicts`` yields each operation variant of every container kind once, and no cycle variant.

    The trivial ``css.qecx`` carries all six operation kinds, operand groups
    with several variants, and error-correction-cycle variants.
    """
    assert _multiset(list(iter_variant_dicts(css_qecx_dict))) == _multiset(_variant_bodies(css_qecx_dict))


# Parts of trivial/css.qecx given a value of the wrong JSON type: (path, value).
_MISTYPED_PARTS = [
    pytest.param(("operations",), [], id="operations"),
    pytest.param(("operations", "syndrome_measurement"), "empty", id="flat_container"),
    pytest.param(("operations", "syndrome_measurement", "variants"), [], id="flat_variants"),
    pytest.param(("operations", "reset"), [], id="keyed_container"),
    pytest.param(("operations", "state_preparation", "00"), "prep", id="keyed_group"),
    pytest.param(("operations", "state_preparation", "01", "variants"), [], id="keyed_variants"),
    pytest.param(("operations", "data_measurement", "Z", "variants", "direct"), None, id="keyed_variant"),
    pytest.param(("operations", "logical_gates", "h"), {}, id="operand_groups"),
    pytest.param(("operations", "logical_gates", "swap", 0), [], id="operand_group"),
    pytest.param(("operations", "logical_measurement", "XZ", 0, "variants", "bare_ancilla"), 5, id="group_variant"),
]


@pytest.mark.parametrize(("path", "value"), _MISTYPED_PARTS)
def test_iter_variant_dicts_skips_parts_of_the_wrong_type(
        css_qecx_dict: dict, path: tuple[str | int, ...], value: Any) -> None:
    """``iter_variant_dicts`` skips a container or entry of the wrong JSON type and yields every other variant.

    The expected variants are those of the same document with that part removed.
    """
    mistyped = copy.deepcopy(css_qecx_dict)
    pruned = copy.deepcopy(css_qecx_dict)
    *parents, last = path
    mistyped_parent: Any = mistyped
    pruned_parent: Any = pruned
    for key in parents:
        mistyped_parent = mistyped_parent[key]
        pruned_parent = pruned_parent[key]
    mistyped_parent[last] = value
    del pruned_parent[last]
    assert _multiset(list(iter_variant_dicts(mistyped))) == _multiset(_variant_bodies(pruned))


# Minimum version


def test_minimum_version_is_the_floor_for_a_document_using_no_feature(
        sample_format_features: SampleFormatFeatures, steane_qecx_dict: dict) -> None:
    """A document that uses no format feature needs format version 0.1."""
    assert minimum_version(steane_qecx_dict) == "0.1"


@pytest.mark.parametrize("document_fixture", ["subsystem_css_qecx_dict", "color_code_qecx_dict"],
                         ids=["optional_feature", "both_features"])
def test_minimum_version_is_the_version_of_the_used_features(
        sample_format_features: SampleFormatFeatures, request: pytest.FixtureRequest,
        document_fixture: str) -> None:
    """A document that uses format features needs the version that introduced them."""
    document = request.getfixturevalue(document_fixture)
    assert minimum_version(document) == feature_version(sample_format_features.optional)


def test_minimum_version_is_the_largest_version_among_used_features(
        sample_format_features: SampleFormatFeatures, monkeypatch: pytest.MonkeyPatch,
        color_code_qecx_dict: dict, subsystem_css_qecx_dict: dict) -> None:
    """A document needs the latest version among the features it uses, comparing minor numbers as numbers.

    With the must-understand feature moved to version 0.10, the color code
    that uses both features needs 0.10 and the document with only a qubit
    layout still needs 0.2.
    """
    later = replace(sample_format_features.must_understand, since=(0, 10))
    monkeypatch.setattr(features, "FORMAT_FEATURES", (sample_format_features.optional, later))
    assert minimum_version(color_code_qecx_dict) == feature_version(later)
    assert minimum_version(subsystem_css_qecx_dict) == feature_version(sample_format_features.optional)


# Required features


def test_required_features_names_only_used_must_understand_features(
        sample_format_features: SampleFormatFeatures, color_code_qecx_dict: dict,
        subsystem_css_qecx_dict: dict) -> None:
    """``required_features`` names the must-understand features a document uses and no feature readers need not understand."""
    assert required_features(color_code_qecx_dict) == (sample_format_features.must_understand.name,)
    assert required_features(subsystem_css_qecx_dict) == ()


def test_required_features_is_empty_for_a_document_using_no_feature(
        sample_format_features: SampleFormatFeatures, steane_qecx_dict: dict) -> None:
    """A document that uses no format feature requires none."""
    assert required_features(steane_qecx_dict) == ()


@pytest.mark.parametrize("reverse", [False, True], ids=["table_order", "reversed_table_order"])
def test_required_features_follows_table_order(
        sample_format_features: SampleFormatFeatures, monkeypatch: pytest.MonkeyPatch,
        color_code_qecx_dict: dict, reverse: bool) -> None:
    """``required_features`` lists the used must-understand features in the order of the feature table."""
    both = (sample_format_features.must_understand, replace(sample_format_features.optional, must_understand=True))
    table = both[::-1] if reverse else both
    monkeypatch.setattr(features, "FORMAT_FEATURES", table)
    assert required_features(color_code_qecx_dict) == tuple(feature.name for feature in table)
