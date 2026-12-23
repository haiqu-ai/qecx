"""
features.py

The format feature table: each feature of the exchange format with the format version that introduced it.

A format feature is a change that a minor version makes to the format and that a document may or may
not use, such as an optional field it adds or a requirement it lifts. Each entry of the table names
a feature, gives the format version that introduced it, says whether a reader has to understand the
feature to read a document that uses it, and carries a test that tells whether a serialised document
uses it. From the table follow the lowest format version a document can declare and the
must-understand features it lists by name in its top-level ``required_features`` field.

Contents
--------
- FormatFeature: One feature of the exchange format, with the version that introduced it.
- FORMAT_FEATURES: Every format feature, ordered by the version that introduced it.
- iter_variant_dicts: Yield every operation variant of a serialised document.
- minimum_version: Return the lowest format version that covers every format feature a serialised
  document uses.
- required_features: Return the names of the must-understand format features a serialised document
  uses.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from beartype import beartype


# Feature table

@beartype
@dataclass(frozen=True, slots=True)
class FormatFeature:
    """One feature of the exchange format, with the version that introduced it.

    Attributes:
        name (str): The feature's name, as a document lists it in its top-level
            ``required_features`` field.
        since (tuple[int, int]): The major and minor number of the format version that
            introduced the feature.
        must_understand (bool): Whether a reader has to understand the feature to read a
            document that uses it.
        used_in (Callable[[Mapping[str, Any]], bool]): Test that returns whether a serialised
            document, given as its JSON object, uses the feature. It returns ``False`` instead
            of raising when the parts it inspects do not have the format's JSON types.
    """
    name: str
    since: tuple[int, int]
    must_understand: bool
    used_in: Callable[[Mapping[str, Any]], bool]


# The version of a document that uses no format feature.
_BASE_VERSION: tuple[int, int] = (0, 1)

# Every format feature, ordered by the version that introduced it; features of one version in the order they were added.
FORMAT_FEATURES: tuple[FormatFeature, ...] = ()


# Operation variants

# Operation kinds holding one variant group per target state or measurement basis.
_KEYED_KINDS: tuple[str, ...] = ("state_preparation", "data_measurement", "reset")

# Operation kinds holding, per gate or observable, a list of operand groups.
_LOGICAL_KINDS: tuple[str, ...] = ("logical_gates", "logical_measurement")


def _iter_variant_groups(operations: dict[str, Any]) -> Iterator[tuple[str, Any]]:
    """Yield ``(json_path, group)`` for every value of ``operations`` that sits where a variant group belongs.

    Args:
        operations (dict[str, Any]): The ``operations`` object of a serialised document.

    Yields:
        tuple[str, Any]: The value's path in the document and the value, of any JSON type;
        ``None`` for an absent syndrome measurement.
    """
    yield "operations.syndrome_measurement", operations.get("syndrome_measurement")
    for kind in _KEYED_KINDS:
        container = operations.get(kind)
        if isinstance(container, dict):
            for key, group in container.items():
                yield f"operations.{kind}.{key}", group
    for kind in _LOGICAL_KINDS:
        container = operations.get(kind)
        if isinstance(container, dict):
            for name, operand_groups in container.items():
                if isinstance(operand_groups, list):
                    for index, group in enumerate(operand_groups):
                        yield f"operations.{kind}.{name}[{index}]", group


def _iter_variants_with_paths(document: Mapping[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield ``(json_path, variant)`` for every operation variant of a serialised document.

    Args:
        document (Mapping[str, Any]): A serialised document, given as its JSON object.

    Yields:
        tuple[str, dict[str, Any]]: The variant's path, such as
        ``operations.state_preparation.0.variants.non_ft`` or
        ``operations.logical_gates.h[0].variants.plain``, and the variant object. A container or
        entry of the wrong JSON type is skipped.
    """
    operations = document.get("operations")
    if not isinstance(operations, dict):
        return
    for group_path, group in _iter_variant_groups(operations):
        variants = group.get("variants") if isinstance(group, dict) else None
        if isinstance(variants, dict):
            for variant_key, variant in variants.items():
                if isinstance(variant, dict):
                    yield f"{group_path}.variants.{variant_key}", variant


# Document queries

@beartype
def iter_variant_dicts(document: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
    """Yield every operation variant of a serialised document.

    The operation variants are those of state preparation, reset, data measurement and syndrome
    measurement, and of every operand group of logical gates and logical measurements.
    Error-correction-cycle variants are not operation variants. A container or entry of the
    wrong JSON type is skipped, so a document that fails schema validation can still be
    inspected.

    Args:
        document (Mapping[str, Any]): A serialised document, given as its JSON object.

    Yields:
        Mapping[str, Any]: One variant object per operation variant of ``document``, each once.
    """
    for _, variant in _iter_variants_with_paths(document):
        yield variant


@beartype
def minimum_version(document: Mapping[str, Any]) -> str:
    """Return the lowest format version that covers every format feature a serialised document uses.

    The lowest version is that of the most recently introduced feature the document uses, and
    ``"0.1"`` when it uses none. The answer follows from this package's feature table, whatever
    ``qec_version`` and ``required_features`` the document declares.

    Args:
        document (Mapping[str, Any]): A serialised document, given as its JSON object.

    Returns:
        str: The format version as ``"major.minor"``, such as ``"0.1"``.
    """
    versions = [feature.since for feature in FORMAT_FEATURES if feature.used_in(document)]
    major, minor = max(versions, default=_BASE_VERSION)
    return f"{major}.{minor}"


@beartype
def required_features(document: Mapping[str, Any]) -> tuple[str, ...]:
    """Return the names of the must-understand format features a serialised document uses.

    The answer follows from this package's feature table, whatever ``qec_version`` and
    ``required_features`` the document declares.

    Args:
        document (Mapping[str, Any]): A serialised document, given as its JSON object.

    Returns:
        tuple[str, ...]: The name of each must-understand feature that ``document`` uses, in
        the order of the feature table. Empty when it uses none.
    """
    return tuple(
        feature.name for feature in FORMAT_FEATURES if feature.must_understand and feature.used_in(document))


def _unknown_required_features(document: Mapping[str, Any]) -> list[str]:
    """Return the names a serialised document's ``required_features`` lists that no format feature has.

    Args:
        document (Mapping[str, Any]): A serialised document, given as its JSON object.

    Returns:
        list[str]: The unknown names, in list order. An entry that is not a string is left out;
        a ``required_features`` that is absent or not a list yields none.
    """
    listed = document.get("required_features")
    if not isinstance(listed, list):
        return []
    known = {feature.name for feature in FORMAT_FEATURES}
    return [name for name in listed if isinstance(name, str) and name not in known]
