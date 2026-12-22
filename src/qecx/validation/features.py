"""
features.py

The format feature table: each feature of the exchange format with the format version that introduced it.

A format feature is a part of the format that a document may or may not use, such as an optional
field. Each entry of the table names a feature, gives the format version that introduced it, says
whether a reader has to understand the feature to read a document that uses it, and carries a test
that tells whether a serialised document uses it. From the table follow the lowest format version a
document can declare and the must-understand features it lists by name in its top-level
``required_features`` field.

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


# Every format feature, ordered by the version that introduced it; features of one version in the order they were added.
FORMAT_FEATURES: tuple[FormatFeature, ...] = ()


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
    raise NotImplementedError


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
    raise NotImplementedError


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
    raise NotImplementedError
