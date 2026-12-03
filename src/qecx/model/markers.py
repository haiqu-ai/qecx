"""
markers.py

Variant body marker classes keyed by the operation surfaces of a code's
SupportedOperations declaration.

Contents
--------
- DataMeasVariant: variant body marker for data-measurement entries.
- LogicalGateVariant: variant body marker for logical-gate entries.
- LogicalMeasVariant: variant body marker for logical-measurement entries.
- ResetVariant: variant body marker for reset entries.
- StatePrepVariant: variant body marker for state-preparation entries.
- SyndromeMeasVariant: variant body marker for syndrome-measurement entries.
"""
from __future__ import annotations

from dataclasses import dataclass

from beartype import beartype

__all__ = [
    "DataMeasVariant",
    "LogicalGateVariant",
    "LogicalMeasVariant",
    "ResetVariant",
    "StatePrepVariant",
    "SyndromeMeasVariant",
]


@beartype
@dataclass(frozen=True, slots=True)
class DataMeasVariant:
    """Variant body marker for data-measurement entries on a code's SupportedOperations."""


@beartype
@dataclass(frozen=True, slots=True)
class LogicalGateVariant:
    """Variant body marker for logical-gate entries on a code's SupportedOperations."""


@beartype
@dataclass(frozen=True, slots=True)
class LogicalMeasVariant:
    """Variant body marker for logical-measurement entries on a code's SupportedOperations."""


@beartype
@dataclass(frozen=True, slots=True)
class ResetVariant:
    """Variant body marker for reset entries on a code's SupportedOperations."""


@beartype
@dataclass(frozen=True, slots=True)
class StatePrepVariant:
    """Variant body marker for state-preparation entries on a code's SupportedOperations."""


@beartype
@dataclass(frozen=True, slots=True)
class SyndromeMeasVariant:
    """Variant body marker for syndrome-measurement entries on a code's SupportedOperations."""
