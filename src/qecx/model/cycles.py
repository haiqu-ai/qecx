"""
cycles.py

Error-correction-cycle vocabulary for QECX documents.

Contents
--------
- ECCycleStep: One syndrome-measurement step of an error-correction cycle.
- ECCycleVariant: Named error-correction-cycle variant composing
  syndrome-measurement steps.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from beartype import beartype

from .metadata import Reference
from .operations import SyndromeMeasurementVariant
from .parametric import ScalarRef


def _validate_repeat(repeat: int | ScalarRef) -> None:
    """Validate a repeat count, leaving a parametric reference unchecked.

    Raises:
        ValueError: If ``repeat`` is an int less than 1.
    """
    if isinstance(repeat, int) and repeat < 1:
        raise ValueError(f"repeat must be at least 1, got {repeat}")


@beartype
@dataclass(frozen=True, slots=True)
class ECCycleStep:
    """One syndrome-measurement step of an error-correction cycle.

    A step runs one syndrome-measurement variant a number of times
    before the cycle moves to the next step. The variant is held as a
    live object reference.

    Attributes:
        measurement (SyndromeMeasurementVariant): Syndrome-measurement
            variant the step runs; must be a registered
            syndrome-measurement variant of the owning document,
            checked at document registration.
        repeat (int | ScalarRef): Number of consecutive runs of the
            step: a concrete count of at least one, or a parametric
            reference resolving to such a count.
    """
    measurement: SyndromeMeasurementVariant
    repeat: int | ScalarRef = 1

    def __post_init__(self) -> None:
        """Validate the repeat count.

        Raises:
            ValueError: If ``repeat`` is an int less than 1.
        """
        _validate_repeat(self.repeat)


@beartype
@dataclass(frozen=True, kw_only=True, slots=True)
class ECCycleVariant:
    """Named error-correction-cycle variant composing syndrome-measurement steps.

    A cycle variant chains syndrome-measurement rounds into a complete
    error-correction cycle: each step runs its measurement its own
    number of times, in step order, and the cycle-level ``repeat``
    runs the whole step sequence that many times.

    Attributes:
        name (str): Variant name; the handle other document sections
            use to address the variant.
        steps (tuple[ECCycleStep, ...]): Ordered measurement steps; at
            least one; sequence input is normalized to a tuple at
            construction.
        repeat (int | ScalarRef): Number of times the whole step
            sequence repeats: a concrete count of at least one, or a
            parametric reference resolving to such a count.
        fault_tolerant (bool | None): Whether the cycle provides
            fault-tolerance guarantees; ``None`` records no claim,
            which is distinct from an explicit ``False``.
        description (str | None): Human-readable summary of the
            variant.
        references (tuple[Reference, ...]): Citations attached to the
            variant; sequence input is normalized to a tuple at
            construction.
    """
    name: str
    steps: Sequence[ECCycleStep]
    repeat: int | ScalarRef = 1
    fault_tolerant: bool | None = None
    description: str | None = None
    references: Sequence[Reference] = ()

    def __post_init__(self) -> None:
        """Validate the step sequence and the repeat count.

        Raises:
            ValueError: If ``steps`` is empty, or if ``repeat`` is an
                int less than 1.
        """
        # object.__setattr__ bypasses the frozen-dataclass guard.
        object.__setattr__(self, "steps", tuple(self.steps))
        object.__setattr__(self, "references", tuple(self.references))
        if not self.steps:
            raise ValueError("steps must contain at least one step")
        _validate_repeat(self.repeat)
