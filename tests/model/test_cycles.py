"""Construction contracts for the error-correction-cycle vocabulary."""
from __future__ import annotations

import pytest

from qecx.model import ECCycleStep, ECCycleVariant, ScalarRef

from .conftest import make_syndrome_measurement_variant


# ---------------------------------------------------------------------------
# ECCycleStep
# ---------------------------------------------------------------------------


def test_ec_cycle_step_rejects_non_positive_repeat() -> None:
    """An integer ``repeat`` below one is rejected with ``ValueError``."""
    with pytest.raises(ValueError):
        ECCycleStep(measurement=make_syndrome_measurement_variant(), repeat=0)


def test_ec_cycle_step_accepts_scalar_ref_repeat() -> None:
    """A parametric ``ScalarRef`` repeat is retained unchanged (the bound check applies only to integers)."""
    repeat = ScalarRef("code.d")
    step = ECCycleStep(measurement=make_syndrome_measurement_variant(), repeat=repeat)
    assert step.repeat is repeat


# ---------------------------------------------------------------------------
# ECCycleVariant
# ---------------------------------------------------------------------------


def test_ec_cycle_variant_rejects_empty_steps() -> None:
    """An empty ``steps`` sequence is rejected with ``ValueError``."""
    with pytest.raises(ValueError):
        ECCycleVariant(name="cycle", steps=())


def test_ec_cycle_variant_rejects_non_positive_repeat() -> None:
    """An integer cycle-level ``repeat`` below one is rejected with ``ValueError``."""
    step = ECCycleStep(measurement=make_syndrome_measurement_variant())
    with pytest.raises(ValueError):
        ECCycleVariant(name="cycle", steps=(step,), repeat=0)


def test_ec_cycle_variant_accepts_non_empty_steps() -> None:
    """A one-step cycle with a positive repeat constructs, retaining its step and repeat count."""
    step = ECCycleStep(measurement=make_syndrome_measurement_variant(), repeat=2)
    variant = ECCycleVariant(name="cycle", steps=(step,), repeat=3)
    assert variant.steps == (step,) and variant.repeat == 3
