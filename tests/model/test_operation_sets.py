"""Surface contracts for the per-type operation-set containers and variant groups."""
from __future__ import annotations

import pytest
from qiskit import QuantumCircuit, QuantumRegister

from qecx.model import (
    DataMeasurementSet,
    LogicalGateSet,
    LogicalGateVariant,
    LogicalMeasurementSet,
    LogicalMeasurementVariant,
    Operand,
    PauliProductOperator,
    ResetSet,
    StatePreparationSet,
    StatePreparationVariant,
    SyndromeMeasurementSet,
    VariantGroup,
)
from qecx.model.operations import _KeyedOperationSet, _LogicalAddressingSet

from .conftest import (
    data_block_decl,
    data_measurement_scaffold,
    make_syndrome_measurement_variant,
    prep_scaffold,
)

# The six operation-set leaves paired with the operations_key each occupies in
# a document's operations mapping.
_LEAF_KEYS = [
    (StatePreparationSet, "state_preparation"),
    (ResetSet, "reset"),
    (DataMeasurementSet, "data_measurement"),
    (LogicalGateSet, "logical_gates"),
    (LogicalMeasurementSet, "logical_measurement"),
    (SyndromeMeasurementSet, "syndrome_measurement"),
]


def _state_preparation_variant(
        *, name: str = "prep0", state: str = "0") -> StatePreparationVariant:
    """A minimal state-preparation variant over one data block (cites css.qecx)."""
    circuit, registers = prep_scaffold(1)
    return StatePreparationVariant(
        name=name, circuit=circuit, registers=registers,
        fault_tolerant=False, state=state)


def _logical_gate_variant(*, name: str = "x_gate") -> LogicalGateVariant:
    """A single-block logical-X variant on logical qubit 0 (cites css.qecx's ``x`` gate)."""
    qreg = QuantumRegister(1, "q_data")
    circuit = QuantumCircuit(qreg)
    circuit.x(0)
    return LogicalGateVariant(
        name=name, circuit=circuit,
        registers={qreg: data_block_decl(size=1, block_index=0)},
        fault_tolerant=False, gate="x",
        operands=(Operand(block=0, logical_qubit=0),))


def _logical_measurement_variant(*, name: str = "z_meas") -> LogicalMeasurementVariant:
    """A single-block logical-Z measurement variant on logical qubit 0 (cites css.qecx)."""
    circuit, creg, registers = data_measurement_scaffold(1, block_index=0)
    return LogicalMeasurementVariant(
        name=name, circuit=circuit, registers=registers, fault_tolerant=False,
        observable=PauliProductOperator.from_big_endian("Z"),
        operands=(Operand(block=0, logical_qubit=0),), result_creg=creg)


# ---------------------------------------------------------------------------
# operations_key ClassVars and class hierarchy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cls, key", _LEAF_KEYS, ids=[c.__name__ for c, _ in _LEAF_KEYS])
def test_operation_set_declares_operations_key(cls: type, key: str) -> None:
    """Each operation-set leaf registers under its documented operations_key."""
    assert cls.operations_key == key


def test_operation_set_keys_are_mutually_distinct() -> None:
    """The six operation-set leaves occupy six mutually distinct operations_key slots."""
    keys = [cls.operations_key for cls, _ in _LEAF_KEYS]
    assert len(set(keys)) == len(_LEAF_KEYS)


@pytest.mark.parametrize(
    "cls", [StatePreparationSet, ResetSet, DataMeasurementSet],
    ids=lambda c: c.__name__)
def test_keyed_sets_subclass_keyed_operation_set(cls: type) -> None:
    """State-preparation, reset, and data-measurement sets are keyed operation sets."""
    assert issubclass(cls, _KeyedOperationSet)


@pytest.mark.parametrize(
    "cls", [LogicalGateSet, LogicalMeasurementSet], ids=lambda c: c.__name__)
def test_logical_sets_subclass_logical_addressing_set(cls: type) -> None:
    """Logical-gate and logical-measurement sets are logical-addressing sets."""
    assert issubclass(cls, _LogicalAddressingSet)


def test_syndrome_measurement_set_subclasses_variant_group() -> None:
    """The syndrome-measurement set is a single flat variant group."""
    assert issubclass(SyndromeMeasurementSet, VariantGroup)


# ---------------------------------------------------------------------------
# VariantGroup mapping surface
# ---------------------------------------------------------------------------


def test_variant_group_maps_names_to_variants_and_exposes_default() -> None:
    """A variant group maps names to variants, yields names in order, counts them, and exposes its default."""
    first = make_syndrome_measurement_variant(name="non_ft")
    second = make_syndrome_measurement_variant(name="ft")
    group = VariantGroup(variants={"non_ft": first, "ft": second}, default=first)
    assert group["ft"] is second
    assert list(group) == ["non_ft", "ft"]
    assert len(group) == 2
    assert group.default is first


def test_variant_group_missing_name_raises_key_error() -> None:
    """Looking up an unregistered name in a variant group raises KeyError."""
    variant = make_syndrome_measurement_variant(name="non_ft")
    group = VariantGroup(variants={"non_ft": variant}, default=variant)
    with pytest.raises(KeyError):
        group["absent"]


# ---------------------------------------------------------------------------
# Keyed and logical-addressing set lookups
# ---------------------------------------------------------------------------


def test_keyed_operation_set_default_for_returns_group_default_or_none() -> None:
    """A keyed set resolves a present key to its group default and an absent key to None."""
    variant = _state_preparation_variant()
    group = VariantGroup(variants={variant.name: variant}, default=variant)
    prep_set = StatePreparationSet(entries={"0": group})
    assert prep_set.default_for("0") is variant
    assert prep_set.default_for("1") is None


def test_logical_addressing_set_exposes_nested_by_signature_mapping() -> None:
    """A logical-addressing set maps an address to its by-signature mapping and iterates addresses."""
    variant = _logical_gate_variant()
    signature = (Operand(block=0, logical_qubit=0),)
    group = VariantGroup(variants={variant.name: variant}, default=variant)
    gate_set = LogicalGateSet(entries={"x": {signature: group}})
    assert gate_set["x"][signature] is group
    assert list(gate_set) == ["x"]


def test_logical_gate_set_find_resolves_signature_to_group_default() -> None:
    """LogicalGateSet.find returns the matching group's default and None for an unknown signature."""
    variant = _logical_gate_variant()
    signature = (Operand(block=0, logical_qubit=0),)
    group = VariantGroup(variants={variant.name: variant}, default=variant)
    gate_set = LogicalGateSet(entries={"x": {signature: group}})
    assert gate_set.find("x", signature) is variant
    assert gate_set.find("x", (Operand(block=0, logical_qubit=1),)) is None


def test_logical_measurement_set_find_resolves_signature_to_group_default() -> None:
    """LogicalMeasurementSet.find returns the matching group's default and None for an unknown signature."""
    observable = PauliProductOperator.from_big_endian("Z")
    variant = _logical_measurement_variant()
    signature = (Operand(block=0, logical_qubit=0),)
    group = VariantGroup(variants={variant.name: variant}, default=variant)
    meas_set = LogicalMeasurementSet(entries={observable: {signature: group}})
    assert meas_set.find(observable, signature) is variant
    assert meas_set.find(observable, (Operand(block=0, logical_qubit=1),)) is None


# ---------------------------------------------------------------------------
# Serialization surface
# ---------------------------------------------------------------------------


def test_keyed_operation_set_to_dict_of_empty_set_is_empty_container() -> None:
    """An empty keyed operation set serializes to an empty container."""
    assert StatePreparationSet(entries={}).to_dict() == {}


def test_logical_addressing_set_to_dict_of_empty_set_is_empty_container() -> None:
    """An empty logical-addressing set serializes to an empty container."""
    assert LogicalGateSet(entries={}).to_dict() == {}


def test_keyed_operation_set_to_dict_has_keyed_default_variants_shape() -> None:
    """A keyed set serializes to a state-key map of default/variants containers (cites css.qecx state_preparation)."""
    variant = _state_preparation_variant(name="prep", state="0")
    group = VariantGroup(variants={"prep": variant}, default=variant)
    result = StatePreparationSet(entries={"0": group}).to_dict()
    assert set(result) == {"0"}
    assert result["0"]["default"] == "prep"
    assert set(result["0"]["variants"]) == {"prep"}


def test_logical_addressing_set_to_dict_has_gate_operand_group_shape() -> None:
    """A logical-addressing set serializes to a gate map of operand groups (cites css.qecx logical_gates)."""
    variant = _logical_gate_variant(name="plain")
    signature = (Operand(block=0, logical_qubit=0),)
    group = VariantGroup(variants={"plain": variant}, default=variant)
    result = LogicalGateSet(entries={"x": {signature: group}}).to_dict()
    assert set(result) == {"x"}
    assert len(result["x"]) == 1
    op_group = result["x"][0]
    assert "operands" in op_group
    assert op_group["default"] == "plain"
    assert set(op_group["variants"]) == {"plain"}


def test_syndrome_measurement_set_to_dict_has_flat_default_variants_shape() -> None:
    """The syndrome-measurement set serializes to a flat default/variants container (cites css.qecx syndrome_measurement)."""
    variant = make_syndrome_measurement_variant(name="non_ft")
    result = SyndromeMeasurementSet(variants={"non_ft": variant}, default=variant).to_dict()
    assert result["default"] == "non_ft"
    assert set(result["variants"]) == {"non_ft"}
