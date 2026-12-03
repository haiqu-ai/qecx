"""
operations.py

Operation-variant vocabulary for QECX documents.

Contents
--------
- MeasurementBasis: Measurement basis for a whole-block data measurement
  (X / Y / Z).
- Operand: One logical-qubit argument of a logical operation.
- OperationVariant: Shared base of the six operation-variant kinds.
- StatePreparationVariant: State-preparation variant for one target logical state.
- ResetVariant: Reset variant for one target logical state.
- DataMeasurementVariant: Data-measurement variant for one measurement basis.
- LogicalGateVariant: Logical-gate variant for one gate and operand shape.
- LogicalMeasurementVariant: Logical-measurement variant for one observable and
  operand shape.
- SyndromeMeasurementVariant: Syndrome-measurement variant writing syndrome
  bits to output classical registers.
- VariantGroup: Frozen read view of one variant group.
- OperationSet: Structural protocol shared by the per-type operation-set
  containers.
- StatePreparationSet: State-preparation variants grouped by target logical
  state.
- ResetSet: Reset variants grouped by target logical state.
- DataMeasurementSet: Data-measurement variants grouped by measurement basis.
- LogicalGateSet: Logical-gate variants addressed by gate name and operand
  signature.
- LogicalMeasurementSet: Logical-measurement variants addressed by observable
  and operand signature.
- SyndromeMeasurementSet: The single group of syndrome-measurement variants.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum, StrEnum
from types import MappingProxyType
from typing import Any, ClassVar, Protocol

from beartype import beartype
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, qasm3

from .._vocabulary import RESERVED_DATA_QREG_KEY, STATE_KEY_ALPHABET
from ..validation.boundary_barrier import find_boundary_barriers
from ..validation.condition_profile import find_condition_profile_violations
from ..validation.helper_reset import find_reset_first_qubits, find_unreset_qubits
from ..validation.readout_bits import find_unmeasured_bits
from .markers import DataMeasVariant as _DataMeasVariantMarker
from .markers import LogicalGateVariant as _LogicalGateVariantMarker
from .markers import LogicalMeasVariant as _LogicalMeasVariantMarker
from .markers import ResetVariant as _ResetVariantMarker
from .markers import StatePrepVariant as _StatePrepVariantMarker
from .markers import SyndromeMeasVariant as _SyndromeMeasVariantMarker
from .metadata import Reference
from .primitives import PauliProductOperator
from .registers import (
    CheckFrame,
    DynamicRegisterDecl,
    InheritedRegisterDecl,
    RegisterDecl,
    RegisterPurpose,
    RegisterScope,
    SyndromeCregDecl,
    TransversalReadoutCregDecl,
)


def _validate_variant_registers(variant: OperationVariant) -> None:
    """Validate the register declarations against the registers of the variant circuit.

    Raises:
        ValueError: If the keys of ``registers`` are not exactly the
            circuit's registers, or if a declared size differs from its
            key register's size.
    """
    circuit_registers = {*variant.circuit.qregs, *variant.circuit.cregs}
    declared = set(variant.registers)
    undeclared = sorted(register.name for register in circuit_registers - declared)
    if undeclared:
        raise ValueError(f"circuit registers {undeclared} are not declared in registers")
    unused = sorted(register.name for register in declared - circuit_registers)
    if unused:
        raise ValueError(f"declared registers {unused} are not used by the circuit")
    for register, decl in variant.registers.items():
        if (isinstance(decl, (InheritedRegisterDecl, DynamicRegisterDecl))
                and decl.size != register.size):
            raise ValueError(
                f"declaration of register {register.name!r} has size {decl.size} "
                f"but the register has size {register.size}"
            )


def _validate_dynamic_syndrome_scope(variant: OperationVariant) -> None:
    """Validate the scope of the classical declarations carrying the syndrome purpose.

    Syndrome outcome bits are read after the operation returns, which
    only an output-scoped register survives to carry.

    Raises:
        ValueError: If a classical register is declared scratch-scoped
            with the syndrome purpose.
    """
    for register, decl in variant.registers.items():
        if (isinstance(register, ClassicalRegister)
                and isinstance(decl, DynamicRegisterDecl)
                and decl.scope is RegisterScope.SCRATCH
                and decl.purpose is RegisterPurpose.SYNDROME):
            raise ValueError(
                f"classical register {register.name!r} has purpose "
                f"{decl.purpose.value!r} with scope {decl.scope.value!r} "
                f"but must be output-scoped"
            )


def _validate_dynamic_transversal_readout_scope(variant: OperationVariant) -> None:
    """Validate the scope of the classical declarations carrying the transversal readout purpose.

    The bits of a check readout are read after the operation returns,
    which only an output-scoped register survives to carry.

    Raises:
        ValueError: If a classical register is declared scratch-scoped
            with the transversal readout purpose.
    """
    for register, decl in variant.registers.items():
        if (isinstance(register, ClassicalRegister)
                and isinstance(decl, DynamicRegisterDecl)
                and decl.scope is RegisterScope.SCRATCH
                and decl.purpose is RegisterPurpose.TRANSVERSAL_READOUT):
            raise ValueError(
                f"classical register {register.name!r} has purpose "
                f"{decl.purpose.value!r} with scope {decl.scope.value!r} "
                f"but must be output-scoped"
            )


_READOUT_PURPOSES = frozenset(
    {RegisterPurpose.LOGICAL_DATA, RegisterPurpose.LOGICAL_MEASUREMENT})


def _validate_readout_purpose_reserved(
        variant: OperationVariant, result_creg: ClassicalRegister | None) -> None:
    """Validate that no dynamic declaration seizes a logical-readout purpose.

    The logical-data and logical-measurement purposes mark the registers a
    consumer reads a logical result from, so a dynamic declaration may carry
    one only as the register the variant designates as its result register.
    That exemption is purpose-blind: a result register whose declared purpose
    disagrees with the operation kind is left to rule ``RESULT_CREG_PURPOSE``.

    Args:
        variant (OperationVariant): The variant whose declarations are checked.
        result_creg (ClassicalRegister | None): The register the variant
            designates as its result register, or ``None`` for a kind that
            designates none.

    Raises:
        ValueError: If a dynamic declaration other than ``result_creg``
            carries a logical-readout purpose.
    """
    for register, decl in variant.registers.items():
        if (isinstance(decl, DynamicRegisterDecl)
                and decl.purpose in _READOUT_PURPOSES
                and register != result_creg):
            raise ValueError(
                f"register {register.name!r} carries purpose {decl.purpose.value!r}, "
                f"reserved for the register carrying the logical readout"
            )


def _validate_no_loose_bits(circuit: QuantumCircuit) -> None:
    """Validate that every qubit and clbit of the circuit belongs to a register.

    Raises:
        ValueError: If a qubit or a clbit sits outside every register.
    """
    # Loose bits carry no name of their own, so the counts name the violation.
    loose_qubits = sum(1 for qubit in circuit.qubits if not circuit.find_bit(qubit).registers)
    loose_clbits = sum(1 for clbit in circuit.clbits if not circuit.find_bit(clbit).registers)
    if loose_qubits or loose_clbits:
        raise ValueError(
            f"circuit carries loose bits outside every register "
            f"({loose_qubits} quantum, {loose_clbits} classical); declare them in a "
            "register so each binds to a declaration"
        )


def _validate_boundary_barriers(circuit: QuantumCircuit) -> None:
    """Validate that the circuit fragment neither begins nor ends with a barrier, read through control flow.

    Raises:
        ValueError: If a barrier opens or closes the fragment, as a top-level
            instruction or as the first or last instruction of a block of a
            leading or trailing control-flow operation, at any depth.
    """
    positions = find_boundary_barriers(circuit)
    if positions:
        labels = " and ".join(position.value for position in positions)
        raise ValueError(
            f"circuit {labels} with a barrier instruction; "
            "inter-fragment synchronization is the consumer's responsibility"
        )


def _validate_condition_profile(circuit: QuantumCircuit) -> None:
    """Validate the control flow of the circuit against the supported conditional profile.

    Raises:
        ValueError: If the circuit carries a construct outside the supported
            conditional control flow, at any depth of its block nesting.
    """
    findings = find_condition_profile_violations(circuit)
    if findings:
        raise ValueError(
            "circuit carries control flow outside the supported conditional profile: "
            + "; ".join(finding.describe() for finding in findings)
            + "; keep conditionals to if-else statements on one classical bit or one "
            "whole classical register"
        )


def _validate_helper_resets(variant: OperationVariant) -> None:
    """Validate that the circuit resets each quantum register the variant creates before using it.

    A quantum register declared with ``RegisterScope.SCRATCH`` or
    ``RegisterScope.OUTPUT`` is covered: each of its qubits the circuit
    touches is first touched, barriers aside, by a reset instruction of the
    circuit's top level. A first touch inside a control-flow block, a reset
    included, counts as no reset.

    Raises:
        ValueError: If a touched qubit of a covered register is first touched
            by an instruction other than a top-level reset; the message lists
            every offending register and qubit.
    """
    covered = [
        register for register, decl in variant.registers.items()
        if isinstance(register, QuantumRegister)
        and isinstance(decl, DynamicRegisterDecl)
        and decl.scope in (RegisterScope.SCRATCH, RegisterScope.OUTPUT)
    ]
    findings = find_unreset_qubits(variant.circuit, covered)
    if findings:
        raise ValueError(
            "circuit uses qubits of scratch or output quantum registers without a reset first: "
            + "; ".join(finding.describe() for finding in findings)
            + "; reset each such qubit at the circuit's top level before any other instruction on it"
        )


def _validate_readout_bits_measured(variant: OperationVariant) -> None:
    """Validate that a measurement of the circuit writes every bit of each register a readout declaration names.

    Measurements inside control-flow blocks count; a classical store does
    not write a bit in this sense.

    Raises:
        ValueError: If a bit of a register named in ``syndrome_cregs`` or in
            ``transversal_readout_cregs`` is written by no measurement; the
            message lists every offending register and bit.
    """
    names = {decl.name for decls in (variant.syndrome_cregs, variant.transversal_readout_cregs)
             for decl in decls or ()}
    named = [creg for creg in variant.circuit.cregs if creg.name in names]
    findings = find_unmeasured_bits(variant.circuit, named)
    if findings:
        raise ValueError(
            "readout registers carry bits that no measurement writes: "
            + "; ".join(finding.describe() for finding in findings)
        )


def _validate_state_key(state: str) -> None:
    """Validate a target-state key against the logical-state alphabet.

    Raises:
        ValueError: If any character is outside the alphabet.
    """
    outside = sorted(set(state) - STATE_KEY_ALPHABET)
    if outside:
        raise ValueError(
            f"state characters {outside} are outside the alphabet "
            f"{sorted(STATE_KEY_ALPHABET)}"
        )


def _validate_output_register(
        variant: OperationVariant, register: ClassicalRegister, field_name: str) -> None:
    """Validate that a classical register is an output-scoped register of the variant.

    Raises:
        ValueError: If ``register`` is not a key of ``registers`` or its
            declaration does not carry ``RegisterScope.OUTPUT``.
    """
    decl = variant.registers.get(register)
    if decl is None:
        raise ValueError(f"{field_name} {register.name!r} is not a declared register")
    if decl.scope is not RegisterScope.OUTPUT:
        raise ValueError(
            f"{field_name} {register.name!r} has scope {decl.scope.value!r} "
            f"but must be output-scoped"
        )


def _validate_readout_registers(variant: OperationVariant) -> None:
    """Validate that every readout declaration names an output-scoped classical register of the variant.

    Raises:
        ValueError: If an entry of ``syndrome_cregs`` or of
            ``transversal_readout_cregs`` names no classical register of
            ``circuit``, or names one whose declaration does not carry
            ``RegisterScope.OUTPUT``.
    """
    cregs = {creg.name: creg for creg in variant.circuit.cregs}
    readout_fields = (
        ("syndrome register", variant.syndrome_cregs),
        ("transversal readout register", variant.transversal_readout_cregs),
    )
    for field_name, decls in readout_fields:
        for decl in decls or ():
            creg = cregs.get(decl.name)
            if creg is None:
                raise ValueError(f"{field_name} {decl.name!r} is not a declared register")
            _validate_output_register(variant, creg, field_name)


def _validate_readout_registers_declared_once(variant: OperationVariant) -> None:
    """Validate that ``syndrome_cregs`` names each register once and that no register is in both readout fields.

    Several ``transversal_readout_cregs`` entries may name one register.

    Raises:
        ValueError: If two entries of ``syndrome_cregs`` name one register, or
            if an entry of ``transversal_readout_cregs`` names a register an
            entry of ``syndrome_cregs`` names.
    """
    syndrome_names: set[str] = set()
    for decl in variant.syndrome_cregs or ():
        if decl.name in syndrome_names:
            raise ValueError(f"syndrome register {decl.name!r} is named by more than one syndrome_cregs entry")
        syndrome_names.add(decl.name)
    for decl in variant.transversal_readout_cregs or ():
        if decl.name in syndrome_names:
            raise ValueError(
                f"register {decl.name!r} is declared in both syndrome_cregs and transversal_readout_cregs"
            )


def _transversal_readouts_repeat_a_check(
        earlier: TransversalReadoutCregDecl, later: TransversalReadoutCregDecl) -> bool:
    """Return whether two transversal readout declarations declare a common check of one source.

    An absent ``indices`` names every row of the source, so it shares a
    check with any declaration of that source naming at least one row; an
    empty ``indices`` names none.
    """
    if earlier.source != later.source:
        return False
    if earlier.indices is None or later.indices is None:
        other = later.indices if earlier.indices is None else earlier.indices
        return other is None or len(other) > 0
    return not set(earlier.indices).isdisjoint(later.indices)


def _validate_transversal_readouts_sharing_a_register(variant: OperationVariant) -> None:
    """Validate that ``transversal_readout_cregs`` declarations naming one register declare no check twice and agree.

    Agreement covers ``block_index`` and ``qubits``. An absent
    ``qubits`` reads bit ``i`` from block qubit ``i``, so it agrees with
    one listing ``0`` to the register's size minus one; ``block_index``
    is compared only between two declarations carrying one. An absent
    ``indices`` names every row of its source, an empty one none.

    Raises:
        ValueError: If two declarations naming one register declare a
            common check of one source, or if they differ in
            ``block_index`` or in the qubits the register's bits read.
    """
    sizes = {creg.name: creg.size for creg in variant.circuit.cregs}
    earlier_by_name: dict[str, list[TransversalReadoutCregDecl]] = {}
    for decl in variant.transversal_readout_cregs or ():
        earlier_decls = earlier_by_name.setdefault(decl.name, [])
        identity = tuple(range(sizes[decl.name]))
        for earlier in earlier_decls:
            if _transversal_readouts_repeat_a_check(earlier, decl):
                raise ValueError(
                    f"transversal readout register {decl.name!r} declares a check of "
                    f"{decl.source.value} in more than one entry"
                )
            if None not in (earlier.block_index, decl.block_index) and earlier.block_index != decl.block_index:
                raise ValueError(
                    f"transversal readout register {decl.name!r} is declared with block_index "
                    f"{earlier.block_index} and {decl.block_index}"
                )
            earlier_qubits = identity if earlier.qubits is None else earlier.qubits
            qubits = identity if decl.qubits is None else decl.qubits
            if earlier_qubits != qubits:
                written = ["every block qubit in order" if q is None else str(q) for q in (earlier.qubits, decl.qubits)]
                raise ValueError(
                    f"transversal readout register {decl.name!r} is declared reading qubits "
                    f"{written[0]} and {written[1]}"
                )
        earlier_decls.append(decl)


def _validate_readout_purposes_not_crossed(variant: OperationVariant) -> None:
    """Validate that no readout declaration names a register carrying the other field's purpose.

    Raises:
        ValueError: If an entry of ``syndrome_cregs`` names a register
            declared with ``RegisterPurpose.TRANSVERSAL_READOUT``, or an
            entry of ``transversal_readout_cregs`` one declared with
            ``RegisterPurpose.SYNDROME``.
    """
    cregs = {creg.name: creg for creg in variant.circuit.cregs}
    readout_fields = (
        ("syndrome register", variant.syndrome_cregs, RegisterPurpose.TRANSVERSAL_READOUT),
        ("transversal readout register", variant.transversal_readout_cregs, RegisterPurpose.SYNDROME),
    )
    for field_name, decls, crossed in readout_fields:
        for decl in decls or ():
            if variant.registers[cregs[decl.name]].purpose is crossed:
                raise ValueError(f"{field_name} {decl.name!r} carries purpose {crossed.value!r}")


def _validate_result_creg_placement(
        variant: OperationVariant, result_creg: ClassicalRegister, *,
        transversal_readout_allowed: bool) -> None:
    """Validate that the readout declarations name the result register only where the kind admits it.

    Args:
        variant (OperationVariant): The variant whose readout declarations
            are checked.
        result_creg (ClassicalRegister): The variant's result register.
        transversal_readout_allowed (bool): Whether an entry of
            ``transversal_readout_cregs`` may name ``result_creg``.

    Raises:
        ValueError: If an entry of ``syndrome_cregs`` names
            ``result_creg``, or, unless ``transversal_readout_allowed``,
            an entry of ``transversal_readout_cregs`` does.
    """
    readout_fields = [("syndrome_cregs", variant.syndrome_cregs)]
    if not transversal_readout_allowed:
        readout_fields.append(("transversal_readout_cregs", variant.transversal_readout_cregs))
    for field_name, decls in readout_fields:
        if any(decl.name == result_creg.name for decl in decls or ()):
            raise ValueError(f"{field_name} names the result_creg {result_creg.name!r}")


def _validate_result_creg_purpose(
        variant: OperationVariant, register: ClassicalRegister,
        expected: RegisterPurpose) -> None:
    """Validate the declared purpose of a result register against the operation kind.

    A declaration leaving the purpose unset is admitted.

    Raises:
        ValueError: If the declaration carries a purpose other than
            ``expected``.
    """
    purpose = getattr(variant.registers.get(register), "purpose", None)
    if purpose is not None and purpose is not expected:
        raise ValueError(
            f"result_creg {register.name!r} has purpose {purpose!r} but must be {expected!r}"
        )


def _declares_data_register(decl: RegisterDecl | None) -> bool:
    """Return whether ``decl`` declares the logical-data register.

    A declaration qualifies through a logical-data purpose
    classification or, when its purpose is unset, by inheriting the
    template entry that carries the reserved data-register name: the
    reserved name is the format's data-register binding, while the
    purpose is optional metadata.
    """
    if getattr(decl, "purpose", None) is RegisterPurpose.LOGICAL_DATA:
        return True
    return (
        isinstance(decl, InheritedRegisterDecl)
        and decl.purpose is None
        and decl.target.name == RESERVED_DATA_QREG_KEY
    )


def _validate_no_block_index(
        registers: Mapping[QuantumRegister | ClassicalRegister, RegisterDecl]) -> None:
    """Validate that no inherited declaration carries a block index.

    A ``block_index`` names one of several operand blocks, which only the
    multi-block operations (logical gates and logical measurement) address;
    the single-block operations bind their block from their operand qubits and
    carry no ``block_index`` at any scope.

    Raises:
        ValueError: If an inherited declaration carries a non-``None``
            ``block_index``.
    """
    offending = sorted(
        register.name
        for register, decl in registers.items()
        if isinstance(decl, InheritedRegisterDecl)
        and decl.block_index is not None
    )
    if offending:
        raise ValueError(
            f"inherited declaration(s) {offending} carry a block_index, "
            f"which only multi-block operations may declare"
        )


def _validate_operand_wildcards(operands: Sequence[Operand]) -> None:
    """Validate that no code block mixes wildcard and concrete operands.

    Raises:
        ValueError: If a block carries both wildcard and concrete
            operands.
    """
    per_block: dict[int, list[Operand]] = {}
    for operand in operands:
        per_block.setdefault(operand.block, []).append(operand)
    for block, block_operands in per_block.items():
        wildcards = sum(1 for operand in block_operands if operand.logical_qubit is None)
        if 0 < wildcards < len(block_operands):
            raise ValueError(
                f"block {block} mixes {wildcards} wildcard with "
                f"{len(block_operands) - wildcards} concrete operands"
            )


def _validate_operand_pins(operands: Sequence[Operand]) -> None:
    """Validate that no code block pins the same logical qubit twice.

    Raises:
        ValueError: If two operands share a block and a concrete
            ``logical_qubit``, a shape no call can select. Wildcard
            operands (``logical_qubit`` is ``None``) do not count.
    """
    seen: set[tuple[int, int]] = set()
    for operand in operands:
        if operand.logical_qubit is None:
            continue
        pin = (operand.block, operand.logical_qubit)
        if pin in seen:
            raise ValueError(
                f"block {operand.block} pins logical qubit "
                f"{operand.logical_qubit} more than once")
        seen.add(pin)


def _validate_block_indices(
        registers: Mapping[QuantumRegister | ClassicalRegister, RegisterDecl],
        operands: Sequence[Operand]) -> None:
    """Validate inherited declarations against the operand blocks.

    Raises:
        ValueError: If a block-scoped inherited declaration carries no
            ``block_index``, or one matching no operand's ``block``, or if a
            global-scoped inherited declaration carries a ``block_index``.
    """
    operand_blocks = {operand.block for operand in operands}
    for register, decl in registers.items():
        if not isinstance(decl, InheritedRegisterDecl):
            continue
        if decl.scope is RegisterScope.GLOBAL and decl.block_index is not None:
            raise ValueError(
                f"global-scoped declaration of register {register.name!r} carries a "
                f"block_index, but a global register is not per-block"
            )
        if decl.scope is not RegisterScope.BLOCK:
            continue
        if decl.block_index is None:
            raise ValueError(
                f"block-scoped declaration of register {register.name!r} "
                f"must carry a block_index"
            )
        if decl.block_index not in operand_blocks:
            raise ValueError(
                f"block_index {decl.block_index} of register {register.name!r} matches "
                f"no operand block {sorted(operand_blocks)}"
            )


def _readout_declarations(
        variant: OperationVariant) -> tuple[SyndromeCregDecl | TransversalReadoutCregDecl, ...]:
    """Return the declarations of both readout fields of ``variant``, those of ``syndrome_cregs`` first."""
    return (*(variant.syndrome_cregs or ()), *(variant.transversal_readout_cregs or ()))


def _validate_readout_block_indices(variant: OperationVariant, operands: Sequence[Operand]) -> None:
    """Validate that every readout declaration names one of the operand blocks.

    Raises:
        ValueError: If a declaration of ``syndrome_cregs`` or
            ``transversal_readout_cregs`` carries no ``block_index``, or one
            matching no operand's ``block``.
    """
    operand_blocks = {operand.block for operand in operands}
    for decl in _readout_declarations(variant):
        if decl.block_index is None:
            raise ValueError(f"readout declaration of register {decl.name!r} must carry a block_index")
        if decl.block_index not in operand_blocks:
            raise ValueError(
                f"block_index {decl.block_index} of the readout declaration of register {decl.name!r} "
                f"matches no operand block {sorted(operand_blocks)}"
            )


def _validate_no_readout_block_index(variant: OperationVariant) -> None:
    """Validate that no readout declaration carries a block index.

    A ``block_index`` names one of several operand blocks, which only the
    multi-block operations (logical gates and logical measurement) address.

    Raises:
        ValueError: If a declaration of ``syndrome_cregs`` or
            ``transversal_readout_cregs`` carries a non-``None``
            ``block_index``.
    """
    for decl in _readout_declarations(variant):
        if decl.block_index is not None:
            raise ValueError(
                f"readout declaration of register {decl.name!r} carries a block_index, "
                f"which only multi-block operations may declare"
            )


def _validate_readout_frames(variant: OperationVariant) -> None:
    """Validate that every readout declaration names its frame.

    Raises:
        ValueError: If a declaration of ``syndrome_cregs`` or
            ``transversal_readout_cregs`` carries no ``frame``.
    """
    for decl in _readout_declarations(variant):
        if decl.frame is None:
            raise ValueError(f"readout declaration of register {decl.name!r} must carry a frame")


def _exit_frame_readouts[D: (SyndromeCregDecl, TransversalReadoutCregDecl)](
        decls: tuple[D, ...] | None, prep_name: str) -> tuple[D, ...] | None:
    """Return a preparation's readout declarations with the exit frame stated on each.

    A declaration without ``frame`` takes the preparation's default, the exit
    frame, which the returned copy states explicitly; one stating the exit
    frame is returned as given. ``None`` is returned as ``None``.

    Raises:
        ValueError: If a declaration states the entry frame.
    """
    if decls is None:
        return None
    for decl in decls:
        if decl.frame is CheckFrame.ENTRY:
            raise ValueError(
                f"readout declaration of register {decl.name!r} of state-preparation variant "
                f"{prep_name!r} names checks in the entry frame, which a reset's entering state "
                "does not carry"
            )
    return tuple(decl if decl.frame is CheckFrame.EXIT else replace(decl, frame=CheckFrame.EXIT) for decl in decls)


class MeasurementBasis(StrEnum):
    """Measurement basis for a whole-block data measurement.

    X - Pauli-X basis.
    Y - Pauli-Y basis.
    Z - Pauli-Z basis (the computational basis).

    The basis applies uniformly to every logical qubit in the measured
    block. Wherever an API accepts this enum, the member value string
    is accepted interchangeably, matched case-sensitively (``"X"``,
    ``"Y"``, ``"Z"``).
    """
    X = "X"
    Y = "Y"
    Z = "Z"


@beartype
@dataclass(frozen=True, slots=True)
class Operand:
    """One logical-qubit argument of a logical operation.

    Operands sharing a ``block`` value act on the same code block. A
    wildcard operand (``logical_qubit=None``) asserts that the
    operation is permutation-invariant over the block's logical
    qubits; within one block, operands are either all concrete or all
    wildcards, and an all-wildcard block covers the block's full
    logical-qubit set, checked at document registration.

    Attributes:
        block (int): Code-block label; operands with equal labels
            address the same code block.
        logical_qubit (int | None): Logical-qubit index within the
            block, or ``None`` for a wildcard position.
        role (str | None): Informational role of the operand within
            the operation (e.g. ``"control"``); never participates in
            equality comparisons, so operands differing only in role
            are equal and hash alike.
    """
    block: int
    logical_qubit: int | None
    role: str | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        """Validate the operand indices.

        Raises:
            ValueError: If ``block`` is negative, or ``logical_qubit``
                is negative.
        """
        if self.block < 0:
            raise ValueError(f"block must be non-negative, got {self.block}")
        if self.logical_qubit is not None and self.logical_qubit < 0:
            raise ValueError(f"logical_qubit must be non-negative, got {self.logical_qubit}")


@beartype
@dataclass(frozen=True, kw_only=True, slots=True)
class OperationVariant:
    """Shared base of the six operation-variant kinds.

    A variant is one named implementation of a logical operation,
    carried as a live circuit fragment plus one register declaration
    per register the fragment uses. ``registers`` is keyed by the live
    register objects of ``circuit``; each declaration states how its
    register binds (inherited from the document's register template or
    allocated dynamically). The stored circuit is the canonical form and
    is read-only: ``circuit`` returns the stored object itself.

    Attributes:
        name (str): Variant name; the handle other document sections
            use to address the variant.
        circuit (QuantumCircuit): Circuit fragment implementing the
            operation; read-only, like every field of the frozen
            variant: a changed circuit goes into a copy made with
            ``dataclasses.replace``.
        registers (Mapping[QuantumRegister | ClassicalRegister, RegisterDecl]):
            One declaration per register of ``circuit``, keyed by the
            live register object. Defaults to an empty mapping.
        fault_tolerant (bool): Whether the variant provides
            fault-tolerance guarantees.
        description (str | None): Human-readable summary of the
            variant.
        references (tuple[Reference, ...]): Citations attached to the
            variant; sequence input is normalized to a tuple at
            construction.
        syndrome_cregs (tuple[SyndromeCregDecl, ...] | None):
            Check readouts holding one bit per check, in declaration
            order; each entry names a distinct output-scoped register of
            the variant, one ``transversal_readout_cregs`` does not name,
            and the source whose checks the register's bits store.
            No named register carries ``RegisterPurpose.TRANSVERSAL_READOUT``.
            A measurement writes every bit of each named register.
            ``None`` means the field is absent; an empty tuple declares
            no check readout; sequence input is normalized to a tuple at
            construction.
        transversal_readout_cregs (tuple[TransversalReadoutCregDecl, ...] | None):
            Check readouts holding one bit per block qubit read, in
            declaration order; each entry names an output-scoped register
            of the variant that ``syndrome_cregs`` does not name, and
            several entries may name one register, agreeing on
            ``block_index`` and ``qubits`` and declaring no check twice.
            No named register carries ``RegisterPurpose.SYNDROME``.
            A measurement writes every bit of each named register.
            ``None`` means the field is absent; an empty tuple declares
            no check readout; sequence input is normalized to a tuple at
            construction.
        source_qasm (str | None): OpenQASM text the loader built the
            variant from, which the variant re-saves byte for byte; set
            only on the variant the loader built, so a copy made with
            ``dataclasses.replace`` carries ``None`` and saves its own
            circuit. Not a constructor argument; never participates in
            equality comparisons.
    """
    name: str
    circuit: QuantumCircuit = field(hash=False)
    registers: Mapping[QuantumRegister | ClassicalRegister, RegisterDecl] = field(
        default_factory=dict, hash=False)
    fault_tolerant: bool
    description: str | None = None
    references: Sequence[Reference] = ()
    syndrome_cregs: Sequence[SyndromeCregDecl] | None = None
    transversal_readout_cregs: Sequence[TransversalReadoutCregDecl] | None = None
    source_qasm: str | None = field(default=None, init=False, compare=False)

    def __post_init__(self) -> None:
        """Freeze ``registers``, copy ``circuit``, and validate the register bindings and readout declarations.

        ``registers`` is frozen into a read-only ``MappingProxyType``
        view and an independent copy of ``circuit`` is stored at
        construction, so later mutation of the caller's circuit does not
        reach the stored one.

        Raises:
            ValueError: If the keys of ``registers`` are not
                exactly the registers of ``circuit`` (matching is by
                register object, pinning names and sizes; rules
                ``QASM_REGISTER_NAME_UNDECLARED`` and
                ``QASM_REGISTER_NAME_UNUSED``); if an inherited
                declaration's target size or a dynamic declaration's
                declared size differs from its key register's size
                (rule ``QASM_REGISTER_SIZE``); if a scratch-scoped
                classical declaration carries the syndrome purpose
                (rule ``REG_DYNAMIC_SYNDROME_SCOPE``); if a scratch-scoped
                classical declaration carries the transversal readout
                purpose (rule ``REG_DYNAMIC_TRANSVERSAL_READOUT_SCOPE``);
                if the circuit carries a qubit or a clbit outside every
                register (rule ``QASM_LOOSE_BIT``); if a ``barrier``
                instruction opens or closes the circuit, at its top level
                or inside a block of a leading or trailing control-flow
                operation (rule ``QASM_BOUNDARY_BARRIER``); if the circuit
                carries control flow outside the supported conditional
                profile (rule ``QASM_CONDITION_PROFILE``); if a qubit of a
                quantum register declared with ``RegisterScope.SCRATCH`` or
                ``RegisterScope.OUTPUT`` that the circuit touches is first
                touched, barriers aside, by an instruction other than a reset
                of the circuit's top level (rule ``QASM_HELPER_RESET``); if an
                entry of ``syndrome_cregs`` names no classical register of
                ``circuit``, or names one whose declaration does not carry
                ``RegisterScope.OUTPUT`` (rule ``SYN_CREG_NAME``); if an
                entry of ``transversal_readout_cregs`` does so (rule
                ``TRO_CREG_NAME``); if two entries of ``syndrome_cregs``
                name one register (rule ``SYN_CREG_UNIQUE``); if an
                entry of ``transversal_readout_cregs`` names a register an
                entry of ``syndrome_cregs`` names (rule
                ``READOUT_ONE_FIELD``); if two entries of
                ``transversal_readout_cregs`` naming one register declare a
                common check of one source, an absent ``indices`` naming
                every row (rule ``TRO_CHECK_UNIQUE``); if two such
                entries differ in ``block_index``, both carrying one, or in
                the qubits the register's bits read, an absent ``qubits``
                reading bit ``i`` from block qubit ``i`` (rule
                ``TRO_SHARED_REGISTER``); if an entry of
                ``syndrome_cregs`` names a register declared with
                ``RegisterPurpose.TRANSVERSAL_READOUT``, or an entry of
                ``transversal_readout_cregs`` one declared with
                ``RegisterPurpose.SYNDROME`` (rule
                ``READOUT_PURPOSE_CROSSED``); or if a bit of a register an
                entry of either readout field names is written by no
                measurement, measurements inside control-flow blocks
                included (rule ``READOUT_BITS_MEASURED``).
        """
        # object.__setattr__ bypasses the frozen-dataclass guard.
        object.__setattr__(self, "circuit", self.circuit.copy())
        object.__setattr__(self, "registers", MappingProxyType(dict(self.registers)))
        object.__setattr__(self, "references", tuple(self.references))
        if self.syndrome_cregs is not None:
            object.__setattr__(self, "syndrome_cregs", tuple(self.syndrome_cregs))
        if self.transversal_readout_cregs is not None:
            object.__setattr__(self, "transversal_readout_cregs", tuple(self.transversal_readout_cregs))
        _validate_variant_registers(self)
        _validate_dynamic_syndrome_scope(self)
        _validate_dynamic_transversal_readout_scope(self)
        _validate_no_loose_bits(self.circuit)
        _validate_boundary_barriers(self.circuit)
        _validate_condition_profile(self.circuit)
        _validate_helper_resets(self)
        _validate_readout_registers(self)
        _validate_readout_registers_declared_once(self)
        _validate_transversal_readouts_sharing_a_register(self)
        _validate_readout_purposes_not_crossed(self)
        _validate_readout_bits_measured(self)


@beartype
@dataclass(frozen=True, kw_only=True, slots=True)
class StatePreparationVariant(OperationVariant, _StatePrepVariantMarker):
    """State-preparation variant for one target logical state.

    State preparation produces the target logical state from physical
    qubits that all start in ``|0⟩``. Variants are grouped by target
    state.

    Attributes:
        name (str): Variant name; the handle other document sections
            use to address the variant.
        circuit (QuantumCircuit): Circuit fragment implementing the
            preparation; read-only, like every field of the frozen
            variant: a changed circuit goes into a copy made with
            ``dataclasses.replace``.
        registers (Mapping[QuantumRegister | ClassicalRegister, RegisterDecl]):
            One declaration per register of ``circuit``, keyed by the
            live register object. Defaults to an empty mapping.
        fault_tolerant (bool): Whether the variant provides
            fault-tolerance guarantees.
        description (str | None): Human-readable summary of the
            variant.
        references (tuple[Reference, ...]): Citations attached to the
            variant; sequence input is normalized to a tuple at
            construction.
        syndrome_cregs (tuple[SyndromeCregDecl, ...] | None):
            Check readouts holding one bit per check, in declaration
            order; each entry names a distinct output-scoped register of
            the variant, one ``transversal_readout_cregs`` does not name,
            and the source whose checks the register's bits store.
            No named register carries ``RegisterPurpose.TRANSVERSAL_READOUT``.
            A measurement writes every bit of each named register.
            No entry carries a ``block_index``.
            ``None`` means the field is absent; an empty tuple declares
            no check readout; sequence input is normalized to a tuple at
            construction.
        transversal_readout_cregs (tuple[TransversalReadoutCregDecl, ...] | None):
            Check readouts holding one bit per block qubit read, in
            declaration order; each entry names an output-scoped register
            of the variant that ``syndrome_cregs`` does not name, and
            several entries may name one register, agreeing on
            ``block_index`` and ``qubits`` and declaring no check twice.
            No named register carries ``RegisterPurpose.SYNDROME``.
            A measurement writes every bit of each named register.
            No entry carries a ``block_index``.
            ``None`` means the field is absent; an empty tuple declares
            no check readout; sequence input is normalized to a tuple at
            construction.
        source_qasm (str | None): OpenQASM text the loader built the
            variant from, which the variant re-saves byte for byte; set
            only on the variant the loader built, so a copy made with
            ``dataclasses.replace`` carries ``None`` and saves its own
            circuit. Not a constructor argument; never participates in
            equality comparisons.
        state (str): Target logical state key: one character per
            logical qubit of the block, in the block's logical-qubit
            order, over the alphabet ``0``, ``1``, ``+``, ``-``,
            ``i``, ``j`` (``j`` denotes the minus-i eigenstate). The
            key's length equals the code's logical-qubit count,
            checked at document registration.
    """
    state: str

    def __post_init__(self) -> None:
        """Validate the target-state key alphabet.

        Runs the shared ``OperationVariant`` register checks, then
        validates ``state``.

        Raises:
            ValueError: If any character of ``state`` is
                outside the alphabet ``0``, ``1``, ``+``, ``-``,
                ``i``, ``j`` (rule ``STATE_KEY_VALUE``); if a dynamic
                declaration carries a logical-readout purpose (rule
                ``REG_READOUT_PURPOSE_RESERVED``); if an inherited
                declaration carries a ``block_index`` (rule
                ``REG_BLOCK_INDEX_NOT_MULTIBLOCK``); if a readout
                declaration carries a ``block_index`` (rule
                ``READOUT_BLOCK_INDEX_FORBIDDEN``); or on any violation
                of the shared ``OperationVariant`` checks.
        """
        # Explicit base call: slots=True rebuilds the class, so the zero-argument
        # super() of a variant subclass resolves against the pre-rebuild class.
        OperationVariant.__post_init__(self)
        _validate_no_block_index(self.registers)
        _validate_no_readout_block_index(self)
        _validate_state_key(self.state)
        _validate_readout_purpose_reserved(self, None)


@beartype
@dataclass(frozen=True, kw_only=True, slots=True)
class ResetVariant(OperationVariant, _ResetVariantMarker):
    """Reset variant for one target logical state.

    Reset returns a code block in an arbitrary state to a known
    logical state; unlike state preparation, the circuit cannot assume
    physical ``|0⟩`` input and typically starts with physical reset
    instructions. Variants are grouped by target state.

    Attributes:
        name (str): Variant name; the handle other document sections
            use to address the variant.
        circuit (QuantumCircuit): Circuit fragment implementing the
            reset; read-only, like every field of the frozen
            variant: a changed circuit goes into a copy made with
            ``dataclasses.replace``.
        registers (Mapping[QuantumRegister | ClassicalRegister, RegisterDecl]):
            One declaration per register of ``circuit``, keyed by the
            live register object. Defaults to an empty mapping.
        fault_tolerant (bool): Whether the variant provides
            fault-tolerance guarantees.
        description (str | None): Human-readable summary of the
            variant.
        references (tuple[Reference, ...]): Citations attached to the
            variant; sequence input is normalized to a tuple at
            construction.
        syndrome_cregs (tuple[SyndromeCregDecl, ...] | None):
            Check readouts holding one bit per check, in declaration
            order; each entry names a distinct output-scoped register of
            the variant, one ``transversal_readout_cregs`` does not name,
            and the source whose checks the register's bits store.
            No named register carries ``RegisterPurpose.TRANSVERSAL_READOUT``.
            A measurement writes every bit of each named register.
            No entry carries a ``block_index``, and each states its
            ``frame``.
            ``None`` means the field is absent; an empty tuple declares
            no check readout; sequence input is normalized to a tuple at
            construction.
        transversal_readout_cregs (tuple[TransversalReadoutCregDecl, ...] | None):
            Check readouts holding one bit per block qubit read, in
            declaration order; each entry names an output-scoped register
            of the variant that ``syndrome_cregs`` does not name, and
            several entries may name one register, agreeing on
            ``block_index`` and ``qubits`` and declaring no check twice.
            No named register carries ``RegisterPurpose.SYNDROME``.
            A measurement writes every bit of each named register.
            No entry carries a ``block_index``, and each states its
            ``frame``.
            ``None`` means the field is absent; an empty tuple declares
            no check readout; sequence input is normalized to a tuple at
            construction.
        source_qasm (str | None): OpenQASM text the loader built the
            variant from, which the variant re-saves byte for byte; set
            only on the variant the loader built, so a copy made with
            ``dataclasses.replace`` carries ``None`` and saves its own
            circuit. Not a constructor argument; never participates in
            equality comparisons.
        state (str): Target logical state key: one character per
            logical qubit of the block, in the block's logical-qubit
            order, over the alphabet ``0``, ``1``, ``+``, ``-``,
            ``i``, ``j`` (``j`` denotes the minus-i eigenstate). The
            key's length equals the code's logical-qubit count,
            checked at document registration.
    """
    state: str

    @classmethod
    @beartype
    def from_state_preparation(
            cls, prep: StatePreparationVariant, *,
            name: str | None = None) -> ResetVariant:
        """Derive a reset variant from a state-preparation variant.

        Reset to a state is reset to zero followed by preparation: the
        derived circuit is the preparation body preceded by one physical
        reset instruction on each data qubit except those the body
        already opens with a reset, so every data qubit of the derived
        circuit is reset before any instruction other than a barrier acts
        on it. The
        body opens a qubit with a reset when the first instruction acting
        on it, a barrier not counting, is a reset outside any control-flow
        block. The data register is identified by its declaration: a
        logical-data purpose classification or, when the purpose is
        unset, an inherited declaration whose template entry carries the
        reserved data-register name. The returned variant is an
        independent object with no remaining tie to ``prep``.

        Both readout fields are copied. The derived circuit gives the
        preparation body the input it assumes, its data register in
        physical ``|0⟩`` (no other register carries an assumed state in either
        kind), so a readout declared in the exit frame holds on the reset
        as on the preparation. A declaration without ``frame`` takes the
        preparation's default, the exit frame, and is copied with
        ``CheckFrame.EXIT`` stated, as the reset kind has no default
        frame. An absent field stays absent and an empty one empty.

        Args:
            prep (StatePreparationVariant): Source variant supplying
                the target state, the circuit body, the register
                declarations, and the readout declarations.
            name (str | None): Name of the derived variant; ``None``
                defaults to the name of ``prep``.

        Returns:
            ResetVariant: The derived reset variant.

        Raises:
            ValueError: If ``prep`` declares no logical-data register.
            ValueError: If a readout declaration of ``prep`` states
                ``CheckFrame.ENTRY``: it names checks of the physical
                ``|0⟩`` input of the preparation, which the arbitrary state
                entering the reset does not share.
            ValueError: If the derived variant fails one of
                its construction checks.
        """
        body = prep.circuit
        data_registers = [
            register for register in body.qregs
            if _declares_data_register(prep.registers.get(register))
        ]
        if not data_registers:
            raise ValueError(
                f"state-preparation variant {prep.name!r} declares no logical-data "
                "register to reset"
            )
        reset_first = find_reset_first_qubits(body)
        circuit = QuantumCircuit(*body.qregs, *body.cregs)
        for register in data_registers:
            for qubit in register:
                if qubit not in reset_first:
                    circuit.reset(qubit)
        circuit.compose(body, inplace=True)
        return cls(
            name=prep.name if name is None else name,
            circuit=circuit,
            registers=dict(prep.registers),
            fault_tolerant=prep.fault_tolerant,
            description=prep.description,
            references=prep.references,
            syndrome_cregs=_exit_frame_readouts(prep.syndrome_cregs, prep.name),
            transversal_readout_cregs=_exit_frame_readouts(prep.transversal_readout_cregs, prep.name),
            state=prep.state,
        )

    def __post_init__(self) -> None:
        """Validate the target-state key alphabet.

        Runs the shared ``OperationVariant`` register checks, then
        validates ``state``.

        Raises:
            ValueError: If any character of ``state`` is
                outside the alphabet ``0``, ``1``, ``+``, ``-``,
                ``i``, ``j`` (rule ``STATE_KEY_VALUE``); if a dynamic
                declaration carries a logical-readout purpose (rule
                ``REG_READOUT_PURPOSE_RESERVED``); if an inherited
                declaration carries a ``block_index`` (rule
                ``REG_BLOCK_INDEX_NOT_MULTIBLOCK``); if a readout
                declaration carries a ``block_index`` (rule
                ``READOUT_BLOCK_INDEX_FORBIDDEN``) or carries no
                ``frame`` (rule ``READOUT_FRAME_REQUIRED``); or on any
                violation of the shared ``OperationVariant`` checks.
        """
        OperationVariant.__post_init__(self)
        _validate_no_block_index(self.registers)
        _validate_no_readout_block_index(self)
        _validate_readout_frames(self)
        _validate_state_key(self.state)
        _validate_readout_purpose_reserved(self, None)


@beartype
@dataclass(frozen=True, kw_only=True, slots=True)
class DataMeasurementVariant(OperationVariant, _DataMeasVariantMarker):
    """Data-measurement variant for one measurement basis.

    Data measurement measures every physical qubit of a single code
    block in one uniform basis, destroying the encoded state;
    consumers decode the raw physical outcomes into logical results.
    Variants are grouped by basis.

    A variant whose ``syndrome_cregs`` and ``transversal_readout_cregs``
    are both ``None`` implies a check readout of ``result_creg``, set by
    the code type and the basis: over ``H_Z`` under ``Z`` and over
    ``H_X`` under ``X`` for a CSS code, over ``gauge_Z`` under ``Z`` and
    over ``gauge_X`` under ``X`` for a subsystem-CSS code, and none
    under ``Y`` or for a stabilizer or subsystem-stabilizer code. The
    implied readout means the same as a ``transversal_readout_cregs``
    entry naming ``result_creg`` over that source in the entry frame.
    Any declaration in either field, an empty one included, replaces
    it entirely, so an empty ``transversal_readout_cregs`` declares no
    readout. The variant stores both fields as declared and never fills in
    the implied readout.

    Attributes:
        name (str): Variant name; the handle other document sections
            use to address the variant.
        circuit (QuantumCircuit): Circuit fragment implementing the
            measurement; read-only, like every field of the frozen
            variant: a changed circuit goes into a copy made with
            ``dataclasses.replace``.
        registers (Mapping[QuantumRegister | ClassicalRegister, RegisterDecl]):
            One declaration per register of ``circuit``, keyed by the
            live register object. Defaults to an empty mapping.
        fault_tolerant (bool): Whether the variant provides
            fault-tolerance guarantees.
        description (str | None): Human-readable summary of the
            variant.
        references (tuple[Reference, ...]): Citations attached to the
            variant; sequence input is normalized to a tuple at
            construction.
        syndrome_cregs (tuple[SyndromeCregDecl, ...] | None):
            Check readouts holding one bit per check, in declaration
            order; each entry names a distinct output-scoped register of
            the variant, one ``transversal_readout_cregs`` does not name,
            and the source whose checks the register's bits store.
            No named register carries ``RegisterPurpose.TRANSVERSAL_READOUT``.
            A measurement writes every bit of each named register.
            No entry names ``result_creg``.
            No entry carries a ``block_index``.
            ``None`` means the field is absent; an empty tuple declares
            no check readout; sequence input is normalized to a tuple at
            construction.
        transversal_readout_cregs (tuple[TransversalReadoutCregDecl, ...] | None):
            Check readouts holding one bit per block qubit read, in
            declaration order; each entry names an output-scoped register
            of the variant that ``syndrome_cregs`` does not name, and
            several entries may name one register, agreeing on
            ``block_index`` and ``qubits`` and declaring no check twice.
            No named register carries ``RegisterPurpose.SYNDROME``.
            A measurement writes every bit of each named register.
            No entry carries a ``block_index``.
            ``None`` means the field is absent; an empty tuple declares
            no check readout; sequence input is normalized to a tuple at
            construction.
        source_qasm (str | None): OpenQASM text the loader built the
            variant from, which the variant re-saves byte for byte; set
            only on the variant the loader built, so a copy made with
            ``dataclasses.replace`` carries ``None`` and saves its own
            circuit. Not a constructor argument; never participates in
            equality comparisons.
        basis (MeasurementBasis): Measurement basis, applied uniformly
            to every logical qubit of the block.
        result_creg (ClassicalRegister): Classical register receiving the
            physical outcomes; a key of ``registers`` whose
            declaration carries ``RegisterScope.OUTPUT``. Its size
            equals the measured block's physical-qubit count, checked
            at document registration.
    """
    basis: MeasurementBasis
    result_creg: ClassicalRegister = field(hash=False)

    def __post_init__(self) -> None:
        """Validate the result register binding.

        Runs the shared ``OperationVariant`` register checks, then
        validates ``result_creg``.

        Raises:
            ValueError: If ``result_creg`` is not a key of
                ``registers`` or its declaration does not carry
                ``RegisterScope.OUTPUT`` (rule ``DEST_RESULT_CREG``);
                if its declaration carries a purpose other than
                ``RegisterPurpose.LOGICAL_DATA`` (rule
                ``RESULT_CREG_PURPOSE``); if an inherited
                declaration carries a ``block_index`` (rule
                ``REG_BLOCK_INDEX_NOT_MULTIBLOCK``); if a readout
                declaration carries a ``block_index`` (rule
                ``READOUT_BLOCK_INDEX_FORBIDDEN``); if a dynamic
                declaration other than ``result_creg`` carries a
                logical-readout purpose (rule
                ``REG_READOUT_PURPOSE_RESERVED``); if an entry of
                ``syndrome_cregs`` names ``result_creg`` (rule
                ``READOUT_RESULT_CREG``); or on any violation of the
                shared ``OperationVariant`` checks.
        """
        OperationVariant.__post_init__(self)
        _validate_no_block_index(self.registers)
        _validate_no_readout_block_index(self)
        _validate_output_register(self, self.result_creg, "result_creg")
        _validate_result_creg_purpose(self, self.result_creg, RegisterPurpose.LOGICAL_DATA)
        _validate_readout_purpose_reserved(self, self.result_creg)
        _validate_result_creg_placement(self, self.result_creg, transversal_readout_allowed=True)


@beartype
@dataclass(frozen=True, kw_only=True, slots=True)
class LogicalGateVariant(OperationVariant, _LogicalGateVariantMarker):
    """Logical-gate variant for one gate and operand shape.

    A logical gate acts on logical qubits of one or more code blocks.
    Variants are grouped by gate name and operand shape.

    Attributes:
        name (str): Variant name; the handle other document sections
            use to address the variant.
        circuit (QuantumCircuit): Circuit fragment implementing the
            gate; read-only, like every field of the frozen
            variant: a changed circuit goes into a copy made with
            ``dataclasses.replace``.
        registers (Mapping[QuantumRegister | ClassicalRegister, RegisterDecl]):
            One declaration per register of ``circuit``, keyed by the
            live register object. Block-scoped inherited declarations
            carry the ``block_index`` tying them to an operand block.
            Defaults to an empty mapping.
        fault_tolerant (bool): Whether the variant provides
            fault-tolerance guarantees.
        description (str | None): Human-readable summary of the
            variant.
        references (tuple[Reference, ...]): Citations attached to the
            variant; sequence input is normalized to a tuple at
            construction.
        syndrome_cregs (tuple[SyndromeCregDecl, ...] | None):
            Check readouts holding one bit per check, in declaration
            order; each entry names a distinct output-scoped register of
            the variant, one ``transversal_readout_cregs`` does not name,
            and the source whose checks the register's bits store.
            No named register carries ``RegisterPurpose.TRANSVERSAL_READOUT``.
            A measurement writes every bit of each named register.
            Each entry carries a ``block_index`` equal to one of the
            operands' ``block`` labels.
            ``None`` means the field is absent; an empty tuple declares
            no check readout; sequence input is normalized to a tuple at
            construction.
        transversal_readout_cregs (tuple[TransversalReadoutCregDecl, ...] | None):
            Check readouts holding one bit per block qubit read, in
            declaration order; each entry names an output-scoped register
            of the variant that ``syndrome_cregs`` does not name, and
            several entries may name one register, agreeing on
            ``block_index`` and ``qubits`` and declaring no check twice.
            No named register carries ``RegisterPurpose.SYNDROME``.
            A measurement writes every bit of each named register.
            Each entry carries a ``block_index`` equal to one of the
            operands' ``block`` labels.
            ``None`` means the field is absent; an empty tuple declares
            no check readout; sequence input is normalized to a tuple at
            construction.
        source_qasm (str | None): OpenQASM text the loader built the
            variant from, which the variant re-saves byte for byte; set
            only on the variant the loader built, so a copy made with
            ``dataclasses.replace`` carries ``None`` and saves its own
            circuit. Not a constructor argument; never participates in
            equality comparisons.
        gate (str): Lowercase gate name (e.g. ``"h"``, ``"cx"``). The
            vocabulary is open; names aligned with standard gate names
            aid interoperability.
        operands (tuple[Operand, ...]): Ordered logical-qubit
            arguments; operands sharing a ``block`` value act on the
            same code block. An all-wildcard block covers the block's
            full logical-qubit set, checked at document registration.
            Sequence input is normalized to a tuple at construction.
    """
    gate: str
    operands: Sequence[Operand]

    def __post_init__(self) -> None:
        """Validate operand block patterns and block-index coherence.

        Runs the shared ``OperationVariant`` register checks, then
        validates ``operands`` against the register declarations.

        Raises:
            ValueError: If a code block mixes wildcard and
                concrete operands (rule ``OPERAND_WILDCARD_UNSOUND``);
                if two operands pin the same block and concrete
                ``logical_qubit`` (rule ``OPERAND_DUPLICATE_PIN``); if
                a block-scoped inherited register declaration lacks
                a ``block_index`` (rule ``REG_BLOCK_INDEX_GATE_MAP``)
                or its ``block_index`` matches no operand's ``block``
                value (rule ``GATE_BLOCK_INDEX_CONSISTENCY``); if a
                global-scoped inherited declaration carries a
                ``block_index`` (rule ``REG_BLOCK_INDEX_NOT_MULTIBLOCK``);
                if a readout declaration carries no ``block_index`` (rule
                ``READOUT_BLOCK_INDEX_REQUIRED``) or one matching no
                operand's ``block`` value (rule
                ``READOUT_BLOCK_INDEX_OPERAND``);
                if a dynamic declaration carries a logical-readout
                purpose (rule ``REG_READOUT_PURPOSE_RESERVED``); or on
                any violation of the shared ``OperationVariant`` checks.
        """
        OperationVariant.__post_init__(self)
        object.__setattr__(self, "operands", tuple(self.operands))
        _validate_operand_wildcards(self.operands)
        _validate_operand_pins(self.operands)
        _validate_block_indices(self.registers, self.operands)
        _validate_readout_block_indices(self, self.operands)
        _validate_readout_purpose_reserved(self, None)


@beartype
@dataclass(frozen=True, kw_only=True, slots=True)
class LogicalMeasurementVariant(OperationVariant, _LogicalMeasVariantMarker):
    """Logical-measurement variant for one observable and operand shape.

    Logical measurement measures a Pauli observable over one or more
    logical qubits without destroying the code blocks; the measured
    qubits collapse to an eigenstate of the observable. Variants are
    grouped by observable and operand shape.

    Attributes:
        name (str): Variant name; the handle other document sections
            use to address the variant.
        circuit (QuantumCircuit): Circuit fragment implementing the
            measurement; read-only, like every field of the frozen
            variant: a changed circuit goes into a copy made with
            ``dataclasses.replace``.
        registers (Mapping[QuantumRegister | ClassicalRegister, RegisterDecl]):
            One declaration per register of ``circuit``, keyed by the
            live register object. Block-scoped inherited declarations
            carry the ``block_index`` tying them to an operand block.
            Defaults to an empty mapping.
        fault_tolerant (bool): Whether the variant provides
            fault-tolerance guarantees.
        description (str | None): Human-readable summary of the
            variant.
        references (tuple[Reference, ...]): Citations attached to the
            variant; sequence input is normalized to a tuple at
            construction.
        syndrome_cregs (tuple[SyndromeCregDecl, ...] | None):
            Check readouts holding one bit per check, in declaration
            order; each entry names a distinct output-scoped register of
            the variant, one ``transversal_readout_cregs`` does not name,
            and the source whose checks the register's bits store.
            No named register carries ``RegisterPurpose.TRANSVERSAL_READOUT``.
            A measurement writes every bit of each named register.
            No entry names ``result_creg``.
            Each entry carries a ``block_index`` equal to one of the
            operands' ``block`` labels.
            ``None`` means the field is absent; an empty tuple declares
            no check readout; sequence input is normalized to a tuple at
            construction.
        transversal_readout_cregs (tuple[TransversalReadoutCregDecl, ...] | None):
            Check readouts holding one bit per block qubit read, in
            declaration order; each entry names an output-scoped register
            of the variant that ``syndrome_cregs`` does not name, and
            several entries may name one register, agreeing on
            ``block_index`` and ``qubits`` and declaring no check twice.
            No named register carries ``RegisterPurpose.SYNDROME``.
            A measurement writes every bit of each named register.
            No entry names ``result_creg``.
            Each entry carries a ``block_index`` equal to one of the
            operands' ``block`` labels.
            ``None`` means the field is absent; an empty tuple declares
            no check readout; sequence input is normalized to a tuple at
            construction.
        source_qasm (str | None): OpenQASM text the loader built the
            variant from, which the variant re-saves byte for byte; set
            only on the variant the loader built, so a copy made with
            ``dataclasses.replace`` carries ``None`` and saves its own
            circuit. Not a constructor argument; never participates in
            equality comparisons.
        observable (PauliProductOperator): Measured Pauli observable;
            position ``i`` of its qubit-0-first form is the basis
            measured on operand ``i``.
        operands (tuple[Operand, ...]): Ordered logical-qubit
            arguments; operands sharing a ``block`` value act on the
            same code block. An all-wildcard block covers the block's
            full logical-qubit set, checked at document registration.
            Sequence input is normalized to a tuple at construction.
        result_creg (ClassicalRegister): Classical register receiving the
            measurement outcome; a key of ``registers`` whose
            declaration carries ``RegisterScope.OUTPUT``.
    """
    observable: PauliProductOperator
    operands: Sequence[Operand]
    result_creg: ClassicalRegister = field(hash=False)

    def __post_init__(self) -> None:
        """Validate operand block patterns, block-index coherence, and the result register binding.

        Runs the shared ``OperationVariant`` register checks, then
        validates ``operands`` and ``result_creg`` against the register
        declarations.

        Raises:
            ValueError: If a code block mixes wildcard and
                concrete operands (rule ``OPERAND_WILDCARD_UNSOUND``);
                if two operands pin the same block and concrete
                ``logical_qubit`` (rule ``OPERAND_DUPLICATE_PIN``); if
                a block-scoped inherited register declaration lacks
                a ``block_index`` (rule ``REG_BLOCK_INDEX_GATE_MAP``)
                or its ``block_index`` matches no operand's ``block``
                value (rule ``GATE_BLOCK_INDEX_CONSISTENCY``); if a
                global-scoped inherited declaration carries a
                ``block_index`` (rule ``REG_BLOCK_INDEX_NOT_MULTIBLOCK``);
                if a readout declaration carries no ``block_index`` (rule
                ``READOUT_BLOCK_INDEX_REQUIRED``) or one matching no
                operand's ``block`` value (rule
                ``READOUT_BLOCK_INDEX_OPERAND``);
                if the length of ``observable`` differs from the number
                of operands (rule ``MEAS_OBSERVABLE_LENGTH``); if
                ``result_creg`` is not a key of ``registers`` or its
                declaration does not carry ``RegisterScope.OUTPUT``
                (rule ``MEAS_RESULT_CREG``); if its declaration carries
                a purpose other than
                ``RegisterPurpose.LOGICAL_MEASUREMENT`` (rule
                ``RESULT_CREG_PURPOSE``); if a dynamic declaration
                other than ``result_creg`` carries a logical-readout
                purpose (rule ``REG_READOUT_PURPOSE_RESERVED``); if an
                entry of ``syndrome_cregs`` or of
                ``transversal_readout_cregs`` names ``result_creg`` (rule
                ``READOUT_RESULT_CREG``); or on any violation of the
                shared ``OperationVariant`` checks.
        """
        OperationVariant.__post_init__(self)
        object.__setattr__(self, "operands", tuple(self.operands))
        _validate_operand_wildcards(self.operands)
        _validate_operand_pins(self.operands)
        _validate_block_indices(self.registers, self.operands)
        _validate_readout_block_indices(self, self.operands)
        if len(self.observable) != len(self.operands):
            raise ValueError(
                f"observable has length {len(self.observable)} but the variant carries "
                f"{len(self.operands)} operands"
            )
        _validate_output_register(self, self.result_creg, "result_creg")
        _validate_result_creg_purpose(
            self, self.result_creg, RegisterPurpose.LOGICAL_MEASUREMENT)
        _validate_readout_purpose_reserved(self, self.result_creg)
        _validate_result_creg_placement(self, self.result_creg, transversal_readout_allowed=False)


@beartype
@dataclass(frozen=True, kw_only=True, slots=True)
class SyndromeMeasurementVariant(OperationVariant, _SyndromeMeasVariantMarker):
    """Syndrome-measurement variant writing syndrome bits to output classical registers.

    Syndrome measurement extracts stabilizer syndromes without
    disturbing the logical information. All variants form a single
    group; error-correction-cycle steps compose them into complete
    cycles. A variant declares its check readouts through
    ``syndrome_cregs``, ``transversal_readout_cregs``, or both.

    Attributes:
        name (str): Variant name; the handle other document sections
            use to address the variant.
        circuit (QuantumCircuit): Circuit fragment implementing the
            extraction; read-only, like every field of the frozen
            variant: a changed circuit goes into a copy made with
            ``dataclasses.replace``.
        registers (Mapping[QuantumRegister | ClassicalRegister, RegisterDecl]):
            One declaration per register of ``circuit``, keyed by the
            live register object. Defaults to an empty mapping.
        fault_tolerant (bool): Whether the variant provides
            fault-tolerance guarantees.
        description (str | None): Human-readable summary of the
            variant.
        references (tuple[Reference, ...]): Citations attached to the
            variant; sequence input is normalized to a tuple at
            construction.
        syndrome_cregs (tuple[SyndromeCregDecl, ...] | None):
            Check readouts holding one bit per check, in declaration
            order; each entry names a distinct ``registers`` key, one
            ``transversal_readout_cregs`` does not name, whose
            declaration carries ``RegisterScope.OUTPUT``, and the source
            whose checks the register's bits store.
            No named register carries ``RegisterPurpose.TRANSVERSAL_READOUT``.
            A measurement writes every bit of each named register.
            No entry carries a ``block_index``. Auxiliary outputs
            such as flag bits are not listed here; they are ordinary
            output registers. ``None`` means the field is absent; an
            empty tuple declares no check readout; sequence input is
            normalized to a tuple at construction.
        transversal_readout_cregs (tuple[TransversalReadoutCregDecl, ...] | None):
            Check readouts holding one bit per block qubit read, in
            declaration order; each entry names an output-scoped register
            of the variant that ``syndrome_cregs`` does not name, and
            several entries may name one register, agreeing on
            ``block_index`` and ``qubits`` and declaring no check twice.
            No named register carries ``RegisterPurpose.SYNDROME``.
            A measurement writes every bit of each named register.
            No entry carries a ``block_index``.
            ``None`` means the field is absent; an empty tuple declares
            no check readout; sequence input is normalized to a tuple at
            construction.
        source_qasm (str | None): OpenQASM text the loader built the
            variant from, which the variant re-saves byte for byte; set
            only on the variant the loader built, so a copy made with
            ``dataclasses.replace`` carries ``None`` and saves its own
            circuit. Not a constructor argument; never participates in
            equality comparisons.
    """

    def __post_init__(self) -> None:
        """Validate the register declarations and require a readout field.

        Runs the shared ``OperationVariant`` checks, then rejects a
        ``block_index`` on an inherited or a readout declaration, requires
        ``syndrome_cregs``, ``transversal_readout_cregs``, or both, and
        rejects a logical-readout purpose on a dynamic declaration.

        Raises:
            ValueError: If the variant carries neither
                ``syndrome_cregs`` nor ``transversal_readout_cregs``;
                if a dynamic declaration carries a
                logical-readout purpose (rule
                ``REG_READOUT_PURPOSE_RESERVED``); if an
                inherited declaration carries a ``block_index`` (rule
                ``REG_BLOCK_INDEX_NOT_MULTIBLOCK``); if a readout
                declaration carries a ``block_index`` (rule
                ``READOUT_BLOCK_INDEX_FORBIDDEN``); or on any violation
                of the shared ``OperationVariant`` checks.
        """
        OperationVariant.__post_init__(self)
        _validate_no_block_index(self.registers)
        _validate_no_readout_block_index(self)
        if self.syndrome_cregs is None and self.transversal_readout_cregs is None:
            raise ValueError(
                f"syndrome-measurement variant {self.name!r} declares neither syndrome_cregs "
                "nor transversal_readout_cregs"
            )
        _validate_readout_purpose_reserved(self, None)


def _canonical_operand_signature(
        operands: Sequence[Operand]) -> tuple[tuple[int, int | None], ...]:
    """Return an operand signature with its block labels ranked by first appearance.

    Signatures address the same calls exactly when the partitions their
    block labels induce agree; the label values themselves carry no
    meaning, so two signatures differing only by a block-label renaming
    canonicalize alike. Operand roles take no part.

    Args:
        operands (Sequence[Operand]): Operands of the signature, in
            declaration order.

    Returns:
        tuple[tuple[int, int | None], ...]: One ``(block rank,
        logical_qubit)`` pair per operand, in declaration order.
    """
    ranks: dict[int, int] = {}
    return tuple(
        (ranks.setdefault(operand.block, len(ranks)), operand.logical_qubit)
        for operand in operands
    )


def _group_for_signature[V](
        by_signature: Mapping[tuple[Operand, ...], VariantGroup[V]] | None,
        operands: Sequence[Operand]) -> VariantGroup[V] | None:
    """Return the group whose signature matches ``operands`` up to block-label renaming.

    Args:
        by_signature (Mapping[tuple[Operand, ...], VariantGroup[V]] | None):
            The signature groups of one logical address, or ``None``
            when the address carries none.
        operands (Sequence[Operand]): The operand signature to match.

    Returns:
        VariantGroup[V] | None: The matching group, or ``None`` when no
        signature matches.
    """
    if by_signature is None:
        return None
    wanted = _canonical_operand_signature(operands)
    for signature, group in by_signature.items():
        if _canonical_operand_signature(signature) == wanted:
            return group
    return None


def _serialized_key(key: object) -> str:
    """Return the document key a grouping key or logical address is stored under.

    Args:
        key (object): Grouping key or logical address of an operation
            set.

    Returns:
        str: The serialized key.
    """
    if isinstance(key, PauliProductOperator):
        return key.big_endian
    if isinstance(key, Enum):
        return key.value
    return str(key)


def _operand_to_dict(operand: Operand) -> dict[str, Any]:
    """Return one operand of a logical-addressing signature as its serialized entry.

    Args:
        operand (Operand): The operand to serialize.

    Returns:
        dict[str, Any]: The operand entry.
    """
    entry: dict[str, Any] = {"block": operand.block, "logical_qubit": operand.logical_qubit}
    if operand.role is not None:
        entry["role"] = operand.role
    return entry


def _register_decl_to_dict(decl: RegisterDecl) -> dict[str, Any]:
    """Return one register declaration of a variant as its serialized entry.

    Args:
        decl (RegisterDecl): The declaration to serialize.

    Returns:
        dict[str, Any]: The register entry.
    """
    entry: dict[str, Any] = {"scope": decl.scope.value}
    if isinstance(decl, InheritedRegisterDecl):
        if decl.block_index is not None:
            entry["block_index"] = decl.block_index
        entry["ref"] = decl.target.name
        return entry
    if isinstance(decl, DynamicRegisterDecl):
        entry["size"] = decl.size
        if decl.purpose is not None:
            entry["purpose"] = decl.purpose.value
        if decl.purpose_description is not None:
            entry["purpose_description"] = decl.purpose_description
    return entry


def _syndrome_creg_to_dict(decl: SyndromeCregDecl) -> dict[str, Any]:
    """Return one syndrome-register declaration as its serialized entry.

    Args:
        decl (SyndromeCregDecl): The declaration to serialize.

    Returns:
        dict[str, Any]: The syndrome-register entry.
    """
    entry: dict[str, Any] = {"name": decl.name, "source": decl.source.value}
    if decl.indices is not None:
        entry["indices"] = list(decl.indices)
    if decl.block_index is not None:
        entry["block_index"] = decl.block_index
    if decl.frame is not None:
        entry["frame"] = decl.frame.value
    return entry


def _transversal_readout_creg_to_dict(decl: TransversalReadoutCregDecl) -> dict[str, Any]:
    """Return one transversal-readout declaration as its serialized entry.

    Args:
        decl (TransversalReadoutCregDecl): The declaration to serialize.

    Returns:
        dict[str, Any]: The transversal-readout entry.
    """
    entry: dict[str, Any] = {"name": decl.name, "source": decl.source.value}
    if decl.indices is not None:
        entry["indices"] = list(decl.indices)
    if decl.qubits is not None:
        entry["qubits"] = list(decl.qubits)
    if decl.block_index is not None:
        entry["block_index"] = decl.block_index
    if decl.frame is not None:
        entry["frame"] = decl.frame.value
    return entry


def _retain_source_qasm(variant: OperationVariant, text: str) -> None:
    """Record the OpenQASM text a loaded variant was built from.

    Args:
        variant (OperationVariant): The variant the loader built.
        text (str): The stored circuit text the variant's circuit was
            parsed from.
    """
    # object.__setattr__ bypasses the frozen-dataclass guard.
    object.__setattr__(variant, "source_qasm", text)


def _variant_to_dict(variant: OperationVariant) -> dict[str, Any]:
    """Return one operation variant as its serialized body.

    A variant carrying the text it was loaded from re-emits that text;
    an authored variant's circuit is exported to OpenQASM 3.

    Args:
        variant (OperationVariant): The variant to serialize.

    Returns:
        dict[str, Any]: The variant body, ready to sit under the
        variant's name in its group's ``variants`` map.
    """
    body: dict[str, Any] = {}
    if variant.description is not None:
        body["description"] = variant.description
    body["fault_tolerant"] = variant.fault_tolerant
    if variant.references:
        body["references"] = [reference.key for reference in variant.references]
    if variant.syndrome_cregs is not None:
        body["syndrome_cregs"] = [_syndrome_creg_to_dict(decl) for decl in variant.syndrome_cregs]
    if variant.transversal_readout_cregs is not None:
        body["transversal_readout_cregs"] = [
            _transversal_readout_creg_to_dict(decl) for decl in variant.transversal_readout_cregs
        ]
    qregs = {
        register.name: _register_decl_to_dict(decl)
        for register, decl in variant.registers.items()
        if isinstance(register, QuantumRegister)
    }
    cregs = {
        register.name: _register_decl_to_dict(decl)
        for register, decl in variant.registers.items()
        if isinstance(register, ClassicalRegister)
    }
    if qregs:
        body["qregs"] = qregs
    if cregs:
        body["cregs"] = cregs
    if isinstance(variant, (DataMeasurementVariant, LogicalMeasurementVariant)):
        body["result_creg"] = variant.result_creg.name
    body["qasm"] = (
        variant.source_qasm if variant.source_qasm is not None
        else qasm3.dumps(variant.circuit).rstrip("\n")
    )
    return body


def _group_to_dict[V](group: VariantGroup[V]) -> dict[str, Any]:
    """Return one variant group as its serialized default/variants container.

    Args:
        group (VariantGroup[V]): The group to serialize.

    Returns:
        dict[str, Any]: The group container.
    """
    return {
        "default": group.default.name,
        "variants": {name: _variant_to_dict(variant) for name, variant in group.variants.items()},
    }


@beartype
@dataclass(frozen=True, slots=True)
class VariantGroup[V](Mapping[str, V]):
    """Frozen read view of one variant group.

    A group holds the named variants registered for one grouping key
    (target state, measurement basis, gate or observable with operand
    shape, or the single syndrome-measurement group) plus the group's
    default. The view is a mapping from variant name to variant:
    ``group["ft"]`` looks up a variant, iteration yields names in
    insertion order, ``len`` counts variants.

    Attributes:
        variants (Mapping[str, V]): Variants keyed by name, in
            registration (insertion) order; frozen into a read-only
            ``MappingProxyType`` view at construction.
        default (V): The variant selected when no explicit choice is
            made.
    """
    variants: Mapping[str, V]
    default: V

    # Contains a mapping field: unhashable by value. Set explicitly so the
    # generated __hash__ does not shadow that with a call-time TypeError.
    __hash__ = None

    def __post_init__(self) -> None:
        """Freeze ``variants`` into a read-only view."""
        # object.__setattr__ bypasses the frozen-dataclass guard.
        object.__setattr__(self, "variants", MappingProxyType(dict(self.variants)))

    def __getitem__(self, name: str) -> V:
        """Return the variant registered under ``name``.

        Args:
            name (str): Variant name to look up.

        Returns:
            V: The variant stored under ``name``.

        Raises:
            KeyError: If ``name`` is not a variant of the group.
        """
        return self.variants[name]

    def __iter__(self) -> Iterator[str]:
        """Iterate over the variant names in insertion order.

        Yields:
            str: One variant name per registered variant.
        """
        return iter(self.variants)

    def __len__(self) -> int:
        """Return the number of variants in the group.

        Returns:
            int: The variant count.
        """
        return len(self.variants)


class OperationSet(Protocol):
    """Structural protocol shared by the per-type operation-set containers.

    Every operation set holds the variants of one operation type,
    presents them as a mapping, carries the key it registers under in a
    document's ``operations`` mapping, and serializes itself.

    Attributes:
        operations_key (ClassVar[str]): The key this set occupies in a
            document's ``operations`` mapping.
    """

    operations_key: ClassVar[str]

    def __getitem__(self, key: Any) -> Any:
        """Return the entry stored under ``key``.

        Args:
            key (Any): The key to look up.

        Returns:
            Any: The entry stored under ``key``.
        """
        ...

    def __iter__(self) -> Iterator[Any]:
        """Iterate over the set's keys.

        Yields:
            Any: One key per entry.
        """
        ...

    def __len__(self) -> int:
        """Return the number of entries.

        Returns:
            int: The entry count.
        """
        ...

    def to_dict(self) -> dict[str, Any]:
        """Return the operation set as its serialized container.

        Returns:
            dict[str, Any]: The set's operation container, ready to
            embed under its ``operations_key`` in a document dict.
        """
        ...


@beartype
@dataclass(frozen=True, slots=True)
class _KeyedOperationSet[K, V](Mapping[K, VariantGroup[V]]):
    """Frozen read view of an operation type keyed by one grouping key.

    A keyed set maps each grouping key to that key's variant group:
    subscription looks up a group, iteration yields keys in
    registration order, ``len`` counts keys. Concrete subclasses fix
    the key and variant types and carry their own ``operations_key``.

    Attributes:
        entries (Mapping[K, VariantGroup[V]]): Variant groups keyed by
            grouping key, in registration order; a read-only view.
    """
    entries: Mapping[K, VariantGroup[V]]

    # Contains a mapping field: unhashable by value. Set explicitly so the
    # generated __hash__ does not shadow that with a call-time TypeError.
    __hash__ = None

    def __post_init__(self) -> None:
        """Freeze ``entries`` into a read-only view."""
        # object.__setattr__ bypasses the frozen-dataclass guard.
        object.__setattr__(self, "entries", MappingProxyType(dict(self.entries)))

    def __getitem__(self, key: K) -> VariantGroup[V]:
        """Return the variant group registered under ``key``.

        Args:
            key (K): Grouping key to look up.

        Returns:
            VariantGroup[V]: The variant group stored under ``key``.

        Raises:
            KeyError: If ``key`` is not a key of the set.
        """
        return self.entries[key]

    def __iter__(self) -> Iterator[K]:
        """Iterate over the grouping keys in registration order.

        Yields:
            K: One grouping key per registered group.
        """
        return iter(self.entries)

    def __len__(self) -> int:
        """Return the number of grouping keys in the set.

        Returns:
            int: The grouping-key count.
        """
        return len(self.entries)

    # No method-level @beartype: it resolves the class type parameter K as an
    # unimportable forward reference at call time; the class decorator covers it.
    def default_for(self, key: K) -> V | None:
        """Return the default variant of the group registered under ``key``.

        Args:
            key (K): Grouping key whose group default to return.

        Returns:
            V | None: The group's default variant, or ``None`` when
            ``key`` is not a key of the set.
        """
        group = self.entries.get(key)
        return None if group is None else group.default

    def to_dict(self) -> dict[str, Any]:
        """Return the operation set as its serialized container.

        Returns:
            dict[str, Any]: The keyed operation container, ready to
            embed under the set's ``operations_key`` in a document dict.
        """
        return {
            _serialized_key(key): _group_to_dict(group)
            for key, group in self.entries.items()
        }


@beartype
@dataclass(frozen=True, slots=True)
class _LogicalAddressingSet[A, V](Mapping[A, Mapping[tuple[Operand, ...], VariantGroup[V]]]):
    """Frozen read view of an operation type addressed by a logical target.

    A logical-addressing set maps each address to a by-signature inner
    mapping from canonical operand signature to variant group:
    subscription looks up an address's by-signature mapping, iteration
    yields addresses in registration order, ``len`` counts addresses.
    Concrete subclasses fix the address and variant types, carry their
    own ``operations_key``, and add a ``find`` resolving an address and
    operand signature to a single variant.

    Attributes:
        entries (Mapping[A, Mapping[tuple[Operand, ...], VariantGroup[V]]]):
            Variant groups keyed first by address, then by canonical
            operand signature, in registration order; a read-only view.
    """
    entries: Mapping[A, Mapping[tuple[Operand, ...], VariantGroup[V]]]

    # Contains a mapping field: unhashable by value. Set explicitly so the
    # generated __hash__ does not shadow that with a call-time TypeError.
    __hash__ = None

    def __post_init__(self) -> None:
        """Freeze ``entries`` and each by-signature mapping into read-only views."""
        # object.__setattr__ bypasses the frozen-dataclass guard.
        object.__setattr__(self, "entries", MappingProxyType({
            address: MappingProxyType(dict(by_signature))
            for address, by_signature in self.entries.items()
        }))

    def __getitem__(self, address: A) -> Mapping[tuple[Operand, ...], VariantGroup[V]]:
        """Return the by-signature mapping registered under ``address``.

        Args:
            address (A): Logical target to look up.

        Returns:
            Mapping[tuple[Operand, ...], VariantGroup[V]]: The
            operand-signature groups registered under ``address``.

        Raises:
            KeyError: If ``address`` is not an address of the set.
        """
        return self.entries[address]

    def __iter__(self) -> Iterator[A]:
        """Iterate over the addresses in registration order.

        Yields:
            A: One address per registered logical target.
        """
        return iter(self.entries)

    def __len__(self) -> int:
        """Return the number of addresses in the set.

        Returns:
            int: The address count.
        """
        return len(self.entries)

    def to_dict(self) -> dict[str, Any]:
        """Return the operation set as its serialized container.

        Returns:
            dict[str, Any]: The logical-addressing operation container,
            ready to embed under the set's ``operations_key`` in a
            document dict.
        """
        return {
            _serialized_key(address): [
                {"operands": [_operand_to_dict(operand) for operand in signature],
                 **_group_to_dict(group)}
                for signature, group in by_signature.items()
            ]
            for address, by_signature in self.entries.items()
        }


class StatePreparationSet(_KeyedOperationSet[str, StatePreparationVariant]):
    """State-preparation variants grouped by target logical state.

    Holds :class:`StatePreparationVariant` groups keyed by target
    logical state; registered under the ``operations_key``
    ``"state_preparation"``.
    """
    operations_key: ClassVar[str] = "state_preparation"
    __slots__ = ()


class ResetSet(_KeyedOperationSet[str, ResetVariant]):
    """Reset variants grouped by target logical state.

    Holds :class:`ResetVariant` groups keyed by target logical state;
    registered under the ``operations_key`` ``"reset"``.
    """
    operations_key: ClassVar[str] = "reset"
    __slots__ = ()


class DataMeasurementSet(_KeyedOperationSet[MeasurementBasis, DataMeasurementVariant]):
    """Data-measurement variants grouped by measurement basis.

    Holds :class:`DataMeasurementVariant` groups keyed by
    :class:`MeasurementBasis`; registered under the ``operations_key``
    ``"data_measurement"``.
    """
    operations_key: ClassVar[str] = "data_measurement"
    __slots__ = ()


class LogicalGateSet(_LogicalAddressingSet[str, LogicalGateVariant]):
    """Logical-gate variants addressed by gate name and operand signature.

    Holds :class:`LogicalGateVariant` groups keyed by gate name, then by
    canonical operand signature; registered under the ``operations_key``
    ``"logical_gates"``.
    """
    operations_key: ClassVar[str] = "logical_gates"
    __slots__ = ()

    @beartype
    def find(self, gate: str, operands: tuple[Operand, ...]) -> LogicalGateVariant | None:
        """Return the logical-gate variant registered for a signature, or ``None``.

        Resolves gate ``gate`` and the operand signature ``operands`` to
        the default variant of the matching group, matching the
        signature up to block-label renaming.

        Args:
            gate (str): The logical gate name.
            operands (tuple[Operand, ...]): The operand signature to
                look up.

        Returns:
            LogicalGateVariant | None: The matching group's default
            variant, or ``None`` when no group matches.
        """
        group = _group_for_signature(self.entries.get(gate), operands)
        return None if group is None else group.default


class LogicalMeasurementSet(_LogicalAddressingSet[PauliProductOperator, LogicalMeasurementVariant]):
    """Logical-measurement variants addressed by observable and operand signature.

    Holds :class:`LogicalMeasurementVariant` groups keyed by
    :class:`~qecx.PauliProductOperator` observable, then by canonical operand
    signature; registered under the ``operations_key``
    ``"logical_measurement"``.
    """
    operations_key: ClassVar[str] = "logical_measurement"
    __slots__ = ()

    @beartype
    def find(
            self, observable: PauliProductOperator,
            operands: tuple[Operand, ...]) -> LogicalMeasurementVariant | None:
        """Return the logical-measurement variant registered for a signature, or ``None``.

        Resolves the observable ``observable`` and the operand signature
        ``operands`` to the default variant of the matching group,
        matching the signature up to block-label renaming.

        Args:
            observable (PauliProductOperator): The measured observable.
            operands (tuple[Operand, ...]): The operand signature to
                look up.

        Returns:
            LogicalMeasurementVariant | None: The matching group's
            default variant, or ``None`` when no group matches.
        """
        group = _group_for_signature(self.entries.get(observable), operands)
        return None if group is None else group.default


class SyndromeMeasurementSet(VariantGroup[SyndromeMeasurementVariant]):
    """The single group of syndrome-measurement variants.

    Holds every :class:`SyndromeMeasurementVariant` in one flat group
    with the variant-group mapping surface (name lookup, iteration over
    names, ``default``); registered under the
    ``operations_key`` ``"syndrome_measurement"``.
    """
    operations_key: ClassVar[str] = "syndrome_measurement"
    __slots__ = ()

    def to_dict(self) -> dict[str, Any]:
        """Return the operation set as its serialized container.

        Returns:
            dict[str, Any]: The flat operation container, ready to embed
            under the set's ``operations_key`` in a document dict.
        """
        return {} if not self.variants else _group_to_dict(self)
