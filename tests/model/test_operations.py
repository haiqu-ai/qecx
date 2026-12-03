"""Construction, equality-surface, and engine-agreement contracts for operation variants."""
from __future__ import annotations

import copy
import dataclasses
from collections.abc import Callable, Sequence
from typing import Any

import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import Clbit, IfElseOp, Qubit
from qiskit.circuit.classical import expr

from qecx.model import (
    CheckFrame,
    DataMeasurementVariant,
    DynamicRegisterDecl,
    InheritedRegisterDecl,
    LogicalGateVariant,
    LogicalMeasurementVariant,
    MeasurementBasis,
    Operand,
    OperationVariant,
    PauliProductOperator,
    RegisterPurpose,
    RegisterScope,
    RegisterTemplateEntry,
    ResetVariant,
    StatePreparationVariant,
    SyndromeCregDecl,
    SyndromeMeasurementVariant,
    SyndromeSource,
    TransversalReadoutCregDecl,
)
from qecx.model.operations import _retain_source_qasm

from ..conftest import readouts_variant
from .conftest import (
    assert_construction_engine_agreement,
    data_block_decl,
    data_measurement_scaffold,
    global_ancilla_decl,
    prep_scaffold,
    syndrome_scaffold,
)

# Engine rule ids shared with the dict-engine agreement pairs.
_STATE_KEY_VALUE = "STATE_KEY_VALUE"
_DEST_RESULT_CREG = "DEST_RESULT_CREG"
_MEAS_OBSERVABLE_LENGTH = "MEAS_OBSERVABLE_LENGTH"
_MEAS_RESULT_CREG = "MEAS_RESULT_CREG"
_OPERAND_WILDCARD_UNSOUND = "OPERAND_WILDCARD_UNSOUND"
_OPERAND_DUPLICATE_PIN = "OPERAND_DUPLICATE_PIN"
_SYN_CREG_NAME = "SYN_CREG_NAME"
_TRO_CREG_NAME = "TRO_CREG_NAME"
_SYN_CREG_UNIQUE = "SYN_CREG_UNIQUE"
_READOUT_ONE_FIELD = "READOUT_ONE_FIELD"
_READOUT_PURPOSE_CROSSED = "READOUT_PURPOSE_CROSSED"
_READOUT_RESULT_CREG = "READOUT_RESULT_CREG"
_READOUT_BITS_MEASURED = "READOUT_BITS_MEASURED"
_TRO_CHECK_UNIQUE = "TRO_CHECK_UNIQUE"
_TRO_SHARED_REGISTER = "TRO_SHARED_REGISTER"
_READOUT_BLOCK_INDEX_REQUIRED = "READOUT_BLOCK_INDEX_REQUIRED"
_READOUT_BLOCK_INDEX_FORBIDDEN = "READOUT_BLOCK_INDEX_FORBIDDEN"
_READOUT_BLOCK_INDEX_OPERAND = "READOUT_BLOCK_INDEX_OPERAND"
_READOUT_FRAME_REQUIRED = "READOUT_FRAME_REQUIRED"
_QASM_REGISTER_NAME_UNDECLARED = "QASM_REGISTER_NAME_UNDECLARED"
_QASM_REGISTER_NAME_UNUSED = "QASM_REGISTER_NAME_UNUSED"
_QASM_REGISTER_SIZE = "QASM_REGISTER_SIZE"
_QASM_BOUNDARY_BARRIER = "QASM_BOUNDARY_BARRIER"
_REG_BLOCK_INDEX_GATE_MAP = "REG_BLOCK_INDEX_GATE_MAP"
_QASM_LOOSE_BIT = "QASM_LOOSE_BIT"
_QASM_CONDITION_PROFILE = "QASM_CONDITION_PROFILE"
_QASM_HELPER_RESET = "QASM_HELPER_RESET"
_REG_DYNAMIC_SYNDROME_SCOPE = "REG_DYNAMIC_SYNDROME_SCOPE"
_REG_DYNAMIC_TRANSVERSAL_READOUT_SCOPE = "REG_DYNAMIC_TRANSVERSAL_READOUT_SCOPE"
_REG_READOUT_PURPOSE_RESERVED = "REG_READOUT_PURPOSE_RESERVED"
_REG_BLOCK_INDEX_NOT_MULTIBLOCK = "REG_BLOCK_INDEX_NOT_MULTIBLOCK"
_RESULT_CREG_PURPOSE = "RESULT_CREG_PURPOSE"
_GATE_BLOCK_INDEX_CONSISTENCY = "GATE_BLOCK_INDEX_CONSISTENCY"

# The six concrete variant kinds plus their shared base.
_VARIANT_CLASSES = [
    OperationVariant,
    StatePreparationVariant,
    ResetVariant,
    DataMeasurementVariant,
    LogicalGateVariant,
    LogicalMeasurementVariant,
    SyndromeMeasurementVariant,
]


def _two_block_data_decl(name: str, block_index: int | None) -> InheritedRegisterDecl:
    """One block-scoped inherited data-register declaration for a two-block operation."""
    return InheritedRegisterDecl(
        scope=RegisterScope.BLOCK,
        target=RegisterTemplateEntry(name, 1, RegisterPurpose.LOGICAL_DATA),
        block_index=block_index)


def _two_block_gate_parts(*, ctrl_block_index: int | None) -> tuple[QuantumCircuit, dict]:
    """Transversal-CX circuit and register map across two blocks (shapes cite steane_7_1_3.qecx's cx)."""
    ctrl = QuantumRegister(1, "q_data_ctrl")
    tgt = QuantumRegister(1, "q_data_tgt")
    circuit = QuantumCircuit(ctrl, tgt)
    circuit.cx(ctrl[0], tgt[0])
    registers = {
        ctrl: _two_block_data_decl("q_data_ctrl", ctrl_block_index),
        tgt: _two_block_data_decl("q_data_tgt", 1),
    }
    return circuit, registers


def _two_block_meas_parts(
        *, ctrl_block_index: int | None) -> tuple[QuantumCircuit, dict, ClassicalRegister]:
    """Two-block ZZ measurement circuit, register map, and result register (cites steane_7_1_3.qecx)."""
    ctrl = QuantumRegister(1, "q_data_a")
    tgt = QuantumRegister(1, "q_data_b")
    creg = ClassicalRegister(2, "c_meas")
    circuit = QuantumCircuit(ctrl, tgt, creg)
    circuit.measure(ctrl[0], creg[0])
    circuit.measure(tgt[0], creg[1])
    registers = {
        ctrl: _two_block_data_decl("q_data_a", ctrl_block_index),
        tgt: _two_block_data_decl("q_data_b", 1),
        creg: DynamicRegisterDecl(scope=RegisterScope.OUTPUT, size=2),
    }
    return circuit, registers, creg


# Serialized two-block ZZ logical measurement mirroring the typed helpers above.
_TWO_BLOCK_LM_VARIANT = {
    "fault_tolerant": False,
    "qasm": ('OPENQASM 3.0;\ninclude "stdgates.inc";\n'
             "qubit[7] q_data_a;\nqubit[7] q_data_b;\nbit[2] c_meas;\n"
             "c_meas[0] = measure q_data_a[0];\nc_meas[1] = measure q_data_b[0];"),
    "qregs": {
        "q_data_a": {"scope": "block", "block_index": 0, "ref": "data_qreg"},
        "q_data_b": {"scope": "block", "block_index": 1, "ref": "data_qreg"},
    },
    "cregs": {"c_meas": {"scope": "output", "size": 2}},
    "result_creg": "c_meas",
}


def _inject_two_block_logical_measurement(qreg_mutation):
    """Return a mutate() injecting a two-block ZZ logical measurement after ``qreg_mutation``."""
    def mutate(d: dict) -> None:
        variant = copy.deepcopy(_TWO_BLOCK_LM_VARIANT)
        qreg_mutation(variant["qregs"])
        d["operations"]["logical_measurement"] = {"ZZ": [{
            "operands": [{"block": 0, "logical_qubit": None},
                         {"block": 1, "logical_qubit": None}],
            "default": "v", "variants": {"v": variant}}]}
    return mutate


# ---------------------------------------------------------------------------
# MeasurementBasis (string form)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("member", list(MeasurementBasis), ids=lambda member: member.name)
def test_measurement_basis_prints_as_its_value(member: MeasurementBasis) -> None:
    """``str()`` and f-string formatting of a basis give its value."""
    assert str(member) == member.value
    assert f"{member}" == member.value


# ---------------------------------------------------------------------------
# Operand
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"block": -1, "logical_qubit": 0}, id="block_negative"),
        pytest.param({"block": 0, "logical_qubit": -1}, id="logical_qubit_negative"),
    ],
)
def test_operand_rejects_negative_index(kwargs: dict) -> None:
    """A negative ``block`` or ``logical_qubit`` is rejected with ``ValueError``."""
    with pytest.raises(ValueError):
        Operand(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"block": 0, "logical_qubit": 0}, id="concrete"),
        pytest.param({"block": 0, "logical_qubit": None}, id="wildcard"),
        pytest.param({"block": 1, "logical_qubit": 3, "role": "control"}, id="with_role"),
    ],
)
def test_operand_accepts_valid_index(kwargs: dict) -> None:
    """Non-negative indices (concrete or wildcard) construct an ``Operand``."""
    assert isinstance(Operand(**kwargs), Operand)


def test_operand_role_ignored_by_equality_and_hash() -> None:
    """Operands differing only in ``role`` are equal, hash alike, and de-duplicate in a set."""
    control = Operand(block=0, logical_qubit=0, role="control")
    target = Operand(block=0, logical_qubit=0, role="target")
    assert control == target
    assert hash(control) == hash(target)
    assert len({control, target}) == 1


# ---------------------------------------------------------------------------
# OperationVariant (shared base register / boundary checks)
# ---------------------------------------------------------------------------


def test_operation_variant_rejects_undeclared_register(steane_qecx_dict: dict) -> None:
    """A circuit register absent from ``registers`` is rejected, agreeing with QASM_REGISTER_NAME_UNDECLARED."""
    def build_bad() -> OperationVariant:
        qreg = QuantumRegister(1, "q_data")
        q_extra = QuantumRegister(1, "q_extra")
        circuit = QuantumCircuit(qreg, q_extra)
        circuit.reset(0)
        return OperationVariant(
            name="v", circuit=circuit,
            registers={qreg: data_block_decl(size=1)}, fault_tolerant=False)

    def mutate(d: dict) -> None:
        v = d["operations"]["state_preparation"]["0"]["variants"]["non_ft"]
        v["qasm"] = v["qasm"].replace(
            "qubit[7] q_data;", "qubit[7] q_data;\nqubit[1] q_extra;", 1)

    assert_construction_engine_agreement(
        build_bad, steane_qecx_dict, mutate, _QASM_REGISTER_NAME_UNDECLARED)


def test_operation_variant_rejects_boundary_barrier(steane_qecx_dict: dict) -> None:
    """A trailing barrier is rejected, agreeing with QASM_BOUNDARY_BARRIER."""
    def build_bad() -> OperationVariant:
        circuit, registers = prep_scaffold(1)
        circuit.barrier()
        return OperationVariant(
            name="v", circuit=circuit, registers=registers, fault_tolerant=False)

    def mutate(d: dict) -> None:
        dm = d["operations"]["data_measurement"]["Z"]["variants"]["direct"]
        dm["qasm"] = dm["qasm"] + "\nbarrier q_data;"

    assert_construction_engine_agreement(
        build_bad, steane_qecx_dict, mutate, _QASM_BOUNDARY_BARRIER)


def test_operation_variant_rejects_a_barrier_closing_a_branch_body(steane_qecx_dict: dict) -> None:
    """A barrier closing the branch of a trailing if-else is rejected, agreeing with QASM_BOUNDARY_BARRIER."""
    def build_bad() -> OperationVariant:
        circuit, registers = prep_scaffold(1)
        creg = ClassicalRegister(1, "c_flag")
        circuit.add_register(creg)
        registers[creg] = DynamicRegisterDecl(scope=RegisterScope.SCRATCH, size=1)
        with circuit.if_test((creg[0], True)):
            circuit.x(0)
            circuit.barrier(0)
        return OperationVariant(
            name="v", circuit=circuit, registers=registers, fault_tolerant=False)

    def mutate(d: dict) -> None:
        v = d["operations"]["state_preparation"]["0"]["variants"]["non_ft"]
        v["cregs"] = {"c_flag": {"scope": "scratch", "size": 1}}
        v["qasm"] = v["qasm"].replace(
            "qubit[7] q_data;", "qubit[7] q_data;\nbit[1] c_flag;", 1
        ) + ("\nif (c_flag[0] == true) {\n"
             "  x q_data[0];\n"
             "  barrier q_data;\n"
             "}")

    assert_construction_engine_agreement(
        build_bad, steane_qecx_dict, mutate, _QASM_BOUNDARY_BARRIER)


def test_operation_variant_rejects_loose_bit(steane_qecx_dict: dict) -> None:
    """A qubit outside every register is rejected, agreeing with QASM_LOOSE_BIT."""
    def build_bad() -> OperationVariant:
        qreg = QuantumRegister(1, "q_data")
        circuit = QuantumCircuit(qreg)
        circuit.add_bits([Qubit()])
        circuit.reset(0)
        return OperationVariant(
            name="v", circuit=circuit,
            registers={qreg: data_block_decl(size=1)}, fault_tolerant=False)

    def mutate(d: dict) -> None:
        v = d["operations"]["state_preparation"]["0"]["variants"]["non_ft"]
        v["qasm"] = v["qasm"].replace(
            "qubit[7] q_data;", "qubit[7] q_data;\nqubit q;", 1)

    assert_construction_engine_agreement(
        build_bad, steane_qecx_dict, mutate, _QASM_LOOSE_BIT)


def test_operation_variant_rejects_loop_control_flow(steane_qecx_dict: dict) -> None:
    """A ``while`` loop is rejected, agreeing with QASM_CONDITION_PROFILE."""
    def build_bad() -> OperationVariant:
        circuit, creg, registers = data_measurement_scaffold(1)
        with circuit.while_loop((creg[0], True)):
            circuit.x(0)
        return OperationVariant(
            name="v", circuit=circuit, registers=registers, fault_tolerant=False)

    def mutate(d: dict) -> None:
        dm = d["operations"]["data_measurement"]["Z"]["variants"]["direct"]
        dm["qasm"] = dm["qasm"] + "\nwhile (c_data_meas[0]) { x q_data[0]; }"

    assert_construction_engine_agreement(
        build_bad, steane_qecx_dict, mutate, _QASM_CONDITION_PROFILE)


def test_operation_variant_constructs_from_valid_scaffold() -> None:
    """A register-matched, barrier-free body constructs an ``OperationVariant``."""
    circuit, registers = prep_scaffold(1)
    variant = OperationVariant(
        name="v", circuit=circuit, registers=registers, fault_tolerant=False)
    assert (variant.name, variant.fault_tolerant) == ("v", False)


def test_operation_variant_constructs_with_nested_conditionals() -> None:
    """Nested in-profile conditionals on bits of the declared classical register construct."""
    qreg = QuantumRegister(1, "q_data")
    creg = ClassicalRegister(2, "c_flag")
    circuit = QuantumCircuit(qreg, creg)
    with circuit.if_test((creg[0], True)):
        with circuit.if_test((creg[1], True)):
            circuit.x(0)

    variant = OperationVariant(
        name="v", circuit=circuit,
        registers={qreg: data_block_decl(size=1),
                   creg: DynamicRegisterDecl(scope=RegisterScope.SCRATCH, size=2)},
        fault_tolerant=False)

    outer = variant.circuit.data[0].operation
    assert (outer.name, outer.blocks[0].data[0].operation.name) == ("if_else", "if_else")


@pytest.mark.parametrize("cls", _VARIANT_CLASSES, ids=lambda c: c.__name__)
def test_variant_source_qasm_excluded_from_equality_surface(cls: type) -> None:
    """``source_qasm`` is the only non-comparing field of every variant kind (compare=False)."""
    non_comparing = {f.name for f in dataclasses.fields(cls) if not f.compare}
    assert non_comparing == {"source_qasm"}


def test_variant_source_qasm_ignored_by_equality_and_hash() -> None:
    """Two variants differing only in ``source_qasm`` compare equal and hash alike."""
    circuit, registers = prep_scaffold(1)
    a = OperationVariant(
        name="v", circuit=circuit, registers=registers, fault_tolerant=False)
    b = OperationVariant(
        name="v", circuit=circuit, registers=registers, fault_tolerant=False)
    _retain_source_qasm(a, "OPENQASM 3.0; // loaded from A")
    _retain_source_qasm(b, "OPENQASM 3.0; // loaded from B")
    assert a == b
    assert hash(a) == hash(b)


def test_operation_variant_rejects_unused_register(steane_qecx_dict: dict) -> None:
    """A register declared in ``registers`` but absent from the circuit is rejected, agreeing with QASM_REGISTER_NAME_UNUSED."""
    def build_bad() -> OperationVariant:
        qreg = QuantumRegister(1, "q_data")
        orphan = QuantumRegister(1, "q_orphan")
        circuit = QuantumCircuit(qreg)  # orphan is declared but never used
        circuit.reset(0)
        registers = {
            qreg: data_block_decl(size=1),
            orphan: DynamicRegisterDecl(scope=RegisterScope.SCRATCH, size=1),
        }
        return OperationVariant(
            name="v", circuit=circuit, registers=registers, fault_tolerant=False)

    def mutate(d: dict) -> None:
        v = d["operations"]["state_preparation"]["0"]["variants"]["non_ft"]
        v["qregs"]["q_orphan"] = {"scope": "scratch", "size": 2}

    assert_construction_engine_agreement(
        build_bad, steane_qecx_dict, mutate, _QASM_REGISTER_NAME_UNUSED)


def test_operation_variant_rejects_register_size_mismatch(steane_qecx_dict: dict) -> None:
    """A declaration whose size differs from its key register's width is rejected, agreeing with QASM_REGISTER_SIZE."""
    def build_bad() -> OperationVariant:
        qreg = QuantumRegister(2, "q_data")
        circuit = QuantumCircuit(qreg)
        circuit.reset(0)
        circuit.reset(1)
        # Inherited target of width 3 against a 2-qubit key register.
        registers = {qreg: InheritedRegisterDecl(
            scope=RegisterScope.BLOCK,
            target=RegisterTemplateEntry("q_data", 3, RegisterPurpose.LOGICAL_DATA),
            block_index=0)}
        return OperationVariant(
            name="v", circuit=circuit, registers=registers, fault_tolerant=False)

    def mutate(d: dict) -> None:
        d["operations"]["data_measurement"]["Z"]["variants"]["direct"][
            "cregs"]["c_data_meas"]["size"] = 5

    assert_construction_engine_agreement(
        build_bad, steane_qecx_dict, mutate, _QASM_REGISTER_SIZE)


def test_operation_variant_accepts_output_scope_under_quantum_key() -> None:
    """An ``OUTPUT``-scoped declaration keyed by a quantum register constructs."""
    qreg = QuantumRegister(1, "q_data")
    circuit = QuantumCircuit(qreg)
    circuit.reset(0)
    variant = OperationVariant(
        name="v", circuit=circuit,
        registers={qreg: DynamicRegisterDecl(scope=RegisterScope.OUTPUT, size=1)},
        fault_tolerant=False)
    assert variant.registers[qreg].scope is RegisterScope.OUTPUT


def test_operation_variant_accepts_scratch_scope_under_quantum_key() -> None:
    """A ``SCRATCH``-scoped declaration keyed by a quantum register constructs."""
    qreg = QuantumRegister(1, "q_data")
    circuit = QuantumCircuit(qreg)
    circuit.reset(0)
    variant = OperationVariant(
        name="v", circuit=circuit,
        registers={qreg: DynamicRegisterDecl(scope=RegisterScope.SCRATCH, size=1)},
        fault_tolerant=False)
    assert variant.registers[qreg].scope is RegisterScope.SCRATCH


def test_operation_variant_rejects_scratch_syndrome_creg(css_qecx_dict: dict) -> None:
    """A scratch classical declaration carrying the syndrome purpose is rejected, agreeing with REG_DYNAMIC_SYNDROME_SCOPE."""
    def build_bad() -> OperationVariant:
        qreg = QuantumRegister(2, "q_data")
        creg = ClassicalRegister(1, "c_scratch")
        circuit = QuantumCircuit(qreg, creg)
        circuit.reset(0)
        circuit.reset(1)
        registers = {
            qreg: data_block_decl(size=2),
            creg: DynamicRegisterDecl(
                scope=RegisterScope.SCRATCH, size=1, purpose=RegisterPurpose.SYNDROME),
        }
        return OperationVariant(
            name="v", circuit=circuit, registers=registers, fault_tolerant=False)

    def mutate(d: dict) -> None:
        variant = d["operations"]["state_preparation"]["00"]["variants"]["prep"]
        variant["cregs"] = {
            "c_scratch": {"scope": "scratch", "size": 1, "purpose": "syndrome"}}
        variant["qasm"] = variant["qasm"].replace(
            "qubit[2] q_data;", "qubit[2] q_data;\nbit[1] c_scratch;")

    assert_construction_engine_agreement(
        build_bad, css_qecx_dict, mutate, _REG_DYNAMIC_SYNDROME_SCOPE)


def test_operation_variant_accepts_output_syndrome_creg() -> None:
    """An ``OUTPUT``-scoped classical declaration carrying the syndrome purpose constructs."""
    qreg = QuantumRegister(2, "q_data")
    creg = ClassicalRegister(1, "c_syndrome")
    circuit = QuantumCircuit(qreg, creg)
    circuit.measure(qreg[0], creg[0])
    decl = DynamicRegisterDecl(
        scope=RegisterScope.OUTPUT, size=1, purpose=RegisterPurpose.SYNDROME)
    variant = OperationVariant(
        name="v", circuit=circuit,
        registers={qreg: data_block_decl(size=2), creg: decl}, fault_tolerant=False)
    assert variant.registers[creg].purpose is RegisterPurpose.SYNDROME


@pytest.mark.parametrize(
    "purpose, purpose_value",
    [(RegisterPurpose.LOGICAL_DATA, "logical_data"),
     (RegisterPurpose.LOGICAL_MEASUREMENT, "logical_measurement")])
def test_operation_variant_rejects_dynamic_readout_purpose_creg(
        css_qecx_dict: dict, purpose: RegisterPurpose, purpose_value: str) -> None:
    """A dynamic readout purpose outside the result register is rejected, agreeing with REG_READOUT_PURPOSE_RESERVED."""
    def build_bad() -> StatePreparationVariant:
        qreg = QuantumRegister(2, "q_data")
        creg = ClassicalRegister(1, "c_scratch")
        circuit = QuantumCircuit(qreg, creg)
        circuit.reset(0)
        circuit.reset(1)
        registers = {
            qreg: data_block_decl(size=2),
            creg: DynamicRegisterDecl(
                scope=RegisterScope.SCRATCH, size=1, purpose=purpose),
        }
        return StatePreparationVariant(
            name="v", circuit=circuit, registers=registers,
            fault_tolerant=False, state="00")

    def mutate(d: dict) -> None:
        variant = d["operations"]["state_preparation"]["00"]["variants"]["prep"]
        variant["cregs"] = {
            "c_scratch": {"scope": "scratch", "size": 1, "purpose": purpose_value}}
        variant["qasm"] = variant["qasm"].replace(
            "qubit[2] q_data;", "qubit[2] q_data;\nbit[1] c_scratch;")

    assert_construction_engine_agreement(
        build_bad, css_qecx_dict, mutate, _REG_READOUT_PURPOSE_RESERVED)


def test_data_measurement_rejects_logical_data_outside_result_creg() -> None:
    """A logical-data purpose on a dynamic register other than the result register is rejected."""
    circuit, creg, registers = data_measurement_scaffold(1)
    scratch = ClassicalRegister(1, "c_scratch")
    circuit.add_register(scratch)
    registers[scratch] = DynamicRegisterDecl(
        scope=RegisterScope.SCRATCH, size=1, purpose=RegisterPurpose.LOGICAL_DATA)
    with pytest.raises(ValueError):
        DataMeasurementVariant(
            name="v", circuit=circuit, registers=registers,
            fault_tolerant=False, basis=MeasurementBasis.Z, result_creg=creg)


def test_operation_variant_rejects_scratch_logical_data_qreg() -> None:
    """A dynamic quantum declaration carrying the logical-data purpose is rejected, closing a from_state_preparation spoof."""
    qreg = QuantumRegister(1, "q_data")
    scratch = QuantumRegister(1, "q_scratch")
    circuit = QuantumCircuit(qreg, scratch)
    circuit.reset(0)
    circuit.reset(1)
    registers = {
        qreg: data_block_decl(size=1),
        scratch: DynamicRegisterDecl(
            scope=RegisterScope.SCRATCH, size=1, purpose=RegisterPurpose.LOGICAL_DATA),
    }
    with pytest.raises(ValueError):
        StatePreparationVariant(
            name="v", circuit=circuit, registers=registers,
            fault_tolerant=False, state="0")


# Helper resets: one-qubit data register q_data, helper a_help, two-bit
# scratch flag register c_flag. Each fill writes the circuit; q_data is
# persistent and measured without a reset in every case.

_HelperFill = Callable[[QuantumCircuit, QuantumRegister, QuantumRegister, ClassicalRegister], None]


def _helper_variant(
        fill: _HelperFill, *, helper_size: int = 1,
        scope: RegisterScope = RegisterScope.SCRATCH) -> OperationVariant:
    """An ``OperationVariant`` over ``q_data``, a ``scope``-scoped ``a_help`` and ``c_flag``, ``fill`` writing its circuit."""
    qreg = QuantumRegister(1, "q_data")
    helper = QuantumRegister(helper_size, "a_help")
    flags = ClassicalRegister(2, "c_flag")
    circuit = QuantumCircuit(qreg, helper, flags)
    fill(circuit, qreg, helper, flags)
    registers = {
        qreg: data_block_decl(size=1),
        helper: DynamicRegisterDecl(scope=scope, size=helper_size),
        flags: DynamicRegisterDecl(scope=RegisterScope.SCRATCH, size=2),
    }
    return OperationVariant(name="v", circuit=circuit, registers=registers, fault_tolerant=False)


def _gate_first(
        circuit: QuantumCircuit, qreg: QuantumRegister, helper: QuantumRegister, flags: ClassicalRegister) -> None:
    """The helper is first touched by a Hadamard gate, then measured."""
    circuit.h(helper[0])
    circuit.measure(helper[0], flags[0])


def _reset_inside_if(
        circuit: QuantumCircuit, qreg: QuantumRegister, helper: QuantumRegister, flags: ClassicalRegister) -> None:
    """The helper is first touched by a reset inside an if-else body, then reset at the top level."""
    circuit.measure(qreg[0], flags[0])
    with circuit.if_test((flags[0], True)):
        circuit.reset(helper[0])
    circuit.reset(helper[0])
    circuit.measure(helper[0], flags[1])


def _gate_inside_nested_if_over_fresh_qubits(
        circuit: QuantumCircuit, qreg: QuantumRegister, helper: QuantumRegister, flags: ClassicalRegister) -> None:
    """The helper is first touched by an X gate two if-else bodies deep, then reset at the top level.

    Each body holds qubits of its own, each standing for the operation's
    qubit at the same position: the outer body's second qubit for the
    helper, the inner body's first qubit for the outer body's second. The
    conditions read bits of ``c_flag``, which both bodies carry.
    """
    circuit.measure(qreg[0], flags[0])
    circuit.measure(qreg[0], flags[1])
    inner = QuantumCircuit([Qubit(), Qubit(), flags[1]])
    inner.x(0)
    outer = QuantumCircuit([Qubit(), Qubit(), flags[0], flags[1]])
    outer.append(IfElseOp((flags[1], True), inner), [outer.qubits[1], outer.qubits[0]], [flags[1]])
    circuit.append(IfElseOp((flags[0], True), outer), [qreg[0], helper[0]], [flags[0], flags[1]])
    circuit.reset(helper[0])
    circuit.measure(helper[0], flags[1])


def _barrier_before_reset(
        circuit: QuantumCircuit, qreg: QuantumRegister, helper: QuantumRegister, flags: ClassicalRegister) -> None:
    """A barrier over the helper precedes its top-level reset."""
    circuit.measure(qreg[0], flags[0])
    circuit.barrier(helper)
    circuit.reset(helper[0])
    circuit.h(helper[0])
    circuit.measure(helper[0], flags[1])


def _first_qubit_only(
        circuit: QuantumCircuit, qreg: QuantumRegister, helper: QuantumRegister, flags: ClassicalRegister) -> None:
    """Only the helper's first qubit is touched, after a top-level reset."""
    circuit.reset(helper[0])
    circuit.h(helper[0])
    circuit.measure(helper[0], flags[0])


def _barrier_inside_if_before_reset(
        circuit: QuantumCircuit, qreg: QuantumRegister, helper: QuantumRegister, flags: ClassicalRegister) -> None:
    """A barrier over the helper inside an if-else body, whose operation spans the helper, precedes its top-level reset."""
    circuit.measure(qreg[0], flags[0])
    with circuit.if_test((flags[0], True)):
        circuit.barrier(helper)
        circuit.x(qreg[0])
    circuit.reset(helper[0])
    circuit.h(helper[0])
    circuit.measure(helper[0], flags[1])


def _gate_inside_if_after_reset(
        circuit: QuantumCircuit, qreg: QuantumRegister, helper: QuantumRegister, flags: ClassicalRegister) -> None:
    """The helper is reset at the top level, then touched inside an if-else body."""
    circuit.reset(helper[0])
    circuit.measure(qreg[0], flags[0])
    with circuit.if_test((flags[0], True)):
        circuit.x(helper[0])
    circuit.measure(helper[0], flags[1])


# Helpers first touched by something other than a top-level reset: (fill, helper scope).
_UNRESET_HELPER_CASES = {
    "gate_first": (_gate_first, RegisterScope.SCRATCH),
    "gate_first_output_scoped": (_gate_first, RegisterScope.OUTPUT),
    "reset_inside_if": (_reset_inside_if, RegisterScope.SCRATCH),
    "gate_inside_nested_if_over_fresh_qubits": (_gate_inside_nested_if_over_fresh_qubits, RegisterScope.SCRATCH),
}


@pytest.mark.parametrize("case", list(_UNRESET_HELPER_CASES), ids=list(_UNRESET_HELPER_CASES))
def test_operation_variant_rejects_helper_not_first_touched_by_a_top_level_reset(case: str) -> None:
    """A dynamic quantum register whose qubit is first touched other than by a top-level reset is rejected.

    The output-scoped case is covered as the scratch one is. The two
    control-flow cases each reset the helper at the top level after a
    first touch inside an if-else body: a check reading the top level
    only, or treating a reset anywhere as a reset, constructs them; one
    descending a single level, or mapping each body's qubits onto its
    operation's qubits without composing the maps of the enclosing
    bodies, constructs the nested case.
    """
    fill, scope = _UNRESET_HELPER_CASES[case]
    with pytest.raises(ValueError):
        _helper_variant(fill, scope=scope)


# Helpers the reset check accepts: (fill, helper size).
_RESET_HELPER_CASES = {
    "barrier_before_reset": (_barrier_before_reset, 1),
    "barrier_inside_if_before_reset": (_barrier_inside_if_before_reset, 1),
    "untouched_qubit": (_first_qubit_only, 2),
    "gate_inside_if_after_reset": (_gate_inside_if_after_reset, 1),
}


@pytest.mark.parametrize("case", list(_RESET_HELPER_CASES), ids=list(_RESET_HELPER_CASES))
def test_operation_variant_accepts_helper_reset_before_use(case: str) -> None:
    """A helper whose touched qubits are each first touched by a top-level reset constructs.

    A check counting a barrier as a touch rejects the barrier cases; one
    counting an if-else operation as a touch of every qubit it spans
    rejects the barrier-inside-if case; one requiring every qubit of the
    register to be reset rejects the
    untouched second qubit; one rejecting any touch inside an if-else body
    rejects the last case; one covering the persistent data register,
    measured there without a reset, rejects the barrier and if-else cases.
    """
    fill, helper_size = _RESET_HELPER_CASES[case]
    variant = _helper_variant(fill, helper_size=helper_size)
    assert variant.name == "v"


def test_helper_reset_check_agrees_with_engine(readouts_qecx_dict: dict) -> None:
    """The typed helper reset check and the engine reject a scratch helper first touched by a gate under one rule id.

    The document mutation deletes the reset of the logical measurement's
    one-qubit scratch helper ``a_meas``, leaving a Hadamard gate as its
    first touch.
    """
    def mutate(d: dict) -> None:
        variant = readouts_variant(d, "logical_measurement", "Z", "bare_ancilla_with_z_checks")
        variant["qasm"] = variant["qasm"].replace("reset a_meas[0];\n", "", 1)

    assert_construction_engine_agreement(
        lambda: _helper_variant(_gate_first), readouts_qecx_dict, mutate, _QASM_HELPER_RESET)


# ---------------------------------------------------------------------------
# StatePreparationVariant / ResetVariant (state-key alphabet)
# ---------------------------------------------------------------------------


def test_state_preparation_rejects_bad_state_key(steane_qecx_dict: dict) -> None:
    """An off-alphabet ``state`` char is rejected, agreeing with STATE_KEY_VALUE."""
    def build_bad() -> StatePreparationVariant:
        circuit, registers = prep_scaffold(1)
        return StatePreparationVariant(
            name="v", circuit=circuit, registers=registers,
            fault_tolerant=False, state="a")

    def mutate(d: dict) -> None:
        d["operations"]["state_preparation"]["a"] = (
            d["operations"]["state_preparation"].pop("0"))

    assert_construction_engine_agreement(
        build_bad, steane_qecx_dict, mutate, _STATE_KEY_VALUE)


def test_state_preparation_accepts_valid_state() -> None:
    """An alphabet-valid ``state`` constructs a ``StatePreparationVariant``."""
    circuit, registers = prep_scaffold(1)
    variant = StatePreparationVariant(
        name="v", circuit=circuit, registers=registers,
        fault_tolerant=False, state="0")
    assert variant.state == "0"


def test_reset_rejects_bad_state_key(steane_qecx_dict: dict) -> None:
    """An off-alphabet ``state`` char is rejected, agreeing with STATE_KEY_VALUE."""
    def build_bad() -> ResetVariant:
        circuit, registers = prep_scaffold(1)
        return ResetVariant(
            name="v", circuit=circuit, registers=registers,
            fault_tolerant=False, state="a")

    def mutate(d: dict) -> None:
        d["operations"]["reset"]["a"] = d["operations"]["reset"].pop("0")

    assert_construction_engine_agreement(
        build_bad, steane_qecx_dict, mutate, _STATE_KEY_VALUE)


def test_reset_from_state_preparation_derives_variant() -> None:
    """``from_state_preparation`` returns a ``ResetVariant`` carrying the source state."""
    circuit, registers = prep_scaffold(1)
    prep = StatePreparationVariant(
        name="prep", circuit=circuit, registers=registers,
        fault_tolerant=False, state="0")
    derived = ResetVariant.from_state_preparation(prep, name="reset0")
    assert isinstance(derived, ResetVariant)
    assert derived.state == "0"


@pytest.mark.parametrize(
    "entry",
    [
        pytest.param(RegisterTemplateEntry("q_data", 1), id="unreserved_name"),
        pytest.param(
            RegisterTemplateEntry("data_qreg", 1, RegisterPurpose.SYNDROME),
            id="reserved_name_other_purpose"),
    ],
)
def test_reset_from_state_preparation_rejects_non_data_declarations(
        entry: RegisterTemplateEntry) -> None:
    """A declaration that is not logical-data by purpose or reserved name is rejected with ``ValueError``."""
    qreg = QuantumRegister(1, "q_data")
    circuit = QuantumCircuit(qreg)
    circuit.reset(0)
    prep = StatePreparationVariant(
        name="prep", circuit=circuit,
        registers={qreg: InheritedRegisterDecl(
            scope=RegisterScope.BLOCK, target=entry)},
        fault_tolerant=False, state="0")
    with pytest.raises(ValueError):
        ResetVariant.from_state_preparation(prep)


def test_reset_from_state_preparation_accepts_reserved_data_register_name() -> None:
    """A purposeless declaration inheriting the reserved ``data_qreg`` entry is the data register.

    Derivation succeeds and prepends one reset per data qubit ahead of the preparation body.
    """
    # The circuit register name differs from the entry name, so the test
    # pins identification to the template entry's name.
    qreg = QuantumRegister(2, "q_data")
    circuit = QuantumCircuit(qreg)
    circuit.h(0)
    circuit.cx(0, 1)
    prep = StatePreparationVariant(
        name="prep", circuit=circuit,
        registers={qreg: InheritedRegisterDecl(
            scope=RegisterScope.BLOCK, target=RegisterTemplateEntry("data_qreg", 2))},
        fault_tolerant=False, state="0")
    derived = ResetVariant.from_state_preparation(prep)
    assert isinstance(derived, ResetVariant)
    assert derived.state == "0"
    assert derived.circuit.count_ops()["reset"] == 2
    operation_names = [instruction.operation.name for instruction in derived.circuit.data]
    assert operation_names[:2] == ["reset", "reset"]


def _ghz_encoder(qreg: QuantumRegister, flag: ClassicalRegister) -> QuantumCircuit:
    """Three-qubit GHZ encoder, a Hadamard and a CX chain, assuming physical ``|0⟩`` input."""
    circuit = QuantumCircuit(qreg, flag)
    circuit.h(qreg[0])
    circuit.cx(qreg[0], qreg[1])
    circuit.cx(qreg[1], qreg[2])
    return circuit


def _ghz_encoder_resetting_every_qubit(qreg: QuantumRegister, flag: ClassicalRegister) -> QuantumCircuit:
    """The GHZ encoder opened by a reset of every data qubit."""
    circuit = QuantumCircuit(qreg, flag)
    circuit.reset(qreg)
    circuit.compose(_ghz_encoder(qreg, flag), inplace=True)
    return circuit


def _ghz_encoder_resetting_each_qubit_before_its_first_gate(
        qreg: QuantumRegister, flag: ClassicalRegister) -> QuantumCircuit:
    """The GHZ encoder resetting the first qubit before its Hadamard and the last after a barrier, just before its CX."""
    circuit = QuantumCircuit(qreg, flag)
    circuit.reset(qreg[0])
    circuit.h(qreg[0])
    circuit.cx(qreg[0], qreg[1])
    circuit.barrier(qreg)
    circuit.reset(qreg[2])
    circuit.cx(qreg[1], qreg[2])
    return circuit


def _verified_ghz_encoder(qreg: QuantumRegister, flag: ClassicalRegister) -> QuantumCircuit:
    """GHZ encoder whose last qubit first checks the ``Z0 Z1`` parity of the Bell pair, then is reset and joined to it."""
    circuit = QuantumCircuit(qreg, flag)
    circuit.reset(qreg[0])
    circuit.reset(qreg[1])
    circuit.h(qreg[0])
    circuit.cx(qreg[0], qreg[1])
    circuit.cx(qreg[0], qreg[2])
    circuit.cx(qreg[1], qreg[2])
    circuit.measure(qreg[2], flag[0])
    circuit.reset(qreg[2])
    circuit.cx(qreg[1], qreg[2])
    return circuit


# Preparation bodies over a three-qubit data register: (build, indices of the data qubits receiving a prepended reset).
_DERIVED_RESET_CASES = {
    "no_resets": (_ghz_encoder, {0, 1, 2}),
    "all_reset_first": (_ghz_encoder_resetting_every_qubit, set()),
    "some_reset_first": (_ghz_encoder_resetting_each_qubit_before_its_first_gate, {1}),
    "reset_after_a_gate": (_verified_ghz_encoder, {2}),
}


@pytest.mark.parametrize("case", list(_DERIVED_RESET_CASES), ids=list(_DERIVED_RESET_CASES))
def test_reset_from_state_preparation_resets_each_data_qubit_once_before_use(case: str) -> None:
    """The derived reset prepends one reset on each data qubit the preparation body does not open with a reset.

    The body follows unchanged, so every data qubit's first instruction in
    the derived circuit, barriers aside, is a reset. A reset counts when it
    is the first instruction on its qubit, even after gates on other qubits
    or after a barrier over it (``some_reset_first``); a reset following a
    gate on its own qubit does not (``reset_after_a_gate``).
    """
    build, expected = _DERIVED_RESET_CASES[case]
    qreg = QuantumRegister(3, "q_data")
    flag = ClassicalRegister(1, "c_flag")
    body = build(qreg, flag)
    prep = StatePreparationVariant(
        name="prep", circuit=body,
        registers={qreg: data_block_decl(size=3),
                   flag: DynamicRegisterDecl(scope=RegisterScope.SCRATCH, size=1)},
        fault_tolerant=False, state="+")

    derived = ResetVariant.from_state_preparation(prep)

    prepended = derived.circuit.data[:len(expected)]
    assert [instruction.operation.name for instruction in prepended] == ["reset"] * len(expected)
    assert sorted(qreg.index(qubit) for instruction in prepended for qubit in instruction.qubits) == sorted(expected)
    assert list(derived.circuit.data[len(expected):]) == list(body.data)
    first_operations = {
        qubit: next(instruction.operation.name for instruction in derived.circuit.data
                    if qubit in instruction.qubits and instruction.operation.name != "barrier")
        for qubit in qreg}
    assert set(first_operations.values()) == {"reset"}


# ---------------------------------------------------------------------------
# DataMeasurementVariant (result-register binding)
# ---------------------------------------------------------------------------


def test_data_measurement_rejects_unbound_result_creg(steane_qecx_dict: dict) -> None:
    """A ``result_creg`` absent from ``registers`` is rejected, agreeing with DEST_RESULT_CREG."""
    def build_bad() -> DataMeasurementVariant:
        circuit, _creg, registers = data_measurement_scaffold(1)
        # A register that is not a key of ``registers`` (nor an output decl).
        stray = ClassicalRegister(1, "c_other")
        return DataMeasurementVariant(
            name="v", circuit=circuit, registers=registers,
            fault_tolerant=False, basis=MeasurementBasis.Z, result_creg=stray)

    def mutate(d: dict) -> None:
        d["operations"]["data_measurement"]["Z"]["variants"]["direct"][
            "result_creg"] = "no_such_creg"

    assert_construction_engine_agreement(
        build_bad, steane_qecx_dict, mutate, _DEST_RESULT_CREG)


def test_data_measurement_accepts_bound_result_creg() -> None:
    """A ``result_creg`` that is an output register key constructs a ``DataMeasurementVariant``."""
    circuit, creg, registers = data_measurement_scaffold(1)
    variant = DataMeasurementVariant(
        name="v", circuit=circuit, registers=registers,
        fault_tolerant=False, basis=MeasurementBasis.Z, result_creg=creg)
    assert variant.result_creg is creg and variant.basis is MeasurementBasis.Z


# block_index rejected on single-block operations

def test_data_measurement_rejects_block_index(steane_qecx_dict: dict) -> None:
    """A block_index on the block-scoped data register is rejected, agreeing with REG_BLOCK_INDEX_NOT_MULTIBLOCK."""
    def build_bad() -> DataMeasurementVariant:
        circuit, creg, registers = data_measurement_scaffold(1, block_index=0)
        return DataMeasurementVariant(
            name="v", circuit=circuit, registers=registers,
            fault_tolerant=False, basis=MeasurementBasis.Z, result_creg=creg)

    def mutate(d: dict) -> None:
        d["operations"]["data_measurement"]["Z"]["variants"]["direct"][
            "qregs"]["q_data"]["block_index"] = 0

    assert_construction_engine_agreement(
        build_bad, steane_qecx_dict, mutate, _REG_BLOCK_INDEX_NOT_MULTIBLOCK)


def test_state_preparation_rejects_block_index(steane_qecx_dict: dict) -> None:
    """A non-zero block_index on the block-scoped data register is rejected, agreeing with REG_BLOCK_INDEX_NOT_MULTIBLOCK."""
    def build_bad() -> StatePreparationVariant:
        circuit, registers = prep_scaffold(1, block_index=1)
        return StatePreparationVariant(
            name="v", circuit=circuit, registers=registers,
            fault_tolerant=False, state="0")

    def mutate(d: dict) -> None:
        d["operations"]["state_preparation"]["0"]["variants"]["non_ft"][
            "qregs"]["q_data"]["block_index"] = 1

    assert_construction_engine_agreement(
        build_bad, steane_qecx_dict, mutate, _REG_BLOCK_INDEX_NOT_MULTIBLOCK)


def test_reset_rejects_block_index(steane_qecx_dict: dict) -> None:
    """A block_index on the block-scoped data register is rejected, agreeing with REG_BLOCK_INDEX_NOT_MULTIBLOCK."""
    def build_bad() -> ResetVariant:
        circuit, registers = prep_scaffold(1, block_index=0)
        return ResetVariant(
            name="v", circuit=circuit, registers=registers,
            fault_tolerant=False, state="0")

    def mutate(d: dict) -> None:
        d["operations"]["reset"]["0"]["variants"]["non_ft"][
            "qregs"]["q_data"]["block_index"] = 0

    assert_construction_engine_agreement(
        build_bad, steane_qecx_dict, mutate, _REG_BLOCK_INDEX_NOT_MULTIBLOCK)


def test_syndrome_measurement_rejects_block_index(steane_qecx_dict: dict) -> None:
    """A block_index on the block-scoped data register is rejected, agreeing with REG_BLOCK_INDEX_NOT_MULTIBLOCK."""
    def build_bad() -> SyndromeMeasurementVariant:
        circuit, syndrome_cregs, registers = syndrome_scaffold(block_index=0)
        return SyndromeMeasurementVariant(
            name="v", circuit=circuit, registers=registers,
            fault_tolerant=False, syndrome_cregs=syndrome_cregs)

    def mutate(d: dict) -> None:
        d["operations"]["syndrome_measurement"]["variants"]["non_ft"][
            "qregs"]["q_data"]["block_index"] = 0

    assert_construction_engine_agreement(
        build_bad, steane_qecx_dict, mutate, _REG_BLOCK_INDEX_NOT_MULTIBLOCK)


def test_single_block_operations_accept_absent_block_index() -> None:
    """The four single-block variant kinds construct with a block-scoped data register carrying no block_index."""
    prep_circuit, prep_registers = prep_scaffold(1)
    prep = StatePreparationVariant(
        name="p", circuit=prep_circuit, registers=prep_registers,
        fault_tolerant=False, state="0")
    reset_circuit, reset_registers = prep_scaffold(1)
    reset = ResetVariant(
        name="r", circuit=reset_circuit, registers=reset_registers,
        fault_tolerant=False, state="0")
    dm_circuit, dm_creg, dm_registers = data_measurement_scaffold(1)
    data_meas = DataMeasurementVariant(
        name="d", circuit=dm_circuit, registers=dm_registers,
        fault_tolerant=False, basis=MeasurementBasis.Z, result_creg=dm_creg)
    sm_circuit, sm_cregs, sm_registers = syndrome_scaffold()
    syndrome = SyndromeMeasurementVariant(
        name="s", circuit=sm_circuit, registers=sm_registers,
        fault_tolerant=False, syndrome_cregs=sm_cregs)
    for variant in (prep, reset, data_meas, syndrome):
        block_indices = {
            decl.block_index for decl in variant.registers.values()
            if isinstance(decl, InheritedRegisterDecl)
        }
        assert block_indices == {None}


def _add_global_block_index(variant: dict) -> None:
    """Add a global-scoped register carrying a block_index, wired into the QASM body.

    Mirrors css.qecx's ``global`` register template (``verify_global``).
    """
    variant["qregs"]["g_verify"] = {
        "scope": "global", "ref": "verify_global", "block_index": 0}
    variant["qasm"] = variant["qasm"].replace(
        "qubit[2] q_data;", "qubit[2] q_data;\nqubit[1] g_verify;", 1)


def test_state_preparation_rejects_global_block_index(css_qecx_dict: dict) -> None:
    """A global-scoped block_index is rejected on a single-block operation, agreeing with REG_BLOCK_INDEX_NOT_MULTIBLOCK."""
    def build_bad() -> StatePreparationVariant:
        qreg = QuantumRegister(1, "q_data")
        greg = QuantumRegister(1, "g_verify")
        circuit = QuantumCircuit(qreg, greg)
        circuit.reset(0)
        registers = {
            qreg: data_block_decl(size=1),
            greg: global_ancilla_decl(block_index=0),
        }
        return StatePreparationVariant(
            name="v", circuit=circuit, registers=registers,
            fault_tolerant=False, state="0")

    def mutate(d: dict) -> None:
        _add_global_block_index(
            d["operations"]["state_preparation"]["00"]["variants"]["prep"])

    assert_construction_engine_agreement(
        build_bad, css_qecx_dict, mutate, _REG_BLOCK_INDEX_NOT_MULTIBLOCK)


def test_logical_gate_rejects_global_block_index(css_qecx_dict: dict) -> None:
    """A global-scoped block_index is rejected on a multi-block operation, agreeing with REG_BLOCK_INDEX_NOT_MULTIBLOCK."""
    def build_bad() -> LogicalGateVariant:
        qreg = QuantumRegister(2, "q_data")
        greg = QuantumRegister(1, "g_verify")
        circuit = QuantumCircuit(qreg, greg)
        circuit.h(0)
        registers = {
            qreg: data_block_decl(size=2, block_index=0),
            greg: global_ancilla_decl(block_index=0),
        }
        return LogicalGateVariant(
            name="v", circuit=circuit, registers=registers,
            fault_tolerant=False, gate="h",
            operands=(Operand(block=0, logical_qubit=0),))

    def mutate(d: dict) -> None:
        _add_global_block_index(
            d["operations"]["logical_gates"]["h"][0]["variants"]["plain"])

    assert_construction_engine_agreement(
        build_bad, css_qecx_dict, mutate, _REG_BLOCK_INDEX_NOT_MULTIBLOCK)


def test_data_measurement_rejects_off_role_result_creg_purpose(steane_qecx_dict: dict) -> None:
    """A result register declaring another purpose is rejected, agreeing with RESULT_CREG_PURPOSE."""
    def build_bad() -> DataMeasurementVariant:
        circuit, creg, registers = data_measurement_scaffold(1)
        registers[creg] = DynamicRegisterDecl(
            scope=RegisterScope.OUTPUT, size=1, purpose=RegisterPurpose.SYNDROME)
        return DataMeasurementVariant(
            name="v", circuit=circuit, registers=registers,
            fault_tolerant=False, basis=MeasurementBasis.Z, result_creg=creg)

    def mutate(d: dict) -> None:
        d["operations"]["data_measurement"]["Z"]["variants"]["direct"][
            "cregs"]["c_data_meas"]["purpose"] = "syndrome"

    assert_construction_engine_agreement(
        build_bad, steane_qecx_dict, mutate, _RESULT_CREG_PURPOSE)


def test_data_measurement_accepts_logical_data_result_creg_purpose() -> None:
    """A result register declaring the logical-data purpose constructs."""
    circuit, creg, registers = data_measurement_scaffold(1)
    registers[creg] = DynamicRegisterDecl(
        scope=RegisterScope.OUTPUT, size=1, purpose=RegisterPurpose.LOGICAL_DATA)
    variant = DataMeasurementVariant(
        name="v", circuit=circuit, registers=registers,
        fault_tolerant=False, basis=MeasurementBasis.Z, result_creg=creg)
    assert variant.registers[creg].purpose is RegisterPurpose.LOGICAL_DATA


def test_data_measurement_keeps_absent_readout_fields_absent() -> None:
    """A data measurement declaring neither readout field stores both as ``None``.

    The readout of ``result_creg`` such a variant implies is a meaning of the
    absent fields, not stored content. A correct variant keeps both fields
    ``None``, so the document re-saves without them; one filling in the
    implied readout would store a ``transversal_readout_cregs`` entry naming
    ``result_creg`` instead.
    """
    circuit, creg, registers = data_measurement_scaffold(1)
    variant = DataMeasurementVariant(
        name="v", circuit=circuit, registers=registers,
        fault_tolerant=False, basis=MeasurementBasis.Z, result_creg=creg)
    assert (variant.syndrome_cregs, variant.transversal_readout_cregs) == (None, None)


# ---------------------------------------------------------------------------
# LogicalGateVariant (operand wildcard soundness)
# ---------------------------------------------------------------------------


def test_logical_gate_rejects_mixed_wildcard_operands(css_qecx_dict: dict) -> None:
    """A block mixing wildcard and concrete operands is rejected, agreeing with OPERAND_WILDCARD_UNSOUND."""
    def build_bad() -> LogicalGateVariant:
        qreg = QuantumRegister(2, "q_data")
        circuit = QuantumCircuit(qreg)
        circuit.swap(0, 1)
        return LogicalGateVariant(
            name="v", circuit=circuit,
            registers={qreg: data_block_decl(size=2, block_index=0)}, fault_tolerant=False,
            gate="swap",
            operands=(Operand(block=0, logical_qubit=0),
                      Operand(block=0, logical_qubit=None)))

    def mutate(d: dict) -> None:
        d["operations"]["logical_gates"]["swap"][2]["operands"] = [
            {"block": 0, "logical_qubit": 0},
            {"block": 0, "logical_qubit": None},
        ]

    assert_construction_engine_agreement(
        build_bad, css_qecx_dict, mutate, _OPERAND_WILDCARD_UNSOUND)


def test_logical_gate_rejects_block_scoped_register_without_block_index(steane_qecx_dict: dict) -> None:
    """A block-scoped register lacking a block_index is rejected, agreeing with REG_BLOCK_INDEX_GATE_MAP."""
    def build_bad() -> LogicalGateVariant:
        circuit, registers = _two_block_gate_parts(ctrl_block_index=None)
        return LogicalGateVariant(
            name="v", circuit=circuit, registers=registers, fault_tolerant=False,
            gate="cx",
            operands=(Operand(block=0, logical_qubit=0),
                      Operand(block=1, logical_qubit=0)))

    def mutate(d: dict) -> None:
        del d["operations"]["logical_gates"]["cx"][0]["variants"][
            "transversal"]["qregs"]["q_data_ctrl"]["block_index"]

    assert_construction_engine_agreement(
        build_bad, steane_qecx_dict, mutate, _REG_BLOCK_INDEX_GATE_MAP)


def test_logical_gate_rejects_block_index_matching_no_operand(steane_qecx_dict: dict) -> None:
    """A block_index matching no operand block is rejected, agreeing with GATE_BLOCK_INDEX_CONSISTENCY."""
    def build_bad() -> LogicalGateVariant:
        circuit, registers = _two_block_gate_parts(ctrl_block_index=5)
        return LogicalGateVariant(
            name="v", circuit=circuit, registers=registers, fault_tolerant=False,
            gate="cx",
            operands=(Operand(block=0, logical_qubit=0),
                      Operand(block=1, logical_qubit=0)))

    def mutate(d: dict) -> None:
        d["operations"]["logical_gates"]["cx"][0]["variants"][
            "transversal"]["qregs"]["q_data_ctrl"]["block_index"] = 5

    assert_construction_engine_agreement(
        build_bad, steane_qecx_dict, mutate, _GATE_BLOCK_INDEX_CONSISTENCY)


def test_logical_gate_accepts_two_block_register_map() -> None:
    """A two-block map whose block indices match the operand blocks constructs."""
    circuit, registers = _two_block_gate_parts(ctrl_block_index=0)
    variant = LogicalGateVariant(
        name="v", circuit=circuit, registers=registers, fault_tolerant=False,
        gate="cx",
        operands=(Operand(block=0, logical_qubit=0),
                  Operand(block=1, logical_qubit=0)))
    assert variant.gate == "cx"
    assert variant.operands == (
        Operand(block=0, logical_qubit=0), Operand(block=1, logical_qubit=0))


def test_logical_gate_rejects_duplicate_operand_pins(css_qecx_dict: dict) -> None:
    """A block pinning one logical qubit twice is rejected, agreeing with OPERAND_DUPLICATE_PIN."""
    def build_bad() -> LogicalGateVariant:
        qreg = QuantumRegister(2, "q_data")
        circuit = QuantumCircuit(qreg)
        circuit.swap(0, 1)
        return LogicalGateVariant(
            name="v", circuit=circuit,
            registers={qreg: data_block_decl(size=2, block_index=0)}, fault_tolerant=False,
            gate="swap",
            operands=(Operand(block=0, logical_qubit=0),
                      Operand(block=0, logical_qubit=0)))

    def mutate(d: dict) -> None:
        d["operations"]["logical_gates"]["swap"][2]["operands"] = [
            {"block": 0, "logical_qubit": 0},
            {"block": 0, "logical_qubit": 0},
        ]

    assert_construction_engine_agreement(
        build_bad, css_qecx_dict, mutate, _OPERAND_DUPLICATE_PIN)


def test_logical_gate_accepts_distinct_operand_pins() -> None:
    """Distinct concrete pins on one block construct: only a repeated pin is rejected."""
    qreg = QuantumRegister(2, "q_data")
    circuit = QuantumCircuit(qreg)
    circuit.swap(0, 1)
    variant = LogicalGateVariant(
        name="v", circuit=circuit,
        registers={qreg: data_block_decl(size=2, block_index=0)}, fault_tolerant=False,
        gate="swap",
        operands=(Operand(block=0, logical_qubit=0),
                  Operand(block=0, logical_qubit=1)))
    assert variant.operands == (
        Operand(block=0, logical_qubit=0), Operand(block=0, logical_qubit=1))


# ---------------------------------------------------------------------------
# LogicalMeasurementVariant (observable length, result-register, block map)
# ---------------------------------------------------------------------------


def test_logical_measurement_rejects_observable_length_mismatch(steane_qecx_dict: dict) -> None:
    """An observable longer than the operand list is rejected, agreeing with MEAS_OBSERVABLE_LENGTH."""
    def build_bad() -> LogicalMeasurementVariant:
        circuit, creg, registers = data_measurement_scaffold(1, block_index=0)
        return LogicalMeasurementVariant(
            name="v", circuit=circuit, registers=registers, fault_tolerant=False,
            observable=PauliProductOperator.from_big_endian("ZZ"),
            operands=(Operand(block=0, logical_qubit=None),),
            result_creg=creg)

    def mutate(d: dict) -> None:
        d["operations"]["logical_measurement"] = {"ZZ": [{
            "operands": [{"block": 0, "logical_qubit": None}],
            "default": "v",
            "variants": {"v": {
                "fault_tolerant": False,
                "qasm": ('OPENQASM 3.0;\ninclude "stdgates.inc";\n'
                         "qubit[7] q_data;\nbit[1] c_meas;\n"
                         "measure q_data[0] -> c_meas[0];"),
                "qregs": {"q_data": {"scope": "block", "block_index": 0, "ref": "data_qreg"}},
                "cregs": {"c_meas": {"scope": "output", "size": 1}},
                "result_creg": "c_meas",
            }},
        }]}

    assert_construction_engine_agreement(
        build_bad, steane_qecx_dict, mutate, _MEAS_OBSERVABLE_LENGTH)


def test_logical_measurement_rejects_duplicate_operand_pins(steane_qecx_dict: dict) -> None:
    """A block pinning one logical qubit twice is rejected, agreeing with OPERAND_DUPLICATE_PIN."""
    def build_bad() -> LogicalMeasurementVariant:
        circuit, creg, registers = data_measurement_scaffold(2, block_index=0)
        return LogicalMeasurementVariant(
            name="v", circuit=circuit, registers=registers, fault_tolerant=False,
            observable=PauliProductOperator.from_big_endian("ZZ"),
            operands=(Operand(block=0, logical_qubit=0),
                      Operand(block=0, logical_qubit=0)),
            result_creg=creg)

    def mutate(d: dict) -> None:
        d["operations"]["logical_measurement"] = {"ZZ": [{
            "operands": [{"block": 0, "logical_qubit": 0},
                         {"block": 0, "logical_qubit": 0}],
            "default": "v",
            "variants": {"v": {
                "fault_tolerant": False,
                "qasm": ('OPENQASM 3.0;\ninclude "stdgates.inc";\n'
                         "qubit[7] q_data;\nbit[2] c_meas;\n"
                         "c_meas[0] = measure q_data[0];\n"
                         "c_meas[1] = measure q_data[1];"),
                "qregs": {"q_data": {"scope": "block", "block_index": 0, "ref": "data_qreg"}},
                "cregs": {"c_meas": {"scope": "output", "size": 2}},
                "result_creg": "c_meas",
            }},
        }]}

    assert_construction_engine_agreement(
        build_bad, steane_qecx_dict, mutate, _OPERAND_DUPLICATE_PIN)


def test_logical_measurement_rejects_unbound_result_creg(steane_qecx_dict: dict) -> None:
    """A ``result_creg`` absent from ``registers`` is rejected, agreeing with MEAS_RESULT_CREG."""
    def build_bad() -> LogicalMeasurementVariant:
        circuit, _creg, registers = data_measurement_scaffold(1, block_index=0)
        stray = ClassicalRegister(1, "c_other")
        return LogicalMeasurementVariant(
            name="v", circuit=circuit, registers=registers, fault_tolerant=False,
            observable=PauliProductOperator.from_big_endian("Z"),
            operands=(Operand(block=0, logical_qubit=None),),
            result_creg=stray)

    def mutate(d: dict) -> None:
        d["operations"]["logical_measurement"] = {"Z": [{
            "operands": [{"block": 0, "logical_qubit": None}],
            "default": "v",
            "variants": {"v": {
                "fault_tolerant": False,
                "qasm": ('OPENQASM 3.0;\ninclude "stdgates.inc";\n'
                         "qubit[7] q_data;\nbit[1] c_meas;\n"
                         "measure q_data[0] -> c_meas[0];"),
                "qregs": {"q_data": {"scope": "block", "block_index": 0, "ref": "data_qreg"}},
                "cregs": {"c_meas": {"scope": "output", "size": 1}},
                "result_creg": "no_such_creg",
            }},
        }]}

    assert_construction_engine_agreement(
        build_bad, steane_qecx_dict, mutate, _MEAS_RESULT_CREG)


def test_logical_measurement_rejects_block_scoped_register_without_block_index(steane_qecx_dict: dict) -> None:
    """A block-scoped register lacking a block_index is rejected, agreeing with REG_BLOCK_INDEX_GATE_MAP."""
    def build_bad() -> LogicalMeasurementVariant:
        circuit, registers, creg = _two_block_meas_parts(ctrl_block_index=None)
        return LogicalMeasurementVariant(
            name="v", circuit=circuit, registers=registers, fault_tolerant=False,
            observable=PauliProductOperator.from_big_endian("ZZ"),
            operands=(Operand(block=0, logical_qubit=0),
                      Operand(block=1, logical_qubit=0)),
            result_creg=creg)

    mutate = _inject_two_block_logical_measurement(
        lambda qregs: qregs["q_data_a"].pop("block_index"))

    assert_construction_engine_agreement(
        build_bad, steane_qecx_dict, mutate, _REG_BLOCK_INDEX_GATE_MAP)


def test_logical_measurement_rejects_block_index_matching_no_operand(steane_qecx_dict: dict) -> None:
    """A block_index matching no operand block is rejected, agreeing with GATE_BLOCK_INDEX_CONSISTENCY."""
    def build_bad() -> LogicalMeasurementVariant:
        circuit, registers, creg = _two_block_meas_parts(ctrl_block_index=5)
        return LogicalMeasurementVariant(
            name="v", circuit=circuit, registers=registers, fault_tolerant=False,
            observable=PauliProductOperator.from_big_endian("ZZ"),
            operands=(Operand(block=0, logical_qubit=0),
                      Operand(block=1, logical_qubit=0)),
            result_creg=creg)

    mutate = _inject_two_block_logical_measurement(
        lambda qregs: qregs["q_data_a"].__setitem__("block_index", 5))

    assert_construction_engine_agreement(
        build_bad, steane_qecx_dict, mutate, _GATE_BLOCK_INDEX_CONSISTENCY)


def test_logical_measurement_accepts_two_block_register_map() -> None:
    """A two-block map whose block indices match the operand blocks constructs."""
    circuit, registers, creg = _two_block_meas_parts(ctrl_block_index=0)
    variant = LogicalMeasurementVariant(
        name="v", circuit=circuit, registers=registers, fault_tolerant=False,
        observable=PauliProductOperator.from_big_endian("ZZ"),
        operands=(Operand(block=0, logical_qubit=0),
                  Operand(block=1, logical_qubit=0)),
        result_creg=creg)
    assert variant.observable == PauliProductOperator.from_big_endian("ZZ")
    assert variant.result_creg is creg


def _logical_measurement_with_result_purpose(
        purpose: RegisterPurpose) -> LogicalMeasurementVariant:
    """A single-operand Z measurement whose result register declares ``purpose``."""
    circuit, creg, registers = data_measurement_scaffold(1, block_index=0)
    registers[creg] = DynamicRegisterDecl(
        scope=RegisterScope.OUTPUT, size=1, purpose=purpose)
    return LogicalMeasurementVariant(
        name="v", circuit=circuit, registers=registers, fault_tolerant=False,
        observable=PauliProductOperator.from_big_endian("Z"),
        operands=(Operand(block=0, logical_qubit=None),),
        result_creg=creg)


def test_logical_measurement_rejects_off_role_result_creg_purpose(steane_qecx_dict: dict) -> None:
    """A result register declaring another purpose is rejected, agreeing with RESULT_CREG_PURPOSE."""
    def mutate(d: dict) -> None:
        d["operations"]["logical_measurement"] = {"Z": [{
            "operands": [{"block": 0, "logical_qubit": None}],
            "default": "v",
            "variants": {"v": {
                "fault_tolerant": False,
                "qasm": ('OPENQASM 3.0;\ninclude "stdgates.inc";\n'
                         "qubit[7] q_data;\nbit[1] c_meas;\n"
                         "measure q_data[0] -> c_meas[0];"),
                "qregs": {"q_data": {"scope": "block", "block_index": 0, "ref": "data_qreg"}},
                "cregs": {"c_meas": {"scope": "output", "size": 1,
                                     "purpose": "logical_data"}},
                "result_creg": "c_meas",
            }},
        }]}

    assert_construction_engine_agreement(
        lambda: _logical_measurement_with_result_purpose(RegisterPurpose.LOGICAL_DATA),
        steane_qecx_dict, mutate, _RESULT_CREG_PURPOSE)


def test_logical_measurement_accepts_logical_measurement_result_creg_purpose() -> None:
    """A result register declaring the logical-measurement purpose constructs."""
    variant = _logical_measurement_with_result_purpose(RegisterPurpose.LOGICAL_MEASUREMENT)
    assert variant.registers[variant.result_creg].purpose is RegisterPurpose.LOGICAL_MEASUREMENT


# ---------------------------------------------------------------------------
# SyndromeMeasurementVariant (syndrome-register names)
# ---------------------------------------------------------------------------


def test_syndrome_measurement_rejects_name_mismatch(steane_qecx_dict: dict) -> None:
    """A ``SyndromeCregDecl`` naming no register of the circuit is rejected, agreeing with SYN_CREG_NAME."""
    def build_bad() -> SyndromeMeasurementVariant:
        circuit, syndrome_cregs, registers = syndrome_scaffold(decl_name="mismatch")
        return SyndromeMeasurementVariant(
            name="v", circuit=circuit, registers=registers,
            fault_tolerant=False, syndrome_cregs=syndrome_cregs)

    def mutate(d: dict) -> None:
        d["operations"]["syndrome_measurement"]["variants"]["non_ft"][
            "syndrome_cregs"][0]["name"] = "no_such_creg"

    assert_construction_engine_agreement(
        build_bad, steane_qecx_dict, mutate, _SYN_CREG_NAME)


def test_syndrome_measurement_accepts_matching_name() -> None:
    """Matching declaration and register names construct a ``SyndromeMeasurementVariant``."""
    circuit, syndrome_cregs, registers = syndrome_scaffold(decl_name="c_syn")
    variant = SyndromeMeasurementVariant(
        name="v", circuit=circuit, registers=registers,
        fault_tolerant=False, syndrome_cregs=syndrome_cregs)
    assert [decl.name for decl in variant.syndrome_cregs] == ["c_syn"]


def test_syndrome_measurement_rejects_absent_readout_fields() -> None:
    """A syndrome measurement carrying neither readout field is rejected with ``ValueError``."""
    circuit, _syndrome_cregs, registers = syndrome_scaffold()
    with pytest.raises(ValueError):
        SyndromeMeasurementVariant(
            name="v", circuit=circuit, registers=registers, fault_tolerant=False)


# ---------------------------------------------------------------------------
# Readout declarations (both fields on every variant kind)
# ---------------------------------------------------------------------------


# The six concrete variant kinds, without their shared base.
_VARIANT_KINDS = [cls for cls in _VARIANT_CLASSES if cls is not OperationVariant]

# The readout fields every variant kind carries.
_READOUT_FIELDS = ("syndrome_cregs", "transversal_readout_cregs")

# The kinds whose readout declarations name an operand block.
_BLOCK_ADDRESSING_KINDS = (LogicalGateVariant, LogicalMeasurementVariant)


def _readout_variant_parts(cls: type[OperationVariant]) -> dict[str, Any]:
    """Constructor arguments of a ``cls`` variant filling two readout registers.

    ``c_checks`` holds one Z-parity check over both data qubits, read through
    a scratch ancilla in the shape of steane_7_1_3.qecx's syndrome extraction;
    ``c_read`` holds one bit per data qubit, each copied onto a scratch helper
    qubit and measured. The kind's own statements wrap the readouts: resets
    before them on a preparation or reset, a transversal ``s`` before them on a
    logical gate, the result measurement after them on a data or logical
    measurement. The readout fields are left to the caller.
    """
    qreg = QuantumRegister(2, "q_data")
    ancilla = QuantumRegister(1, "a_check")
    helper = QuantumRegister(2, "a_read")
    checks = ClassicalRegister(1, "c_checks")
    read = ClassicalRegister(2, "c_read")
    circuit = QuantumCircuit(qreg, ancilla, helper, checks, read)
    registers = {
        qreg: data_block_decl(size=2, block_index=0 if cls in _BLOCK_ADDRESSING_KINDS else None),
        ancilla: DynamicRegisterDecl(scope=RegisterScope.SCRATCH, size=1),
        helper: DynamicRegisterDecl(scope=RegisterScope.SCRATCH, size=2),
        checks: DynamicRegisterDecl(scope=RegisterScope.OUTPUT, size=1),
        read: DynamicRegisterDecl(scope=RegisterScope.OUTPUT, size=2),
    }
    kind_fields: dict[str, Any] = {}
    if cls in (StatePreparationVariant, ResetVariant):
        circuit.reset(qreg)
        kind_fields = {"state": "00"}
    if cls is LogicalGateVariant:
        circuit.s(qreg)
        kind_fields = {"gate": "s", "operands": (Operand(block=0, logical_qubit=0),)}
    circuit.reset(ancilla)
    circuit.cx(qreg[0], ancilla[0])
    circuit.cx(qreg[1], ancilla[0])
    circuit.measure(ancilla[0], checks[0])
    circuit.reset(helper)
    circuit.cx(qreg, helper)
    circuit.measure(helper, read)
    if cls is DataMeasurementVariant:
        result = ClassicalRegister(2, "c_data")
        circuit.add_register(result)
        circuit.measure(qreg, result)
        registers[result] = DynamicRegisterDecl(scope=RegisterScope.OUTPUT, size=2)
        kind_fields = {"basis": MeasurementBasis.Z, "result_creg": result}
    if cls is LogicalMeasurementVariant:
        result_ancilla = QuantumRegister(1, "a_result")
        result = ClassicalRegister(1, "c_meas")
        circuit.add_register(result_ancilla)
        circuit.add_register(result)
        circuit.reset(result_ancilla)
        circuit.cx(qreg[0], result_ancilla[0])
        circuit.measure(result_ancilla[0], result[0])
        registers[result_ancilla] = DynamicRegisterDecl(scope=RegisterScope.SCRATCH, size=1)
        registers[result] = DynamicRegisterDecl(scope=RegisterScope.OUTPUT, size=1)
        kind_fields = {
            "observable": PauliProductOperator.from_big_endian("Z"),
            "operands": (Operand(block=0, logical_qubit=0),),
            "result_creg": result,
        }
    return {"name": "v", "circuit": circuit, "registers": registers, "fault_tolerant": False,
            **kind_fields}


def _readout_decls(cls: type[OperationVariant]) -> tuple[SyndromeCregDecl, TransversalReadoutCregDecl]:
    """The ``c_checks`` and ``c_read`` declarations of a ``cls`` variant, with the keys its kind requires.

    Declarations on a logical gate or logical measurement name operand block
    0; declarations on a reset take the exit frame.
    """
    block_index = 0 if cls in _BLOCK_ADDRESSING_KINDS else None
    frame = CheckFrame.EXIT if cls is ResetVariant else None
    return (
        SyndromeCregDecl(name="c_checks", source=SyndromeSource.H_Z,
                         block_index=block_index, frame=frame),
        TransversalReadoutCregDecl(name="c_read", source=SyndromeSource.H_Z,
                                   block_index=block_index, frame=frame),
    )


def _readout_variant(
        cls: type[OperationVariant], *,
        syndrome_cregs: Sequence[SyndromeCregDecl] | None,
        transversal_readout_cregs: Sequence[TransversalReadoutCregDecl] | None) -> OperationVariant:
    """A ``cls`` variant from ``_readout_variant_parts`` declaring the given readouts, both passed as given."""
    return cls(**_readout_variant_parts(cls), syndrome_cregs=syndrome_cregs,
               transversal_readout_cregs=transversal_readout_cregs)


@pytest.mark.parametrize("cls", _VARIANT_CLASSES, ids=lambda c: c.__name__)
def test_variant_readout_fields_default_to_absent(cls: type) -> None:
    """Every variant kind carries both readout fields, each defaulting to ``None`` (absent).

    A kind redeclaring either field without a default would make it required
    on that kind, so a syndrome measurement could not omit ``syndrome_cregs``.
    """
    defaults = {f.name: f.default for f in dataclasses.fields(cls) if f.name in _READOUT_FIELDS}
    assert defaults == dict.fromkeys(_READOUT_FIELDS)


@pytest.mark.parametrize("cls", _VARIANT_CLASSES, ids=lambda c: c.__name__)
def test_variant_readout_fields_hash_surface(cls: type) -> None:
    """Both readout fields take part in every variant kind's hash.

    Both hold tuples of declarations, which are hashable. A field's hash
    participation follows its ``hash`` flag, or its ``compare`` flag when
    ``hash`` is unset.
    """
    hashed = {
        f.name for f in dataclasses.fields(cls)
        if (f.compare if f.hash is None else f.hash)
    }
    assert set(_READOUT_FIELDS) <= hashed


@pytest.mark.parametrize("field_name", _READOUT_FIELDS)
@pytest.mark.parametrize("cls", _VARIANT_KINDS, ids=lambda c: c.__name__)
def test_variant_readout_field_list_is_stored_as_tuple(cls: type, field_name: str) -> None:
    """A readout field given as a list is stored as a tuple; the variant equals and hashes as one given the tuple.

    A variant keeping the list would be unhashable, would compare unequal to
    the same declarations given as a tuple, and would show a later change to
    the caller's list. The other field carries one declaration on both
    variants.
    """
    syndrome_decl, transversal_decl = _readout_decls(cls)
    given = {"syndrome_cregs": [syndrome_decl], "transversal_readout_cregs": [transversal_decl]}
    as_list = list(given[field_name])
    from_list = _readout_variant(cls, **{**given, field_name: as_list})
    from_tuple = _readout_variant(cls, **{**given, field_name: tuple(as_list)})
    as_list.clear()
    assert getattr(from_list, field_name) == tuple(given[field_name])
    assert isinstance(getattr(from_list, field_name), tuple)
    assert from_list == from_tuple
    assert hash(from_list) == hash(from_tuple)


@pytest.mark.parametrize("field_name", _READOUT_FIELDS)
@pytest.mark.parametrize("cls", _VARIANT_KINDS, ids=lambda c: c.__name__)
def test_variant_readout_field_absent_differs_from_empty(cls: type, field_name: str) -> None:
    """A readout field given as ``None`` stays ``None``, one given empty stays empty, and the two variants differ.

    Absent and empty differ in meaning (an empty field declares no readout,
    and on a data measurement replaces the implied one), so both are stored as
    given and take part in equality. The other field carries one declaration
    on both variants. An implementation normalizing an empty field to
    ``None``, or ``None`` to an empty one, makes the variants equal.
    """
    syndrome_decl, transversal_decl = _readout_decls(cls)
    given = {"syndrome_cregs": [syndrome_decl], "transversal_readout_cregs": [transversal_decl]}
    absent = _readout_variant(cls, **{**given, field_name: None})
    empty = _readout_variant(cls, **{**given, field_name: []})
    assert getattr(absent, field_name) is None
    assert getattr(empty, field_name) is not None and len(getattr(empty, field_name)) == 0
    assert absent != empty


@pytest.mark.parametrize("field_name", _READOUT_FIELDS)
@pytest.mark.parametrize("cls", _VARIANT_KINDS, ids=lambda c: c.__name__)
def test_variant_readout_field_content_takes_part_in_equality(cls: type, field_name: str) -> None:
    """Variants differing only in one readout field's declarations compare unequal."""
    syndrome_decl, transversal_decl = _readout_decls(cls)
    given = {"syndrome_cregs": [syndrome_decl], "transversal_readout_cregs": [transversal_decl]}
    changed = dataclasses.replace(given[field_name][0], indices=(0,))
    assert _readout_variant(cls, **given) != _readout_variant(cls, **{**given, field_name: [changed]})


# The ways a readout declaration can fail to name an output-scoped register
# of its variant.
_READOUT_NAME_PROBLEMS = ("undeclared", "scratch")

_READOUT_FIELDS = ("syndrome_cregs", "transversal_readout_cregs")


def _unbound_readout_variant(cls: type[OperationVariant], field_name: str, problem: str) -> OperationVariant:
    """A ``cls`` variant whose one ``field_name`` declaration names no output-scoped register.

    ``problem`` ``"undeclared"`` renames the declaration to a register the
    circuit lacks; ``"scratch"`` keeps the name and turns the named
    register's declaration scratch-scoped.
    """
    parts = _readout_variant_parts(cls)
    syndrome_decl, transversal_decl = _readout_decls(cls)
    decl = {"syndrome_cregs": syndrome_decl, "transversal_readout_cregs": transversal_decl}[field_name]
    if problem == "undeclared":
        decl = dataclasses.replace(decl, name="no_such_creg")
    else:
        registers = parts["registers"]
        creg = next(register for register in registers if register.name == decl.name)
        registers[creg] = DynamicRegisterDecl(scope=RegisterScope.SCRATCH, size=creg.size)
    return cls(**parts, **{field_name: (decl,)})


@pytest.mark.parametrize("problem", _READOUT_NAME_PROBLEMS)
@pytest.mark.parametrize("cls", _VARIANT_KINDS, ids=lambda c: c.__name__)
@pytest.mark.parametrize("field_name", _READOUT_FIELDS)
def test_variant_rejects_readout_creg_not_output_scoped(field_name: str, cls: type, problem: str) -> None:
    """A readout declaration of either field naming no output-scoped register is rejected on every kind.

    A name check left on ``SyndromeMeasurementVariant`` constructs the other
    five kinds; one reading ``syndrome_cregs`` only constructs every
    transversal case; one testing only that the register exists constructs
    the scratch cases.
    """
    with pytest.raises(ValueError):
        _unbound_readout_variant(cls, field_name, problem)


# One kind and readouts-fixture entry per readout field for the engine
# agreement: (variant class, kind, key, variant name, rule).
_READOUT_NAME_AGREEMENT = {
    "syndrome_cregs": (StatePreparationVariant, "state_preparation", "0", "reset_and_project", _SYN_CREG_NAME),
    "transversal_readout_cregs": (LogicalGateVariant, "logical_gates", "s", "teleported", _TRO_CREG_NAME),
}


@pytest.mark.parametrize("field_name", _READOUT_FIELDS)
def test_readout_creg_name_check_agrees_with_engine(readouts_qecx_dict: dict, field_name: str) -> None:
    """The typed name check of each readout field and the engine reject an undeclared name under one rule id.

    The typed build and the document mutation both name a register the
    variant lacks; the engine flags it under ``SYN_CREG_NAME`` for
    ``syndrome_cregs`` and ``TRO_CREG_NAME`` for
    ``transversal_readout_cregs``.
    """
    cls, kind, key, variant_name, rule = _READOUT_NAME_AGREEMENT[field_name]

    def mutate(d: dict) -> None:
        readouts_variant(d, kind, key, variant_name)[field_name][0]["name"] = "no_such_creg"

    assert_construction_engine_agreement(
        lambda: _unbound_readout_variant(cls, field_name, "undeclared"),
        readouts_qecx_dict, mutate, rule)


# The ways a readout register can be declared more than once: twice in
# syndrome_cregs, or in both readout fields.
_READOUT_REDECLARATIONS = ("syndrome_twice", "both_fields")


def _redeclared_readout_variant(cls: type[OperationVariant], redeclaration: str) -> OperationVariant:
    """A ``cls`` variant declaring one readout register more than once.

    ``redeclaration`` ``"syndrome_twice"`` names ``c_checks`` in two
    ``syndrome_cregs`` entries; ``"both_fields"`` names ``c_read`` in
    ``syndrome_cregs`` as well as in ``transversal_readout_cregs``.
    """
    syndrome_decl, transversal_decl = _readout_decls(cls)
    if redeclaration == "syndrome_twice":
        return _readout_variant(cls, syndrome_cregs=(syndrome_decl, syndrome_decl), transversal_readout_cregs=None)
    return _readout_variant(
        cls, syndrome_cregs=(dataclasses.replace(syndrome_decl, name=transversal_decl.name),),
        transversal_readout_cregs=(transversal_decl,))


@pytest.mark.parametrize("cls", _VARIANT_KINDS, ids=lambda c: c.__name__)
@pytest.mark.parametrize("redeclaration", _READOUT_REDECLARATIONS)
def test_variant_rejects_readout_register_declared_twice(redeclaration: str, cls: type) -> None:
    """A register named in two ``syndrome_cregs`` entries, or in both readout fields, is rejected on every kind.

    Each declaration names an output-scoped register of the variant, so the
    name check passes. A uniqueness check left on
    ``SyndromeMeasurementVariant`` constructs the other five kinds; one
    comparing entries within one field only constructs the both-fields
    cases.
    """
    with pytest.raises(ValueError):
        _redeclared_readout_variant(cls, redeclaration)


def test_variant_accepts_transversal_readout_register_in_two_entries() -> None:
    """A register named by two ``transversal_readout_cregs`` entries over disjoint rows of one source constructs.

    A uniqueness check run over both readout fields, rather than over
    ``syndrome_cregs`` alone, rejects it.
    """
    _syndrome_decl, transversal_decl = _readout_decls(DataMeasurementVariant)
    decls = (dataclasses.replace(transversal_decl, indices=(0,)), dataclasses.replace(transversal_decl, indices=(1,)))
    _readout_variant(DataMeasurementVariant, syndrome_cregs=None, transversal_readout_cregs=decls)


# One kind and readouts-fixture variant per redeclaration for the engine
# agreement: (variant class, kind, key, variant name, rule).
_READOUT_REDECLARATION_AGREEMENT = {
    "syndrome_twice": (StatePreparationVariant, "state_preparation", "0", "reset_and_project", _SYN_CREG_UNIQUE),
    "both_fields": (LogicalGateVariant, "logical_gates", "s", "teleported", _READOUT_ONE_FIELD),
}


@pytest.mark.parametrize("redeclaration", _READOUT_REDECLARATIONS)
def test_readout_redeclaration_check_agrees_with_engine(readouts_qecx_dict: dict, redeclaration: str) -> None:
    """The typed redeclaration checks and the engine reject a register declared twice under one rule id.

    The typed build and the document mutation both declare one register a
    second time: in ``syndrome_cregs`` again (``SYN_CREG_UNIQUE``), or in
    ``syndrome_cregs`` beside its ``transversal_readout_cregs`` entry
    (``READOUT_ONE_FIELD``).
    """
    cls, kind, key, variant_name, rule = _READOUT_REDECLARATION_AGREEMENT[redeclaration]

    def mutate(d: dict) -> None:
        variant = readouts_variant(d, kind, key, variant_name)
        if redeclaration == "syndrome_twice":
            variant["syndrome_cregs"].append(dict(variant["syndrome_cregs"][0]))
        else:
            variant["syndrome_cregs"] = [dict(variant["transversal_readout_cregs"][0])]

    assert_construction_engine_agreement(
        lambda: _redeclared_readout_variant(cls, redeclaration),
        readouts_qecx_dict, mutate, rule)


# Changes to the kind's c_read declaration giving two declarations of one
# register that conflict: a check of H_Z declared twice (a row in both, or an
# absent indices naming every row), or disjoint rows read through different
# qubits.
_SHARED_REGISTER_CONFLICTS = {
    "common_row": ({"indices": (0, 1)}, {"indices": (1,)}),
    "absent_indices": ({}, {"indices": (1,)}),
    "qubits_reordered": ({"indices": (0,), "qubits": (0, 1)}, {"indices": (1,), "qubits": (1, 0)}),
}


def _shared_register_variant(
        cls: type[OperationVariant], earlier_change: dict[str, Any], later_change: dict[str, Any]) -> OperationVariant:
    """A ``cls`` variant naming ``c_read`` in two transversal readout declarations, the kind's declaration with each change."""
    _syndrome_decl, transversal_decl = _readout_decls(cls)
    decls = tuple(dataclasses.replace(transversal_decl, **change) for change in (earlier_change, later_change))
    return _readout_variant(cls, syndrome_cregs=None, transversal_readout_cregs=decls)


@pytest.mark.parametrize("cls", _VARIANT_KINDS, ids=lambda c: c.__name__)
@pytest.mark.parametrize("conflict", list(_SHARED_REGISTER_CONFLICTS), ids=list(_SHARED_REGISTER_CONFLICTS))
def test_variant_rejects_conflicting_transversal_readouts_of_one_register(conflict: str, cls: type) -> None:
    """Two declarations naming one register are rejected on every kind when they declare a check twice or read different qubits.

    Each declaration on its own constructs, and both carry the keys the kind
    requires. A check left on ``SyndromeMeasurementVariant`` constructs the
    other five kinds; one reading an absent ``indices`` as no row constructs
    the ``absent_indices`` cases; one comparing ``qubits`` as sets constructs
    the ``qubits_reordered`` cases.
    """
    with pytest.raises(ValueError):
        _shared_register_variant(cls, *_SHARED_REGISTER_CONFLICTS[conflict])


@pytest.mark.parametrize(
    ("earlier_change", "later_change"),
    [({"indices": (0,)}, {"indices": (1,), "qubits": (0, 1)}), ({}, {"indices": ()})],
    ids=["absent_and_identity_qubits", "every_row_and_no_row"])
def test_variant_accepts_agreeing_transversal_readouts_of_one_register(
        earlier_change: dict[str, Any], later_change: dict[str, Any]) -> None:
    """Two declarations naming one register construct when they declare no check twice and read the same qubits, however written.

    An absent ``qubits`` reads bit ``i`` from block qubit ``i``, the reading
    the identity ``(0, 1)`` on the 2-bit register states; an empty
    ``indices`` declares no row, so beside an absent one, which declares
    every row, no check is declared twice. A check comparing ``qubits`` as written rejects
    the first case; one treating an absent ``indices`` as overlapping every
    declaration of its source rejects the second.
    """
    _shared_register_variant(DataMeasurementVariant, earlier_change, later_change)


def test_logical_gate_rejects_transversal_readouts_of_one_register_naming_two_blocks() -> None:
    """Two declarations naming one register are rejected when they name different operand blocks.

    The gate's two 1-qubit blocks carry the labels 0 and 1, and the
    register's one bit copies the control qubit, block 0, onto a helper
    after the CX, in the shape of ``_readout_variant_parts``'s ``c_read``;
    the CX leaves the control's Z value unchanged, so the default entry
    frame holds. The declarations read disjoint rows; both naming block 0
    constructs, so the refusal comes from the differing ``block_index``
    alone, which every operand label admits. A check ignoring
    ``block_index`` constructs both.
    """
    def build(block_indices: tuple[int, int]) -> LogicalGateVariant:
        circuit, registers = _two_block_gate_parts(ctrl_block_index=0)
        control = next(register for register in registers if register.name == "q_data_ctrl")
        helper = QuantumRegister(1, "a_read")
        read = ClassicalRegister(1, "c_read")
        circuit.add_register(helper)
        circuit.add_register(read)
        circuit.reset(helper)
        circuit.cx(control[0], helper[0])
        circuit.measure(helper[0], read[0])
        registers[helper] = DynamicRegisterDecl(scope=RegisterScope.SCRATCH, size=1)
        registers[read] = DynamicRegisterDecl(scope=RegisterScope.OUTPUT, size=1)
        decls = tuple(
            TransversalReadoutCregDecl(name="c_read", source=SyndromeSource.H_Z, indices=(row,), block_index=block)
            for row, block in enumerate(block_indices))
        return LogicalGateVariant(
            name="v", circuit=circuit, registers=registers, fault_tolerant=False, gate="cx",
            operands=(Operand(block=0, logical_qubit=0), Operand(block=1, logical_qubit=0)),
            transversal_readout_cregs=decls)

    build((0, 0))
    with pytest.raises(ValueError):
        build((0, 1))


# One typed conflict and readouts-fixture mutation per rule for the engine
# agreement: (conflict, changes to the teleported gate's c_gate entry, one per
# entry of the mutated field).
_SHARED_REGISTER_AGREEMENT = {
    _TRO_CHECK_UNIQUE: ("common_row", ({"indices": [0, 1]}, {"indices": [1, 2]})),
    _TRO_SHARED_REGISTER: (
        "qubits_reordered",
        ({"indices": [0], "qubits": [0, 1, 2, 3, 4, 5, 6]}, {"indices": [1], "qubits": [6, 5, 4, 3, 2, 1, 0]})),
}


@pytest.mark.parametrize("rule", list(_SHARED_REGISTER_AGREEMENT), ids=list(_SHARED_REGISTER_AGREEMENT))
def test_shared_register_check_agrees_with_engine(readouts_qecx_dict: dict, rule: str) -> None:
    """The typed checks on two declarations naming one register and the engine reject the same conflict under one rule id.

    The typed build and the document mutation both name one register in two
    declarations: declaring a check twice (``TRO_CHECK_UNIQUE``), or
    declaring disjoint rows read through reordered qubits
    (``TRO_SHARED_REGISTER``).
    """
    conflict, entry_changes = _SHARED_REGISTER_AGREEMENT[rule]

    def mutate(d: dict) -> None:
        entries = readouts_variant(d, "logical_gates", "s", "teleported")["transversal_readout_cregs"]
        entries[:] = [{**entries[0], **change} for change in entry_changes]

    assert_construction_engine_agreement(
        lambda: _shared_register_variant(LogicalGateVariant, *_SHARED_REGISTER_CONFLICTS[conflict]),
        readouts_qecx_dict, mutate, rule)


# The kinds whose readout declarations carry no block_index.
_SINGLE_BLOCK_KINDS = [cls for cls in _VARIANT_KINDS if cls not in _BLOCK_ADDRESSING_KINDS]


def _readout_variant_with(cls: type[OperationVariant], field_name: str, **changes: Any) -> OperationVariant:
    """A ``cls`` variant whose one readout declaration, in ``field_name``, is the kind's declaration with ``changes``.

    The declaration starts from ``_readout_decls``, which carries the keys
    the kind requires; the other readout field is absent.
    """
    syndrome_decl, transversal_decl = _readout_decls(cls)
    decl = {"syndrome_cregs": syndrome_decl, "transversal_readout_cregs": transversal_decl}[field_name]
    fields: dict[str, Any] = {name: None for name in _READOUT_FIELDS}
    fields[field_name] = (dataclasses.replace(decl, **changes),)
    return _readout_variant(cls, **fields)


@pytest.mark.parametrize("cls", _BLOCK_ADDRESSING_KINDS, ids=lambda c: c.__name__)
@pytest.mark.parametrize("field_name", _READOUT_FIELDS)
def test_variant_rejects_readout_without_block_index_on_logical_addressing_kind(field_name: str, cls: type) -> None:
    """A readout declaration of either field without ``block_index`` is rejected on both logical-addressing kinds.

    A check left on one kind or one field constructs the other cases.
    """
    with pytest.raises(ValueError):
        _readout_variant_with(cls, field_name, block_index=None)


@pytest.mark.parametrize("cls", _SINGLE_BLOCK_KINDS, ids=lambda c: c.__name__)
@pytest.mark.parametrize("field_name", _READOUT_FIELDS)
def test_variant_rejects_readout_block_index_on_single_block_kind(field_name: str, cls: type) -> None:
    """A readout declaration of either field carrying ``block_index`` is rejected on the four single-block kinds.

    The ``block_index`` is ``0``, a valid label on a logical-addressing kind.
    A check left on ``SyndromeMeasurementVariant``, or on one field,
    constructs the other cases.
    """
    with pytest.raises(ValueError):
        _readout_variant_with(cls, field_name, block_index=0)


@pytest.mark.parametrize("cls", _BLOCK_ADDRESSING_KINDS, ids=lambda c: c.__name__)
@pytest.mark.parametrize("field_name", _READOUT_FIELDS)
def test_variant_rejects_readout_block_index_matching_no_operand(field_name: str, cls: type) -> None:
    """A readout declaration of either field whose ``block_index`` is no operand's ``block`` label is rejected.

    The operands carry the one label ``0`` and the declaration names ``5``.
    A check testing only that ``block_index`` is set constructs every case.
    """
    with pytest.raises(ValueError):
        _readout_variant_with(cls, field_name, block_index=5)


def test_logical_gate_accepts_readout_block_index_naming_a_nonzero_operand_label() -> None:
    """Readout declarations whose ``block_index`` equals the operand label ``3`` of a one-operand gate construct.

    A label is matched as a value, not as a position in ``operands``: a
    check reading ``block_index`` as an operand position, or comparing it
    with ``0``, rejects the label ``3`` of the single operand.
    """
    parts = _readout_variant_parts(LogicalGateVariant)
    registers = parts["registers"]
    data_register = next(register for register in registers if register.name == "q_data")
    registers[data_register] = data_block_decl(size=2, block_index=3)
    parts["operands"] = (Operand(block=3, logical_qubit=0),)
    syndrome_decl, transversal_decl = (
        dataclasses.replace(decl, block_index=3) for decl in _readout_decls(LogicalGateVariant))
    LogicalGateVariant(**parts, syndrome_cregs=(syndrome_decl,), transversal_readout_cregs=(transversal_decl,))


@pytest.mark.parametrize("field_name", _READOUT_FIELDS)
def test_reset_rejects_readout_without_frame(field_name: str) -> None:
    """A readout declaration of either field without ``frame`` is rejected on a reset.

    The reset kind has no default frame. A check reading one field only
    constructs the other case.
    """
    with pytest.raises(ValueError):
        _readout_variant_with(ResetVariant, field_name, frame=None)


# One kind and readouts-fixture entry per rule for the engine agreement:
# (variant class, field, key change, kind, key, variant name). The change
# applies to the typed declaration and the document entry alike, a None
# value removing the key from the entry.
_READOUT_KIND_KEY_AGREEMENT = {
    _READOUT_BLOCK_INDEX_REQUIRED: (
        LogicalMeasurementVariant, "syndrome_cregs", {"block_index": None},
        "logical_measurement", "Z", "bare_ancilla_with_z_checks"),
    _READOUT_BLOCK_INDEX_FORBIDDEN: (
        SyndromeMeasurementVariant, "transversal_readout_cregs", {"block_index": 0},
        "syndrome_measurement", None, "steane_ec"),
    _READOUT_BLOCK_INDEX_OPERAND: (
        LogicalGateVariant, "transversal_readout_cregs", {"block_index": 5},
        "logical_gates", "s", "teleported"),
    _READOUT_FRAME_REQUIRED: (
        ResetVariant, "syndrome_cregs", {"frame": None},
        "reset", "0", "reset_and_project"),
}


@pytest.mark.parametrize("rule", list(_READOUT_KIND_KEY_AGREEMENT), ids=list(_READOUT_KIND_KEY_AGREEMENT))
def test_readout_kind_key_check_agrees_with_engine(readouts_qecx_dict: dict, rule: str) -> None:
    """The typed ``block_index`` and ``frame`` checks and the engine reject the same declaration under one rule id.

    The typed build and the document mutation make the same change to one
    readout declaration: ``block_index`` removed on a logical measurement
    (``READOUT_BLOCK_INDEX_REQUIRED``), added on a syndrome measurement
    (``READOUT_BLOCK_INDEX_FORBIDDEN``), or naming no operand block on a
    logical gate (``READOUT_BLOCK_INDEX_OPERAND``); ``frame`` removed on a
    reset (``READOUT_FRAME_REQUIRED``).
    """
    cls, field_name, change, kind, key, variant_name = _READOUT_KIND_KEY_AGREEMENT[rule]

    def mutate(d: dict) -> None:
        entry = readouts_variant(d, kind, key, variant_name)[field_name][0]
        for entry_key, value in change.items():
            if value is None:
                del entry[entry_key]
            else:
                entry[entry_key] = value

    assert_construction_engine_agreement(
        lambda: _readout_variant_with(cls, field_name, **change),
        readouts_qecx_dict, mutate, rule)


def _variant_with_creg_decls(
        cls: type[OperationVariant], decls: dict[str, tuple[RegisterScope, RegisterPurpose]],
        **readout_fields: Sequence[SyndromeCregDecl | TransversalReadoutCregDecl] | None) -> OperationVariant:
    """A ``cls`` variant from ``_readout_variant_parts`` redeclaring named classical registers, declaring the given readouts.

    ``decls`` maps a register name to the scope and purpose of its new
    declaration; ``readout_fields`` passes both readout fields as given.
    """
    parts = _readout_variant_parts(cls)
    registers = parts["registers"]
    for creg in [register for register in registers if register.name in decls]:
        scope, purpose = decls[creg.name]
        registers[creg] = DynamicRegisterDecl(scope=scope, size=creg.size, purpose=purpose)
    return cls(**parts, **readout_fields)


def _scratch_transversal_readout_variant(cls: type[OperationVariant]) -> OperationVariant:
    """A ``cls`` variant declaring ``c_read`` scratch-scoped with the transversal readout purpose, in no readout field.

    ``c_checks`` stands in ``syndrome_cregs``, so a syndrome measurement
    carries a readout field.
    """
    syndrome_decl, _transversal_decl = _readout_decls(cls)
    return _variant_with_creg_decls(
        cls, {"c_read": (RegisterScope.SCRATCH, RegisterPurpose.TRANSVERSAL_READOUT)},
        syndrome_cregs=(syndrome_decl,), transversal_readout_cregs=None)


@pytest.mark.parametrize("cls", _VARIANT_KINDS, ids=lambda c: c.__name__)
def test_variant_rejects_scratch_transversal_readout_creg(cls: type) -> None:
    """A scratch classical declaration carrying the transversal readout purpose is rejected on every kind.

    ``c_read`` is named in no readout field, so the readout name checks
    have nothing to refuse. A check left on ``SyndromeMeasurementVariant``
    constructs the other five kinds; one reading the syndrome purpose only,
    or only registers a readout field names, constructs every kind.
    """
    with pytest.raises(ValueError):
        _scratch_transversal_readout_variant(cls)


def test_variant_accepts_output_transversal_readout_creg_named_in_no_field() -> None:
    """An output-scoped classical declaration carrying the transversal readout purpose constructs without a field naming it.

    The purpose is neither reserved to readout registers nor required on
    them; a check requiring a register carrying it to be named in
    ``transversal_readout_cregs`` rejects this variant.
    """
    syndrome_decl, _transversal_decl = _readout_decls(SyndromeMeasurementVariant)
    variant = _variant_with_creg_decls(
        SyndromeMeasurementVariant, {"c_read": (RegisterScope.OUTPUT, RegisterPurpose.TRANSVERSAL_READOUT)},
        syndrome_cregs=(syndrome_decl,), transversal_readout_cregs=None)
    assert variant.transversal_readout_cregs is None


def test_transversal_readout_scope_check_agrees_with_engine(readouts_qecx_dict: dict) -> None:
    """The typed scope check and the engine reject a scratch register carrying the transversal readout purpose under one rule id.

    The typed build and the document mutation both declare a scratch
    register with that purpose, named in no readout field, on a syndrome
    measurement.
    """
    def mutate(d: dict) -> None:
        variant = readouts_variant(d, "syndrome_measurement", None, "sequential")
        variant["cregs"]["c_scr"] = {"scope": "scratch", "size": 2, "purpose": "transversal_readout"}
        variant["qasm"] = variant["qasm"].replace("bit[3] c_x_syndrome;", "bit[3] c_x_syndrome;\nbit[2] c_scr;")

    assert_construction_engine_agreement(
        lambda: _scratch_transversal_readout_variant(SyndromeMeasurementVariant),
        readouts_qecx_dict, mutate, _REG_DYNAMIC_TRANSVERSAL_READOUT_SCOPE)


# Per readout field, the purpose of the other field, which a register the
# field names does not carry.
_CROSSED_PURPOSES = {
    "syndrome_cregs": RegisterPurpose.TRANSVERSAL_READOUT,
    "transversal_readout_cregs": RegisterPurpose.SYNDROME,
}


def _crossed_purpose_variant(cls: type[OperationVariant], field_name: str) -> OperationVariant:
    """A ``cls`` variant whose one ``field_name`` declaration names an output register carrying the other field's purpose."""
    syndrome_decl, transversal_decl = _readout_decls(cls)
    decl = {"syndrome_cregs": syndrome_decl, "transversal_readout_cregs": transversal_decl}[field_name]
    fields: dict[str, Any] = {name: None for name in _READOUT_FIELDS}
    fields[field_name] = (decl,)
    return _variant_with_creg_decls(
        cls, {decl.name: (RegisterScope.OUTPUT, _CROSSED_PURPOSES[field_name])}, **fields)


@pytest.mark.parametrize("cls", _VARIANT_KINDS, ids=lambda c: c.__name__)
@pytest.mark.parametrize("field_name", _READOUT_FIELDS)
def test_variant_rejects_readout_register_carrying_the_other_fields_purpose(field_name: str, cls: type) -> None:
    """A readout declaration naming a register that carries the other field's purpose is rejected on every kind.

    The register is output-scoped, so the name check passes. A check left
    on ``SyndromeMeasurementVariant`` constructs the other five kinds; one
    covering one field only constructs every case of the other.
    """
    with pytest.raises(ValueError):
        _crossed_purpose_variant(cls, field_name)


def test_variant_accepts_readout_registers_carrying_their_own_fields_purpose() -> None:
    """Readout registers carrying the purpose of the field naming them construct.

    ``c_checks`` carries the syndrome purpose in ``syndrome_cregs`` and
    ``c_read`` the transversal readout purpose in
    ``transversal_readout_cregs``; a check comparing either purpose with the
    wrong field rejects this variant.
    """
    syndrome_decl, transversal_decl = _readout_decls(DataMeasurementVariant)
    variant = _variant_with_creg_decls(
        DataMeasurementVariant,
        {"c_checks": (RegisterScope.OUTPUT, RegisterPurpose.SYNDROME),
         "c_read": (RegisterScope.OUTPUT, RegisterPurpose.TRANSVERSAL_READOUT)},
        syndrome_cregs=(syndrome_decl,), transversal_readout_cregs=(transversal_decl,))
    assert variant.syndrome_cregs == (syndrome_decl,)


def test_readout_purpose_crossing_check_agrees_with_engine(readouts_qecx_dict: dict) -> None:
    """The typed purpose-crossing check and the engine reject a syndrome register carrying the other purpose under one rule id.

    The typed build and the document mutation both give the register a
    preparation names in ``syndrome_cregs`` the transversal readout purpose.
    """
    def mutate(d: dict) -> None:
        variant = readouts_variant(d, "state_preparation", "0", "reset_and_project")
        variant["cregs"][variant["syndrome_cregs"][0]["name"]]["purpose"] = "transversal_readout"

    assert_construction_engine_agreement(
        lambda: _crossed_purpose_variant(StatePreparationVariant, "syndrome_cregs"),
        readouts_qecx_dict, mutate, _READOUT_PURPOSE_CROSSED)


# The result register of each measurement kind built by _readout_variant_parts.
_RESULT_CREG_NAMES = {DataMeasurementVariant: "c_data", LogicalMeasurementVariant: "c_meas"}


@pytest.mark.parametrize(
    ("cls", "field_name"),
    [(DataMeasurementVariant, "syndrome_cregs"), (LogicalMeasurementVariant, "syndrome_cregs"),
     (LogicalMeasurementVariant, "transversal_readout_cregs")],
    ids=["data_measurement-syndrome", "logical_measurement-syndrome", "logical_measurement-transversal"])
def test_measurement_rejects_result_creg_in_a_readout_field_its_kind_excludes(cls: type, field_name: str) -> None:
    """A readout declaration naming the result register is rejected in a field its kind excludes.

    A data measurement's result register may stand in
    ``transversal_readout_cregs`` only; a logical measurement's stands in
    neither field. A check left on one kind or one field constructs the
    other cases.
    """
    with pytest.raises(ValueError):
        _readout_variant_with(cls, field_name, name=_RESULT_CREG_NAMES[cls])


def test_data_measurement_accepts_result_creg_in_transversal_readout_cregs() -> None:
    """A data measurement naming its result register in ``transversal_readout_cregs`` constructs.

    A check refusing the result register in either readout field rejects
    this variant.
    """
    variant = _readout_variant_with(DataMeasurementVariant, "transversal_readout_cregs", name="c_data")
    assert variant.transversal_readout_cregs[0].name == variant.result_creg.name


def test_result_creg_placement_check_agrees_with_engine(readouts_qecx_dict: dict) -> None:
    """The typed placement check and the engine reject a data result register in ``syndrome_cregs`` under one rule id.

    The document's ``direct`` variant moves its 7-bit result register from
    ``transversal_readout_cregs`` to ``syndrome_cregs`` over ``H_Z``, seven
    indices sizing the entry to the register.
    """
    def mutate(d: dict) -> None:
        variant = readouts_variant(d, "data_measurement", "Z", "direct")
        variant["transversal_readout_cregs"] = []
        variant["syndrome_cregs"] = [{"name": "c_data_meas", "source": "H_Z", "indices": [0, 1, 2, 0, 1, 2, 0]}]

    assert_construction_engine_agreement(
        lambda: _readout_variant_with(DataMeasurementVariant, "syndrome_cregs", name="c_data"),
        readouts_qecx_dict, mutate, _READOUT_RESULT_CREG)


# Readout bits written by measurements: a one-qubit data register q_data and a
# two-bit output register c_read, named by the one declaration of the field
# under test. Each fill writes the circuit; c_read[0] is always measured.

_ReadoutBitsFill = Callable[[QuantumCircuit, QuantumRegister, ClassicalRegister], None]


def _readout_bits_variant(fill: _ReadoutBitsFill, field_name: str) -> OperationVariant:
    """An ``OperationVariant`` whose one ``field_name`` declaration names ``c_read``, ``fill`` writing its circuit."""
    qreg = QuantumRegister(1, "q_data")
    read = ClassicalRegister(2, "c_read")
    circuit = QuantumCircuit(qreg, read)
    circuit.measure(qreg[0], read[0])
    fill(circuit, qreg, read)
    decl_type = SyndromeCregDecl if field_name == "syndrome_cregs" else TransversalReadoutCregDecl
    fields: dict[str, Any] = {name: None for name in _READOUT_FIELDS}
    fields[field_name] = (decl_type(name="c_read", source=SyndromeSource.H_Z),)
    return OperationVariant(
        name="v", circuit=circuit, fault_tolerant=False,
        registers={qreg: data_block_decl(size=1), read: DynamicRegisterDecl(scope=RegisterScope.OUTPUT, size=2)},
        **fields)


def _second_bit_unwritten(circuit: QuantumCircuit, qreg: QuantumRegister, read: ClassicalRegister) -> None:
    """Nothing writes ``c_read[1]``."""


def _second_bit_stored(circuit: QuantumCircuit, qreg: QuantumRegister, read: ClassicalRegister) -> None:
    """A classical store writes ``c_read[1]``."""
    circuit.store(read[1], expr.lift(True))


def _second_bit_measured_inside_nested_if_over_fresh_bits(
        circuit: QuantumCircuit, qreg: QuantumRegister, read: ClassicalRegister) -> None:
    """A measurement two if-else bodies deep writes ``c_read[1]``.

    Each body holds a qubit and a clbit of its own, each standing for the
    operation's bit at the same position: the outer body's first clbit for
    ``c_read[1]``, the inner body's second clbit for the outer body's
    first. The conditions read ``c_read[0]``, which both bodies carry.
    """
    inner = QuantumCircuit([Qubit(), read[0], Clbit()])
    inner.measure(0, 1)
    outer = QuantumCircuit([Qubit(), Clbit(), read[0]])
    outer.append(IfElseOp((read[0], True), inner), [outer.qubits[0]], [read[0], outer.clbits[0]])
    circuit.append(IfElseOp((read[0], True), outer), [qreg[0]], [read[1], read[0]])


# Readout registers holding a bit no measurement writes: (fill, field).
_UNMEASURED_READOUT_CASES = {
    "syndrome-unwritten": (_second_bit_unwritten, "syndrome_cregs"),
    "transversal-unwritten": (_second_bit_unwritten, "transversal_readout_cregs"),
    "transversal-stored": (_second_bit_stored, "transversal_readout_cregs"),
}


@pytest.mark.parametrize("case", list(_UNMEASURED_READOUT_CASES), ids=list(_UNMEASURED_READOUT_CASES))
def test_variant_rejects_readout_register_with_a_bit_no_measurement_writes(case: str) -> None:
    """A register named in either readout field with a bit no measurement writes is rejected.

    A check covering one field only constructs a case of the other; one
    counting any write constructs the stored case.
    """
    fill, field_name = _UNMEASURED_READOUT_CASES[case]
    with pytest.raises(ValueError):
        _readout_bits_variant(fill, field_name)


def test_variant_accepts_readout_bit_measured_only_inside_an_if() -> None:
    """A readout bit a measurement writes only inside a nested if-else body constructs.

    The bodies hold bits of their own, matched to their operation's bits by
    position. A check reading the top level only, or mapping each body's
    clbits onto its operation's clbits without composing the maps of the
    enclosing bodies, rejects this variant.
    """
    variant = _readout_bits_variant(_second_bit_measured_inside_nested_if_over_fresh_bits, "transversal_readout_cregs")
    assert variant.transversal_readout_cregs[0].name == "c_read"


def test_readout_bits_check_agrees_with_engine(readouts_qecx_dict: dict) -> None:
    """The typed bits check and the engine reject a transversal readout register with an unwritten bit under one rule id.

    The document mutation deletes the measurement writing ``c_check[3]`` in
    the logical measurement's ``encoded_helper`` variant.
    """
    def mutate(d: dict) -> None:
        variant = readouts_variant(d, "logical_measurement", "Z", "encoded_helper")
        variant["qasm"] = variant["qasm"].replace("c_check[3] = measure a_check[3];\n", "", 1)

    assert_construction_engine_agreement(
        lambda: _readout_bits_variant(_second_bit_unwritten, "transversal_readout_cregs"),
        readouts_qecx_dict, mutate, _READOUT_BITS_MEASURED)


@pytest.mark.parametrize("frame", [None, CheckFrame.EXIT], ids=["absent", "exit"])
def test_reset_from_state_preparation_copies_readouts_in_the_exit_frame(frame: CheckFrame | None) -> None:
    """Both readout fields of the preparation reach the derived reset, each declaration stating the exit frame.

    A declaration without ``frame`` takes the preparation's default, the
    exit frame, which the copy states; one stating ``CheckFrame.EXIT`` is
    copied as given; name, source and indices are unchanged. A derivation
    dropping the readouts, copying a frameless declaration as given (which
    the reset refuses), or refusing every stated frame fails here.
    """
    syndrome_decl, transversal_decl = _readout_decls(StatePreparationVariant)
    syndrome_decl = dataclasses.replace(syndrome_decl, indices=(0,), frame=frame)
    transversal_decl = dataclasses.replace(transversal_decl, frame=frame)
    prep = _readout_variant(
        StatePreparationVariant, syndrome_cregs=(syndrome_decl,), transversal_readout_cregs=(transversal_decl,))

    derived = ResetVariant.from_state_preparation(prep)

    assert derived.syndrome_cregs == (dataclasses.replace(syndrome_decl, frame=CheckFrame.EXIT),)
    assert derived.transversal_readout_cregs == (dataclasses.replace(transversal_decl, frame=CheckFrame.EXIT),)


@pytest.mark.parametrize("field_name", _READOUT_FIELDS)
def test_reset_from_state_preparation_rejects_entry_frame_readout(field_name: str) -> None:
    """A preparation readout declared in the entry frame, in either field, is refused with ``ValueError``.

    The declaration names checks of the preparation's physical |0⟩ input,
    which a reset's arbitrary entering state does not share. A derivation
    copying it as given, or restating it in the exit frame, constructs the
    reset.
    """
    prep = _readout_variant_with(StatePreparationVariant, field_name, frame=CheckFrame.ENTRY)
    with pytest.raises(ValueError):
        ResetVariant.from_state_preparation(prep)


def test_reset_from_state_preparation_keeps_absent_and_empty_readout_fields() -> None:
    """An absent readout field of the preparation stays ``None`` on the derived reset, and an empty one stays empty.

    A derivation normalizing an empty field to ``None``, or ``None`` to an
    empty field, fails here.
    """
    prep = _readout_variant(StatePreparationVariant, syndrome_cregs=(), transversal_readout_cregs=None)

    derived = ResetVariant.from_state_preparation(prep)

    assert derived.syndrome_cregs == ()
    assert derived.transversal_readout_cregs is None
