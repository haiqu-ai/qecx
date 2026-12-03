"""
helper_reset.py

Recognition of the qubits of a variant circuit by whether a reset touches them first.

A quantum register a variant creates for itself carries no stated initial state, so each of
its qubits that the fragment touches is first touched by a reset instruction of the
circuit's top level. A touch is any instruction acting on the qubit other than a barrier:
gates, measurements, resets and delays alike. The first touch follows instruction order,
and inside a control-flow operation the order of its blocks, each block read in turn at any
depth of the nesting; a barrier is skipped wherever it sits. A first touch inside a
control-flow block counts as no reset, a reset included, since the block may not run. A
qubit the fragment never touches is not reported.

Contents
--------
- UnresetRegister: One register whose touched qubits are not all first touched by a top-level reset.
- find_unreset_qubits: Report the registers whose touched qubits are not all first touched by a top-level reset.
- find_reset_first_qubits: Return the qubits whose first touch is a top-level reset.
"""
from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass

from beartype import beartype
from qiskit.circuit import ControlFlowOp, QuantumCircuit, QuantumRegister, Qubit


# Findings

@beartype
@dataclass(frozen=True)
class UnresetRegister:
    """One register whose touched qubits are not all first touched by a top-level reset.

    Attributes:
        register (QuantumRegister): The register holding the offending qubits.
        qubit_indices (tuple[int, ...]): Increasing indices, within ``register``, of each
            qubit whose first touch is not a top-level reset.
    """
    register: QuantumRegister
    qubit_indices: tuple[int, ...]

    @beartype
    def describe(self) -> str:
        """Return the register's name followed by each offending qubit, as ``'a_cat' (qubits 0, 1)``.

        Returns:
            str: One human-readable line; its wording is not a contract.
        """
        noun = "qubit" if len(self.qubit_indices) == 1 else "qubits"
        return f"{self.register.name!r} ({noun} {', '.join(map(str, self.qubit_indices))})"


# Recognition

@beartype
def find_unreset_qubits(
        circuit: QuantumCircuit, registers: Collection[QuantumRegister]) -> tuple[UnresetRegister, ...]:
    """Report each register of ``registers`` holding a touched qubit whose first touch is not a top-level reset.

    Args:
        circuit (QuantumCircuit): Circuit fragment to inspect, including the blocks of
            every control-flow operation it carries.
        registers (Collection[QuantumRegister]): The registers of ``circuit`` whose qubits
            are inspected; a register absent from ``circuit`` yields no finding.

    Returns:
        tuple[UnresetRegister, ...]: One finding per offending register, in the order of
        the circuit's register declarations. Empty when every touched qubit of
        ``registers`` is first touched by a top-level reset.
    """
    first_touch_is_reset = _first_touches(circuit)
    findings: list[UnresetRegister] = []
    for register in circuit.qregs:
        if register not in registers:
            continue
        indices = tuple(
            index for index, qubit in enumerate(register)
            if first_touch_is_reset.get(qubit) is False)
        if indices:
            findings.append(UnresetRegister(register=register, qubit_indices=indices))
    return tuple(findings)


@beartype
def find_reset_first_qubits(circuit: QuantumCircuit) -> frozenset[Qubit]:
    """Return the qubits of ``circuit`` whose first touch is a top-level reset.

    Args:
        circuit (QuantumCircuit): Circuit fragment to inspect, including the blocks of
            every control-flow operation it carries.

    Returns:
        frozenset[Qubit]: The qubits of ``circuit`` first touched by a top-level reset.
    """
    return frozenset(qubit for qubit, is_reset in _first_touches(circuit).items() if is_reset)


def _first_touches(circuit: QuantumCircuit) -> dict[Qubit, bool]:
    """Map each touched qubit of ``circuit`` to whether its first touch is a top-level reset."""
    first_touch_is_reset: dict[Qubit, bool] = {}
    _record_first_touches(
        circuit, {qubit: qubit for qubit in circuit.qubits},
        inside_block=False, first_touch_is_reset=first_touch_is_reset)
    return first_touch_is_reset


def _record_first_touches(
        circuit: QuantumCircuit,
        qubit_map: Mapping[Qubit, Qubit],
        *,
        inside_block: bool,
        first_touch_is_reset: dict[Qubit, bool]) -> None:
    """Record, per root qubit not yet touched, whether its first touch in ``circuit`` is a top-level reset.

    ``qubit_map`` maps each qubit of ``circuit`` to the root circuit's qubit it stands for.
    """
    for instruction in circuit.data:
        operation = instruction.operation
        if operation.name == "barrier":
            continue
        if isinstance(operation, ControlFlowOp):
            # A block's qubits correspond to the operation's qubits by position.
            for block in operation.blocks:
                block_map = {
                    inner: qubit_map[outer] for inner, outer in zip(block.qubits, instruction.qubits)}
                _record_first_touches(
                    block, block_map, inside_block=True, first_touch_is_reset=first_touch_is_reset)
            continue
        is_top_level_reset = operation.name == "reset" and not inside_block
        for qubit in instruction.qubits:
            first_touch_is_reset.setdefault(qubit_map[qubit], is_top_level_reset)
