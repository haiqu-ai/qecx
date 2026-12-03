"""
readout_bits.py

Recognition of the classical bits of a variant circuit that no measurement writes.

A bit is written when a measurement instruction stores its outcome there, at the circuit's
top level or inside a block of a control-flow operation at any depth of the nesting. The
judgement is made on the circuit as written: a bit measured only inside an if-else branch
counts as written. A condition reads its bits and writes none, and every instruction
other than a measurement, a classical store included, leaves the bits it names unwritten.

Contents
--------
- UnmeasuredRegister: One register holding bits that no measurement writes.
- find_unmeasured_bits: Report the registers holding bits that no measurement writes.
"""
from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass

from beartype import beartype
from qiskit.circuit import ClassicalRegister, Clbit, ControlFlowOp, QuantumCircuit


# Findings

@beartype
@dataclass(frozen=True)
class UnmeasuredRegister:
    """One register holding bits that no measurement writes.

    Attributes:
        register (ClassicalRegister): The register holding the unwritten bits.
        bit_indices (tuple[int, ...]): Increasing indices, within ``register``, of each bit
            that no measurement writes.
    """
    register: ClassicalRegister
    bit_indices: tuple[int, ...]

    @beartype
    def describe(self) -> str:
        """Return the register's name followed by each unwritten bit, as ``'c_check' (bits 3, 5)``.

        Returns:
            str: One human-readable line; its wording is not a contract.
        """
        noun = "bit" if len(self.bit_indices) == 1 else "bits"
        return f"{self.register.name!r} ({noun} {', '.join(map(str, self.bit_indices))})"


# Recognition

@beartype
def find_unmeasured_bits(
        circuit: QuantumCircuit, registers: Collection[ClassicalRegister]) -> tuple[UnmeasuredRegister, ...]:
    """Report each register of ``registers`` holding a bit that no measurement of ``circuit`` writes.

    Args:
        circuit (QuantumCircuit): Circuit fragment to inspect, including the blocks of
            every control-flow operation it carries.
        registers (Collection[ClassicalRegister]): The registers of ``circuit`` whose bits
            are inspected; a register absent from ``circuit`` yields no finding.

    Returns:
        tuple[UnmeasuredRegister, ...]: One finding per offending register, in the order
        of the circuit's register declarations. Empty when a measurement writes every bit
        of ``registers``.
    """
    measured: set[Clbit] = set()
    _record_measured_bits(circuit, {clbit: clbit for clbit in circuit.clbits}, measured=measured)
    findings: list[UnmeasuredRegister] = []
    for register in circuit.cregs:
        if register not in registers:
            continue
        indices = tuple(index for index, clbit in enumerate(register) if clbit not in measured)
        if indices:
            findings.append(UnmeasuredRegister(register=register, bit_indices=indices))
    return tuple(findings)


def _record_measured_bits(
        circuit: QuantumCircuit, clbit_map: Mapping[Clbit, Clbit], *, measured: set[Clbit]) -> None:
    """Add to ``measured`` the root circuit's bit standing for each bit a measurement of ``circuit`` writes.

    ``clbit_map`` maps each bit of ``circuit`` to the root circuit's bit it stands for.
    """
    for instruction in circuit.data:
        operation = instruction.operation
        if isinstance(operation, ControlFlowOp):
            # A block's bits correspond to the operation's bits by position.
            for block in operation.blocks:
                block_map = {
                    inner: clbit_map[outer] for inner, outer in zip(block.clbits, instruction.clbits)}
                _record_measured_bits(block, block_map, measured=measured)
        elif operation.name == "measure":
            measured.update(clbit_map[clbit] for clbit in instruction.clbits)
