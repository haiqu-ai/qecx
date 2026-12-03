"""
condition_profile.py

Recognition of the conditional control flow that a variant circuit may carry.

The condition profile is the subset of qiskit control flow that the toolchain accepts in a
variant circuit: an if-else operation whose condition compares one classical bit against a
boolean or one classical register against an integer, whose condition bits each belong to
exactly one register of the circuit, and whose branches hold ordinary instructions and
further in-profile if-else operations. Outside it are loops, boxes and switches, conditions
given as classical expression trees, conditions on a register the circuit does not carry,
and conditions on a bit that no register or several registers own. A construct out of
profile is reported wherever it sits, including inside an accepted branch.

The profile is defined over the parsed circuit rather than over QASM text, so every source
spelling that the QASM importer folds into an accepted condition tuple is in profile too:
a bare bit, a negated bit, equality or inequality against a boolean constant, and reversed
operands all arrive as the same bit-against-boolean pair.

Contents
--------
- ConditionProfileViolation: Kind of construct that falls outside the condition profile.
- ConditionProfileFinding: One out-of-profile construct together with its position in the circuit.
- find_condition_profile_violations: Report every out-of-profile construct of a circuit.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum

from beartype import beartype
from qiskit.circuit import ClassicalRegister, Clbit, ControlFlowOp, QuantumCircuit
from qiskit.circuit.classical import expr
from qiskit.circuit.controlflow import IfElseOp, condition_resources
from qiskit.circuit.exceptions import CircuitError


# Violation kinds

class ConditionProfileViolation(Enum):
    """Kind of construct that falls outside the condition profile.

    UNSUPPORTED_CONTROL_FLOW   - a control-flow operation other than an if-else: a loop, a box, or a switch.
    EXPRESSION_CONDITION       - an if-else condition given as a classical expression tree.
    UNSUPPORTED_CONDITION      - an if-else condition outside the bit-against-boolean and register-against-integer forms.
    UNREGISTERED_CONDITION_BIT - an if-else condition on a bit that belongs to no register of the circuit.
    SHARED_CONDITION_BIT       - an if-else condition on a bit that belongs to more than one register of the circuit.
    UNKNOWN_CONDITION_REGISTER - an if-else condition on a register that the circuit does not carry.
    """
    UNSUPPORTED_CONTROL_FLOW = "unsupported_control_flow"
    EXPRESSION_CONDITION = "expression_condition"
    UNSUPPORTED_CONDITION = "unsupported_condition"
    UNREGISTERED_CONDITION_BIT = "unregistered_condition_bit"
    SHARED_CONDITION_BIT = "shared_condition_bit"
    UNKNOWN_CONDITION_REGISTER = "unknown_condition_register"


# Findings

@beartype
@dataclass(frozen=True)
class ConditionProfileFinding:
    """One out-of-profile construct together with its position in the circuit.

    The position addresses the construct through the nesting of control-flow blocks:
    ``branch_path`` descends from the outermost circuit into the block that holds the
    construct, and ``instruction_index`` locates it there.

    Attributes:
        violation (ConditionProfileViolation): Which part of the profile the construct falls outside.
        operation_name (str): Name of the operation the finding is about, for example ``while_loop`` or ``if_else``.
        instruction_index (int): Position of the operation in the circuit or block that holds it.
        branch_path (tuple[tuple[int, int], ...]): One pair per enclosing control-flow operation,
            outermost first, pairing that operation's instruction index with the index of the
            block the descent entered. Empty for an operation of the circuit itself.
    """
    violation: ConditionProfileViolation
    operation_name: str
    instruction_index: int
    branch_path: tuple[tuple[int, int], ...] = ()

    @beartype
    def describe(self) -> str:
        """Return the construct as its operation name, its violation kind, and its position.

        The position reads outwards from the construct: its instruction index, then
        the block and instruction index of each enclosing control-flow operation, so
        that ``'while_loop' (unsupported_control_flow) at instruction 0 of block 1 of
        instruction 3`` names a loop in the else branch of the fourth instruction.

        Returns:
            str: One human-readable line; its wording is not a contract.
        """
        position = [f"instruction {self.instruction_index}"]
        for instruction_index, block_index in reversed(self.branch_path):
            position.append(f"block {block_index} of instruction {instruction_index}")
        return f"{self.operation_name!r} ({self.violation.value}) at {' of '.join(position)}"


# Recognition

@beartype
def find_condition_profile_violations(circuit: QuantumCircuit) -> tuple[ConditionProfileFinding, ...]:
    """Report every construct of ``circuit`` that falls outside the condition profile.

    An if-else operation yields at most one finding, about its condition; the operations of
    its branches are inspected in turn, so a construct out of profile inside an accepted
    branch is reported as well.

    Args:
        circuit (QuantumCircuit): Circuit to inspect, including the blocks of every
            control-flow operation it carries.

    Returns:
        tuple[ConditionProfileFinding, ...]: One finding per out-of-profile construct, in
        document order, an enclosing operation ahead of the contents of its blocks. Empty
        when the whole circuit is in profile.
    """
    return tuple(_walk(circuit, root=circuit, branch_path=()))


def _walk(
        circuit: QuantumCircuit,
        *,
        root: QuantumCircuit,
        branch_path: tuple[tuple[int, int], ...]) -> Iterator[ConditionProfileFinding]:
    """Yield the findings of ``circuit`` and of its control-flow blocks, outermost first."""
    for index, instruction in enumerate(circuit.data):
        operation = instruction.operation
        if not isinstance(operation, ControlFlowOp):
            continue
        if isinstance(operation, IfElseOp):
            violation = _condition_violation(operation.condition, root=root)
        else:
            violation = ConditionProfileViolation.UNSUPPORTED_CONTROL_FLOW
        if violation is not None:
            yield ConditionProfileFinding(
                violation=violation,
                operation_name=operation.name,
                instruction_index=index,
                branch_path=branch_path,
            )
        for block_index, block in enumerate(operation.blocks):
            yield from _walk(block, root=root, branch_path=branch_path + ((index, block_index),))


def _condition_violation(condition: object, *, root: QuantumCircuit) -> ConditionProfileViolation | None:
    """Return the first way one if-else condition leaves the profile, or ``None`` if it stays inside."""
    if isinstance(condition, expr.Expr):
        return ConditionProfileViolation.EXPRESSION_CONDITION
    # The condition attribute has a setter that validates nothing, so an operation inside a
    # circuit can carry any object at all.
    if not (isinstance(condition, tuple) and len(condition) == 2):
        return ConditionProfileViolation.UNSUPPORTED_CONDITION
    target, value = condition
    if isinstance(target, Clbit):
        # The importer produces a boolean; qiskit also admits an integer against a bit, and
        # 0 or 1 carries the same meaning, so only other values leave the profile.
        if not isinstance(value, int) or value not in (0, 1):
            return ConditionProfileViolation.UNSUPPORTED_CONDITION
    elif isinstance(target, ClassicalRegister):
        if not isinstance(value, int):
            return ConditionProfileViolation.UNSUPPORTED_CONDITION
        if target not in root.cregs:
            return ConditionProfileViolation.UNKNOWN_CONDITION_REGISTER
    else:
        return ConditionProfileViolation.UNSUPPORTED_CONDITION
    # Register membership resolves against the outermost circuit: a branch body carries its
    # enclosing circuit's bits but none of its registers.
    for clbit in condition_resources(condition).clbits:
        try:
            owning_registers = root.find_bit(clbit).registers
        except CircuitError:
            return ConditionProfileViolation.UNREGISTERED_CONDITION_BIT
        if not owning_registers:
            return ConditionProfileViolation.UNREGISTERED_CONDITION_BIT
        if len(owning_registers) > 1:
            return ConditionProfileViolation.SHARED_CONDITION_BIT
    return None
