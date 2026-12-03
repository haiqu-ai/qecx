"""
boundary_barrier.py

Recognition of the barriers that open or close a variant circuit.

A variant circuit is one fragment of the physical circuit a consumer composes, and that
consumer inserts a barrier of its own between adjacent fragments, so a barrier at a
fragment's own end doubles the time-step marker there. The ends are read through control
flow: a fragment begins with a barrier when its first instruction is one or, that
instruction being a control-flow operation, when the first instruction of one of its blocks
is one, at any depth of the nesting; ending with a barrier is the same reading taken from
the other end. A block holding no instruction contributes no barrier of its own.

Contents
--------
- BoundaryBarrierPosition: End of a circuit fragment at which a barrier sits.
- find_boundary_barriers: Report the ends of a circuit at which a barrier sits.
"""
from __future__ import annotations

from enum import Enum

from beartype import beartype
from qiskit.circuit import ControlFlowOp, Operation, QuantumCircuit


# Positions

class BoundaryBarrierPosition(Enum):
    """End of a circuit fragment at which a barrier sits.

    BEGINS - a barrier opens the fragment, at its top level or inside a leading control-flow operation, at any depth.
    ENDS   - a barrier closes the fragment, at its top level or inside a trailing control-flow operation, at any depth.
    """
    BEGINS = "begins"
    ENDS = "ends"


# Recognition

@beartype
def find_boundary_barriers(circuit: QuantumCircuit) -> tuple[BoundaryBarrierPosition, ...]:
    """Report the ends of ``circuit`` at which a barrier sits, read through control flow.

    Both ends are reported independently; a circuit whose only instruction is a barrier is
    reported once, as opening the fragment.

    Args:
        circuit (QuantumCircuit): Circuit fragment to inspect, including the blocks of
            every control-flow operation it carries.

    Returns:
        tuple[BoundaryBarrierPosition, ...]: The positions at which a barrier bounds the
        fragment, the opening one first. Empty when neither end holds a barrier.
    """
    positions: list[BoundaryBarrierPosition] = []
    if _bounded_by_barrier(circuit, BoundaryBarrierPosition.BEGINS):
        positions.append(BoundaryBarrierPosition.BEGINS)
    # One position names a single top-level barrier.
    lone_barrier = len(circuit.data) == 1 and _is_barrier(circuit.data[0].operation)
    if _bounded_by_barrier(circuit, BoundaryBarrierPosition.ENDS) and not lone_barrier:
        positions.append(BoundaryBarrierPosition.ENDS)
    return tuple(positions)


def _bounded_by_barrier(circuit: QuantumCircuit, position: BoundaryBarrierPosition) -> bool:
    """True iff a barrier sits at the ``position`` end of ``circuit``, read through control flow.

    The blocks of a control-flow operation found at that end are read from the same end in
    turn.
    """
    if not circuit.data:
        return False
    index = 0 if position is BoundaryBarrierPosition.BEGINS else -1
    operation = circuit.data[index].operation
    if _is_barrier(operation):
        return True
    if isinstance(operation, ControlFlowOp):
        return any(_bounded_by_barrier(block, position) for block in operation.blocks)
    return False


def _is_barrier(operation: Operation) -> bool:
    """True iff ``operation`` is a barrier instruction."""
    return operation.name == "barrier"
