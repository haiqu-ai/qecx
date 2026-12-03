"""
test_boundary_barrier.py

Tests for qecx.validation.boundary_barrier (the ends of a circuit fragment at which
a barrier sits, read along every execution path).
"""
from __future__ import annotations

import pytest
from qiskit import QuantumCircuit, qasm3
from qiskit.circuit import ClassicalRegister, QuantumRegister

from qecx.validation.boundary_barrier import (
    BoundaryBarrierPosition,
    find_boundary_barriers,
)


BEGINS = BoundaryBarrierPosition.BEGINS
ENDS = BoundaryBarrierPosition.ENDS

# The declarations these fragments use: a data register and a condition register a fragment reads one bit of.
DECLARATIONS = "qubit[2] q;\nbit[1] c;"


def _parse(body: str) -> QuantumCircuit:
    """Parse one QASM fragment body under the shared declarations; skips the test when the importer is absent."""
    pytest.importorskip("qiskit_qasm3_import")
    return qasm3.loads(f'OPENQASM 3.0;\ninclude "stdgates.inc";\n{DECLARATIONS}\n{body}')


# Flat fragments

@pytest.mark.parametrize("body, expected", [
    pytest.param("x q[0];", (), id="no_barrier"),
    pytest.param("x q[0];\nbarrier q;\nz q[0];", (), id="interior_barrier"),
    pytest.param("barrier q;\nx q[0];", (BEGINS,), id="leading_barrier"),
    pytest.param("x q[0];\nbarrier q;", (ENDS,), id="trailing_barrier"),
    pytest.param("barrier q;\nx q[0];\nbarrier q;", (BEGINS, ENDS), id="barrier_at_both_ends"),
])
def test_flat_fragment_reports_its_bounding_barriers(
        body: str, expected: tuple[BoundaryBarrierPosition, ...]) -> None:
    """A fragment without control flow is bounded by its own first and last instructions."""
    assert find_boundary_barriers(_parse(body)) == expected


# Fragments carrying conditionals

@pytest.mark.parametrize("body, expected", [
    pytest.param("x q[0];\nif (c[0]) { z q[0]; barrier q; }", (ENDS,), id="trailing_branch_closes_with_a_barrier"),
    pytest.param("if (c[0]) { barrier q; z q[0]; }\nx q[0];", (BEGINS,), id="leading_branch_opens_with_a_barrier"),
    pytest.param("x q[0];\nif (c[0]) { z q[0]; barrier q; x q[0]; }", (), id="branch_with_an_interior_barrier"),
    pytest.param("if (c[0]) { barrier q; }", (BEGINS, ENDS), id="lone_branch_holding_only_a_barrier"),
    pytest.param(
        "x q[0];\nif (c[0]) { if (c[0]) { z q[0]; barrier q; } }",
        (ENDS,),
        id="nested_branch_closes_with_a_barrier",
    ),
    pytest.param(
        "x q[0];\nif (c[0]) { } else { z q[0]; barrier q; }",
        (ENDS,),
        id="empty_then_beside_a_barrier_closing_else",
    ),
    pytest.param(
        "x q[0];\nif (c[0]) { z q[0]; } else { x q[0]; }",
        (),
        id="both_branches_close_without_a_barrier",
    ),
])
def test_conditional_fragment_reports_the_barriers_bounding_a_path(
        body: str, expected: tuple[BoundaryBarrierPosition, ...]) -> None:
    """A branch body bounds the fragment on the path taking it, at any depth of nested branch bodies."""
    assert find_boundary_barriers(_parse(body)) == expected


# Degenerate fragments

def test_circuit_without_instructions_reports_no_position() -> None:
    """A fragment holding no instruction has no end for a barrier to sit at."""
    circuit = QuantumCircuit(QuantumRegister(2, "q"), ClassicalRegister(1, "c"))
    assert find_boundary_barriers(circuit) == ()


def test_lone_barrier_reports_only_the_opening_position() -> None:
    """A fragment whose single instruction is a barrier is reported once, as opening with it."""
    circuit = QuantumCircuit(QuantumRegister(2, "q"))
    circuit.barrier()
    assert find_boundary_barriers(circuit) == (BEGINS,)
