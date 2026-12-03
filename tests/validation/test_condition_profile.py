"""
test_condition_profile.py

Tests for qecx.validation.condition_profile (the accepted conditional forms and the
constructs reported as out of profile).
"""
from __future__ import annotations

import pytest
from qiskit import QuantumCircuit, qasm3
from qiskit.circuit import ClassicalRegister, QuantumRegister
from qiskit.circuit.classical import expr
from qiskit.circuit.controlflow import IfElseOp

from qecx.validation.condition_profile import (
    ConditionProfileFinding,
    ConditionProfileViolation,
    find_condition_profile_violations,
)


# The declarations these fragments use: a nine-qubit data register and a nine-bit condition register, of which
# a fragment typically conditions on the first few bits.
DECLARATIONS = "qubit[9] q;\nbit[9] c;"


def _parse(body: str, declarations: str = DECLARATIONS) -> QuantumCircuit:
    """Parse one QASM fragment body under the given declarations; skips the test when the importer is absent."""
    pytest.importorskip("qiskit_qasm3_import")
    return qasm3.loads(f'OPENQASM 3.0;\ninclude "stdgates.inc";\n{declarations}\n{body}')


# In-profile forms

# Several spellings below parse to the same circuit (the importer folds them); each row locks that.
@pytest.mark.parametrize("body", [
    pytest.param("if (c[0]) { z q[0]; }", id="bare_bit"),
    pytest.param("if (c[0]) z q[0];", id="single_statement_without_braces"),
    pytest.param("if (!c[0]) { z q[0]; }", id="negated_bit"),
    pytest.param("if (~c[0]) { z q[0]; }", id="bitwise_negated_bit"),
    pytest.param("if (c[0] == true) { z q[0]; }", id="bit_equals_true"),
    pytest.param("if (c[0] == false) { z q[0]; }", id="bit_equals_false"),
    pytest.param("if (c[0] != true) { z q[0]; }", id="bit_differs_from_true"),
    pytest.param("if (true == c[0]) { z q[0]; }", id="reversed_bit_operands"),
    pytest.param("if (c == 3) { z q[0]; }", id="register_equals_constant"),
    pytest.param("if (c == 0) { z q[0]; }", id="register_equals_zero"),
    pytest.param("if (3 == c) { z q[0]; }", id="reversed_register_operands"),
    pytest.param("if (c[0]) { z q[0]; } else { x q[1]; }", id="if_with_else"),
    pytest.param("if (c[0]) { } else { z q[0]; }", id="empty_then"),
    pytest.param("if (c[0]) { z q[0]; } else { }", id="empty_else"),
    pytest.param("if (c[0]) { } else { }", id="both_branches_empty"),
    pytest.param("if (c[0]) { if (c[1]) { z q[0]; } }", id="nested_in_then"),
    pytest.param("if (c[0]) { x q[0]; } else { if (c[1]) { z q[1]; } }", id="nested_in_else"),
    pytest.param("if (c[0]) { c[1] = measure q[0]; }", id="measurement_in_branch"),
    pytest.param("if (c[0]) { reset q[0]; }", id="reset_in_branch"),
    pytest.param("if (c[0]) { barrier q; }", id="barrier_in_branch"),
    pytest.param("if (c[0]) { cx q[0], q[1]; }", id="two_qubit_gate_in_branch"),
    pytest.param(
        "if (c[0]) { cx q[0], q[1]; c[2] = measure q[0]; reset q[1]; barrier q; }",
        id="mixed_branch_body",
    ),
])
def test_in_profile_form_reports_no_findings(body: str) -> None:
    """Each accepted conditional spelling parses into a circuit the recognizer reports as in profile."""
    assert find_condition_profile_violations(_parse(body)) == ()


@pytest.mark.parametrize("declarations, body", [
    pytest.param("qubit[9] q;\nbit[1] b;", "if (b == 1) { z q[0]; }", id="one_bit_register"),
    pytest.param("qubit[9] q;\nbit[2] c;", "if (c == 3) { z q[0]; }", id="two_bit_register"),
    pytest.param("qubit[9] q;\nbit[3] c;", "if (c == 3) { z q[0]; }", id="three_bit_register"),
])
def test_in_profile_register_width_reports_no_findings(declarations: str, body: str) -> None:
    """A register condition is in profile at every declared register width, consumed bits or not."""
    assert find_condition_profile_violations(_parse(body, declarations)) == ()


def test_circuit_without_control_flow_reports_no_findings() -> None:
    """A fragment of ordinary gates, a measurement, a reset, and a barrier carries no control flow."""
    body = "h q[0];\ncx q[0], q[1];\nreset q[2];\nbarrier q;\nc[0] = measure q[0];"
    assert find_condition_profile_violations(_parse(body)) == ()


# Out-of-profile forms

@pytest.mark.parametrize("declarations, body, violation, operation_name", [
    pytest.param(
        DECLARATIONS,
        "while (!c[0]) { z q[0]; c[0] = measure q[0]; }",
        ConditionProfileViolation.UNSUPPORTED_CONTROL_FLOW,
        "while_loop",
        id="while_loop",
    ),
    pytest.param(
        DECLARATIONS,
        "for uint i in [0:2] { z q[0]; }",
        ConditionProfileViolation.UNSUPPORTED_CONTROL_FLOW,
        "for_loop",
        id="for_loop_over_a_range",
    ),
    pytest.param(
        DECLARATIONS,
        "for int i in {0, 1} { z q[0]; }",
        ConditionProfileViolation.UNSUPPORTED_CONTROL_FLOW,
        "for_loop",
        id="for_loop_over_a_set",
    ),
    pytest.param(
        DECLARATIONS,
        "box { z q[0]; }",
        ConditionProfileViolation.UNSUPPORTED_CONTROL_FLOW,
        "box",
        id="box",
    ),
    pytest.param(
        DECLARATIONS,
        "if (c[0:1] == 3) { z q[0]; }",
        ConditionProfileViolation.SHARED_CONDITION_BIT,
        "if_else",
        id="condition_on_a_range_slice",
    ),
    pytest.param(
        DECLARATIONS,
        "if (c[{0, 1}] == 3) { z q[0]; }",
        ConditionProfileViolation.SHARED_CONDITION_BIT,
        "if_else",
        id="condition_on_a_set_slice",
    ),
    pytest.param(
        "qubit[9] q;\nbit b;",
        "if (b) { z q[0]; }",
        ConditionProfileViolation.UNREGISTERED_CONDITION_BIT,
        "if_else",
        id="condition_on_a_scalar_bit",
    ),
])
def test_out_of_profile_form_reports_its_violation(
        declarations: str,
        body: str,
        violation: ConditionProfileViolation,
        operation_name: str) -> None:
    """Each rejected construct yields one finding naming its violation kind and the operation it sits on."""
    findings = find_condition_profile_violations(_parse(body, declarations))
    assert findings == (
        ConditionProfileFinding(
            violation=violation,
            operation_name=operation_name,
            instruction_index=0,
            branch_path=(),
        ),
    )


def test_loop_inside_an_accepted_branch_reports_its_position() -> None:
    """A loop nested in an in-profile branch is reported, located through the enclosing if-else."""
    body = "if (c[0]) { while (!c[1]) { z q[0]; c[1] = measure q[0]; } }"
    findings = find_condition_profile_violations(_parse(body))
    assert findings == (
        ConditionProfileFinding(
            violation=ConditionProfileViolation.UNSUPPORTED_CONTROL_FLOW,
            operation_name="while_loop",
            instruction_index=0,
            branch_path=((0, 0),),
        ),
    )


def test_expression_tree_condition_reports_its_violation() -> None:
    """An expression-tree condition, which only direct construction produces, is out of profile."""
    creg = ClassicalRegister(3, "c")
    circuit = QuantumCircuit(QuantumRegister(1, "q"), creg)
    branch = QuantumCircuit(1)
    branch.z(0)
    circuit.append(IfElseOp(expr.equal(expr.lift(creg), 3), branch), [circuit.qubits[0]], [])
    findings = find_condition_profile_violations(circuit)
    assert [finding.violation for finding in findings] == [ConditionProfileViolation.EXPRESSION_CONDITION]


@pytest.mark.parametrize(
    ("value", "expected"),
    [(1, []), (0, []), (2, [ConditionProfileViolation.UNSUPPORTED_CONDITION])],
    ids=["one", "zero", "two"],
)
def test_integer_valued_bit_condition_classified_by_value(
        value: int, expected: list[ConditionProfileViolation]) -> None:
    """A single-bit condition against 0 or 1 means the same as the boolean form; any other integer is out of profile."""
    circuit = QuantumCircuit(1, 1)
    with circuit.if_test((circuit.clbits[0], value)):
        circuit.z(0)
    findings = find_condition_profile_violations(circuit)
    assert [finding.violation for finding in findings] == expected


def test_condition_register_the_circuit_lacks_reports_its_violation() -> None:
    """A register condition on a register the circuit does not carry is out of profile."""
    circuit = QuantumCircuit(QuantumRegister(1, "q"), ClassicalRegister(2, "own"))
    branch = QuantumCircuit(1)
    branch.z(0)
    circuit.append(IfElseOp((ClassicalRegister(2, "other"), 3), branch), [circuit.qubits[0]], [])
    findings = find_condition_profile_violations(circuit)
    assert [finding.violation for finding in findings] == [ConditionProfileViolation.UNKNOWN_CONDITION_REGISTER]


# Several violations at once

def test_several_violations_are_reported_in_document_order() -> None:
    """A fragment mixing rejected constructs at three nesting positions reports all of them, outermost first."""
    body = (
        "box { while (!c[3]) { z q[0]; c[3] = measure q[0]; } }\n"
        "if (c[0]) { for uint i in [0:2] { z q[1]; } }\n"
        "while (!c[1]) { z q[2]; c[1] = measure q[2]; }\n"
        "if (c[2:3] == 3) { z q[3]; }"
    )
    findings = find_condition_profile_violations(_parse(body))
    assert [(finding.operation_name, finding.instruction_index, finding.branch_path) for finding in findings] == [
        ("box", 0, ()),
        ("while_loop", 0, ((0, 0),)),
        ("for_loop", 0, ((1, 0),)),
        ("while_loop", 2, ()),
        ("if_else", 3, ()),
    ]
    assert [finding.violation for finding in findings] == [
        ConditionProfileViolation.UNSUPPORTED_CONTROL_FLOW,
        ConditionProfileViolation.UNSUPPORTED_CONTROL_FLOW,
        ConditionProfileViolation.UNSUPPORTED_CONTROL_FLOW,
        ConditionProfileViolation.UNSUPPORTED_CONTROL_FLOW,
        ConditionProfileViolation.SHARED_CONDITION_BIT,
    ]


def test_switch_statement_reports_its_violation() -> None:
    """A switch, built through the qiskit builder since the importer cannot parse one, is out of profile."""
    circuit = QuantumCircuit(QuantumRegister(1, "q"), ClassicalRegister(2, "c"))
    with circuit.switch(circuit.cregs[0]) as case:
        with case(1):
            circuit.x(0)
        with case(case.DEFAULT):
            pass
    findings = find_condition_profile_violations(circuit)
    assert [(finding.violation, finding.operation_name, finding.instruction_index, finding.branch_path)
            for finding in findings] == [
        (ConditionProfileViolation.UNSUPPORTED_CONTROL_FLOW, "switch_case", 0, ()),
    ]
