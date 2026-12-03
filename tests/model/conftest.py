"""Shared fixtures, builders, and the agreement helper for ``qecx.model`` tests."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from qecx.model import (
    DynamicRegisterDecl,
    InheritedRegisterDecl,
    PauliProductOperator,
    RegisterPurpose,
    RegisterScope,
    RegisterTemplateEntry,
    SyndromeCregDecl,
    SyndromeMeasurementVariant,
    SyndromeSource,
)
from qecx.algebra import binary_rows_to_paulis

from ..conftest import mutate_and_validate, triples


def _ppos(*ss: str) -> tuple[PauliProductOperator, ...]:
    """Wrap big-endian Pauli strings in ``PauliProductOperator`` tuples."""
    return tuple(PauliProductOperator.from_big_endian(s) for s in ss)


# ---------------------------------------------------------------------------
# [[4, 2, 2]] CSS code (CSSCodeData)
# ---------------------------------------------------------------------------


@pytest.fixture
def valid_css_kwargs_422():
    """Constructor kwargs for the ``[[4, 2, 2]]`` CSS code."""
    return dict(
        n=4,
        k=2,
        d=2,
        H_X=np.array([[1, 1, 1, 1]], dtype=np.uint8),
        H_Z=np.array([[1, 1, 1, 1]], dtype=np.uint8),
        logical_operators_X=_ppos("XXII", "XIXI"),
        logical_operators_Z=_ppos("ZIZI", "ZZII"),
    )


@pytest.fixture
def expected_css_props_422():
    """Expected derived properties for the ``[[4, 2, 2]]`` CSS code."""
    stab_matrix = np.array(
        [[1, 1, 1, 1, 0, 0, 0, 0],
         [0, 0, 0, 0, 1, 1, 1, 1]],
        dtype=np.uint8,
    )
    return dict(
        stabilizer_generators=_ppos("XXXX", "ZZZZ"),
        stabilizer_matrix=stab_matrix,
        gauge_X=np.array([[1, 1, 1, 1]], dtype=np.uint8),
        gauge_Z=np.array([[1, 1, 1, 1]], dtype=np.uint8),
        gauge_generators=_ppos("XXXX", "ZZZZ"),
        gauge_matrix=stab_matrix.copy(),
    )


# ---------------------------------------------------------------------------
# [[7, 1, 3]] Steane CSS code (CSSCodeData)
# ---------------------------------------------------------------------------


@pytest.fixture
def valid_css_kwargs_steane():
    """Constructor kwargs for the ``[[7, 1, 3]]`` Steane code."""
    hamming = np.array(
        [[0, 0, 0, 1, 1, 1, 1],
         [0, 1, 1, 0, 0, 1, 1],
         [1, 0, 1, 0, 1, 0, 1]],
        dtype=np.uint8,
    )
    return dict(
        n=7,
        k=1,
        d=3,
        H_X=hamming.copy(),
        H_Z=hamming.copy(),
        logical_operators_X=_ppos("XXXXXXX"),
        logical_operators_Z=_ppos("ZZZZZZZ"),
    )


@pytest.fixture
def expected_css_props_steane():
    """Expected derived properties for the Steane code."""
    stab_matrix = np.array(
        [[0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
         [0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0],
         [1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0],
         [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1],
         [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1],
         [0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1]],
        dtype=np.uint8,
    )
    hamming = np.array(
        [[0, 0, 0, 1, 1, 1, 1],
         [0, 1, 1, 0, 0, 1, 1],
         [1, 0, 1, 0, 1, 0, 1]],
        dtype=np.uint8,
    )
    return dict(
        stabilizer_generators=_ppos(
            "IIIXXXX", "IXXIIXX", "XIXIXIX",
            "IIIZZZZ", "IZZIIZZ", "ZIZIZIZ",
        ),
        stabilizer_matrix=stab_matrix,
        gauge_X=hamming.copy(),
        gauge_Z=hamming.copy(),
        gauge_generators=_ppos(
            "IIIXXXX", "IXXIIXX", "XIXIXIX",
            "IIIZZZZ", "IZZIIZZ", "ZIZIZIZ",
        ),
        gauge_matrix=stab_matrix.copy(),
    )


# ---------------------------------------------------------------------------
# [[9, 1, 3]] Shor code (CSSCodeData)
# ---------------------------------------------------------------------------


@pytest.fixture
def valid_css_kwargs_shor913():
    """Constructor kwargs for the ``[[9, 1, 3]]`` Shor code.

    The standard construction over three blocks of three qubits: ``H_X``
    holds the two X-products over adjacent blocks, ``H_Z`` the six
    adjacent-pair ZZ checks inside the blocks. The logicals are
    ``X0X1X2`` and ``Z0Z3Z6``.
    """
    return dict(
        n=9,
        k=1,
        d=3,
        H_X=np.array(
            [[1, 1, 1, 1, 1, 1, 0, 0, 0],
             [0, 0, 0, 1, 1, 1, 1, 1, 1]],
            dtype=np.uint8,
        ),
        H_Z=np.array(
            [[1, 1, 0, 0, 0, 0, 0, 0, 0],
             [0, 1, 1, 0, 0, 0, 0, 0, 0],
             [0, 0, 0, 1, 1, 0, 0, 0, 0],
             [0, 0, 0, 0, 1, 1, 0, 0, 0],
             [0, 0, 0, 0, 0, 0, 1, 1, 0],
             [0, 0, 0, 0, 0, 0, 0, 1, 1]],
            dtype=np.uint8,
        ),
        logical_operators_X=_ppos("XXXIIIIII"),
        logical_operators_Z=_ppos("ZIIZIIZII"),
    )


# ---------------------------------------------------------------------------
# [[5, 1, 3]] five-qubit code, canonical Z_L (StabilizerCodeData)
# ---------------------------------------------------------------------------


@pytest.fixture
def valid_stabilizer_kwargs_5qubit():
    """Constructor kwargs for the canonical ``[[5, 1, 3]]`` code."""
    return dict(
        n=5,
        k=1,
        d=3,
        stabilizer_generators=_ppos("XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"),
        logical_operators_X=_ppos("XXXXX"),
        logical_operators_Z=_ppos("ZZZZZ"),
    )


@pytest.fixture
def expected_stabilizer_props_5qubit():
    """Expected derived properties for the canonical ``[[5, 1, 3]]`` code."""
    stab_matrix = np.array(
        [[1, 0, 0, 1, 0, 0, 1, 1, 0, 0],
         [0, 1, 0, 0, 1, 0, 0, 1, 1, 0],
         [1, 0, 1, 0, 0, 0, 0, 0, 1, 1],
         [0, 1, 0, 1, 0, 1, 0, 0, 0, 1]],
        dtype=np.uint8,
    )
    return dict(
        stabilizer_matrix=stab_matrix,
        gauge_generators=_ppos("XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"),
        gauge_matrix=stab_matrix.copy(),
    )


# ---------------------------------------------------------------------------
# [[5, 1, 3]] five-qubit code, mixed-Pauli Z_L = "YIIYZ" (StabilizerCodeData)
# ---------------------------------------------------------------------------


@pytest.fixture
def valid_stabilizer_kwargs_5qubit_mixed():
    """Constructor kwargs for a ``[[5, 1, 3]]`` code with mixed-Pauli logical Z."""
    return dict(
        n=5,
        k=1,
        d=3,
        stabilizer_generators=_ppos("XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"),
        logical_operators_X=_ppos("XXXXX"),
        logical_operators_Z=_ppos("YIIYZ"),
    )


# ---------------------------------------------------------------------------
# [[9, 1, 3]] Bacon-Shor, subsystem-CSS form (SubsystemCSSCodeData)
# ---------------------------------------------------------------------------


@pytest.fixture
def valid_subsystem_css_kwargs_bs913():
    """Constructor kwargs for Bacon-Shor in subsystem-CSS form (no declared H)."""
    return dict(
        n=9,
        k=1,
        d=3,
        gauge_X=np.array(
            [[1, 0, 0, 1, 0, 0, 0, 0, 0],
             [0, 1, 0, 0, 1, 0, 0, 0, 0],
             [0, 0, 1, 0, 0, 1, 0, 0, 0],
             [0, 0, 0, 1, 0, 0, 1, 0, 0],
             [0, 0, 0, 0, 1, 0, 0, 1, 0],
             [0, 0, 0, 0, 0, 1, 0, 0, 1]],
            dtype=np.uint8,
        ),
        gauge_Z=np.array(
            [[1, 1, 0, 0, 0, 0, 0, 0, 0],
             [0, 1, 1, 0, 0, 0, 0, 0, 0],
             [0, 0, 0, 1, 1, 0, 0, 0, 0],
             [0, 0, 0, 0, 1, 1, 0, 0, 0],
             [0, 0, 0, 0, 0, 0, 1, 1, 0],
             [0, 0, 0, 0, 0, 0, 0, 1, 1]],
            dtype=np.uint8,
        ),
        logical_operators_X=_ppos("XXXIIIIII"),
        logical_operators_Z=_ppos("ZIIZIIZII"),
    )


@pytest.fixture
def expected_subsystem_css_props_bs913():
    """Expected derived and custom-seed properties for Bacon-Shor subsystem-CSS form."""
    stab_matrix = np.array(
        [[1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
         [0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
         [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1],
         [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 1]],
        dtype=np.uint8,
    )
    gauge_matrix = np.array(
        [[1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
         [0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
         [0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
         [0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
         [0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
         [0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
         [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0],
         [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0],
         [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0],
         [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0],
         [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0],
         [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1]],
        dtype=np.uint8,
    )
    return dict(
        H_X=np.array(
            [[1, 1, 1, 0, 0, 0, 1, 1, 1],
             [0, 0, 0, 1, 1, 1, 1, 1, 1]],
            dtype=np.uint8,
        ),
        H_Z=np.array(
            [[1, 0, 1, 1, 0, 1, 1, 0, 1],
             [0, 1, 1, 0, 1, 1, 0, 1, 1]],
            dtype=np.uint8,
        ),
        custom_H_X=np.array(
            [[1, 1, 1, 1, 1, 1, 0, 0, 0],
             [0, 0, 0, 1, 1, 1, 1, 1, 1]],
            dtype=np.uint8,
        ),
        custom_H_Z=np.array(
            [[1, 1, 0, 1, 1, 0, 1, 1, 0],
             [0, 1, 1, 0, 1, 1, 0, 1, 1]],
            dtype=np.uint8,
        ),
        stabilizer_generators=_ppos(
            "XXXIIIXXX", "IIIXXXXXX", "ZIZZIZZIZ", "IZZIZZIZZ",
        ),
        stabilizer_matrix=stab_matrix,
        gauge_generators=_ppos(
            "XIIXIIIII", "IXIIXIIII", "IIXIIXIII", "IIIXIIXII",
            "IIIIXIIXI", "IIIIIXIIX",
            "ZZIIIIIII", "IZZIIIIII", "IIIZZIIII", "IIIIZZIII",
            "IIIIIIZZI", "IIIIIIIZZ",
        ),
        gauge_matrix=gauge_matrix,
        H_X_gauge_combinations=np.array(
            [[1, 1, 1, 1, 1, 1],
             [0, 0, 0, 1, 1, 1]],
            dtype=np.uint8,
        ),
        H_Z_gauge_combinations=np.array(
            [[1, 1, 1, 1, 1, 1],
             [0, 1, 0, 1, 0, 1]],
            dtype=np.uint8,
        ),
        custom_H_X_gauge_combinations=np.array(
            [[1, 1, 1, 0, 0, 0],
             [0, 0, 0, 1, 1, 1]],
            dtype=np.uint8,
        ),
        custom_H_Z_gauge_combinations=np.array(
            [[1, 0, 1, 0, 1, 0],
             [0, 1, 0, 1, 0, 1]],
            dtype=np.uint8,
        ),
    )


# ---------------------------------------------------------------------------
# [[9, 1, 3]] Bacon-Shor, subsystem-stabilizer form
#     (SubsystemStabilizerCodeData)
# ---------------------------------------------------------------------------


@pytest.fixture
def valid_subsystem_stabilizer_kwargs_bs913():
    """Constructor kwargs for Bacon-Shor in subsystem-stabilizer form (no declared stabilizers)."""
    return dict(
        n=9,
        k=1,
        d=3,
        gauge_generators=_ppos(
            "XIIXIIIII", "IXIIXIIII", "IIXIIXIII", "IIIXIIXII",
            "IIIIXIIXI", "IIIIIXIIX",
            "ZZIIIIIII", "IZZIIIIII", "IIIZZIIII", "IIIIZZIII",
            "IIIIIIZZI", "IIIIIIIZZ",
        ),
        logical_operators_X=_ppos("XXXIIIIII"),
        logical_operators_Z=_ppos("ZIIZIIZII"),
    )


@pytest.fixture
def expected_subsystem_stabilizer_props_bs913():
    """Expected derived and custom-seed properties for Bacon-Shor subsystem-stabilizer form."""
    stab_matrix = np.array(
        [[1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
         [0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
         [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1],
         [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 1]],
        dtype=np.uint8,
    )
    custom_stab_matrix = np.array(
        [[1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
         [0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
         [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0],
         [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 1]],
        dtype=np.uint8,
    )
    gauge_matrix = np.array(
        [[1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
         [0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
         [0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
         [0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
         [0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
         [0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
         [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0],
         [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0],
         [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0],
         [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0],
         [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0],
         [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1]],
        dtype=np.uint8,
    )
    return dict(
        stabilizer_generators=_ppos(
            "XXXIIIXXX", "IIIXXXXXX", "ZIZZIZZIZ", "IZZIZZIZZ",
        ),
        stabilizer_matrix=stab_matrix,
        custom_stabilizer_generators=_ppos(
            "XXXXXXIII", "IIIXXXXXX", "ZZIZZIZZI", "IZZIZZIZZ",
        ),
        custom_stabilizer_matrix=custom_stab_matrix,
        gauge_matrix=gauge_matrix,
        stabilizer_gauge_combinations=np.array(
            [[1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0],
             [0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0],
             [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
             [0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1]],
            dtype=np.uint8,
        ),
        custom_stabilizer_gauge_combinations=np.array(
            [[1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
             [0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0],
             [0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0],
             [0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1]],
            dtype=np.uint8,
        ),
    )


# ---------------------------------------------------------------------------
# Bacon-Shor's SubsystemCSS gauge data re-expressed as SubsystemStabilizer kwargs
# ---------------------------------------------------------------------------


@pytest.fixture
def valid_subsystem_stabilizer_kwargs_from_bs913_subsystem_css(
    valid_subsystem_css_kwargs_bs913,
):
    """Bacon-Shor's SubsystemCSS gauge data re-expressed for SubsystemStabilizer.

    Converts ``gauge_X`` / ``gauge_Z`` binary matrices to Pauli-string
    generators via the standard CSS-shape pure-X / pure-Z assembly
    (``X`` at 1-positions of ``gauge_X`` rows, ``Z`` at 1-positions of
    ``gauge_Z`` rows). Concatenates X-pauli rows then Z-pauli rows into
    a single 12-element ``gauge_generators`` tuple. Logical-operator
    inputs are preserved as-is.
    """
    css = valid_subsystem_css_kwargs_bs913
    x_paulis = binary_rows_to_paulis(css["gauge_X"], "X")
    z_paulis = binary_rows_to_paulis(css["gauge_Z"], "Z")
    return dict(
        n=css["n"],
        k=css["k"],
        d=css["d"],
        gauge_generators=(*x_paulis, *z_paulis),
        logical_operators_X=css["logical_operators_X"],
        logical_operators_Z=css["logical_operators_Z"],
    )


# ---------------------------------------------------------------------------
# Zero-stabilizer-rank toy code (2-qubit StabilizerCodeData with k=n=2)
# ---------------------------------------------------------------------------


@pytest.fixture
def valid_stabilizer_kwargs_2qubit_zero_rank():
    """Constructor kwargs for a 2-qubit ``StabilizerCodeData`` with ``k = n = 2``."""
    return dict(
        n=2,
        k=2,
        d=1,
        stabilizer_generators=(),
        logical_operators_X=_ppos("XI", "IX"),
        logical_operators_Z=_ppos("ZI", "IZ"),
    )


# ---------------------------------------------------------------------------
# Operation-variant construction scaffolding and the agreement helper.
#
# The builders return physically coherent ingredients whose shapes are cited
# from tests/fixtures/trivial/css.qecx (the trivial [[2, 2, 1]] identity
# code) and the steane_7_1_3.qecx fixture (syndrome extraction):
# a circuit, its register declaration mapping, and (where relevant) the output
# register a variant reads its results into.
# ---------------------------------------------------------------------------


def data_block_decl(
        *, name: str = "q_data", size: int = 1,
        block_index: int | None = None) -> InheritedRegisterDecl:
    """One block-scoped inherited data-register declaration of width ``size``.

    ``block_index`` is left unset by default, matching the single-block
    operations; a caller building a multi-block operation passes the block the
    register belongs to.
    """
    return InheritedRegisterDecl(
        scope=RegisterScope.BLOCK,
        target=RegisterTemplateEntry(name, size, RegisterPurpose.LOGICAL_DATA),
        block_index=block_index,
    )


def global_ancilla_decl(
        *, name: str = "g_verify", size: int = 1,
        block_index: int | None = None) -> InheritedRegisterDecl:
    """One global-scoped inherited ancilla-register declaration of width ``size``.

    Mirrors css.qecx's ``global`` register template. A global register is not
    per-block, so a caller sets ``block_index`` only to exercise its rejection.
    """
    return InheritedRegisterDecl(
        scope=RegisterScope.GLOBAL,
        target=RegisterTemplateEntry(name, size, RegisterPurpose.VERIFICATION),
        block_index=block_index,
    )


def prep_scaffold(
        size: int = 1, *, block_index: int | None = None) -> tuple[QuantumCircuit, dict]:
    """State-preparation body resetting each data qubit, plus its declarations.

    Mirrors css.qecx's ``state_preparation`` variants: one block data register.
    """
    qreg = QuantumRegister(size, "q_data")
    circuit = QuantumCircuit(qreg)
    for i in range(size):
        circuit.reset(i)
    return circuit, {qreg: data_block_decl(size=size, block_index=block_index)}


def data_measurement_scaffold(
        size: int = 1,
        *, block_index: int | None = None) -> tuple[QuantumCircuit, ClassicalRegister, dict]:
    """Destructive Z readout measuring each data qubit into an output register.

    Mirrors css.qecx's ``data_measurement`` variants. Returns the circuit, the
    output result register, and the register declaration mapping.
    """
    qreg = QuantumRegister(size, "q_data")
    creg = ClassicalRegister(size, "c_data")
    circuit = QuantumCircuit(qreg, creg)
    circuit.measure(range(size), range(size))
    registers = {
        qreg: data_block_decl(size=size, block_index=block_index),
        creg: DynamicRegisterDecl(scope=RegisterScope.OUTPUT, size=size),
    }
    return circuit, creg, registers


def syndrome_scaffold(
        *, decl_name: str = "c_syn", size: int = 1,
        source: SyndromeSource = SyndromeSource.H_Z,
        block_index: int | None = None) -> tuple[QuantumCircuit, tuple[SyndromeCregDecl, ...], dict]:
    """Weight-``size`` parity extraction onto one ancilla, read into a syndrome register.

    Mirrors steane_7_1_3.qecx's syndrome-measurement variants: a block data
    register, a block ancilla, and an output syndrome register. ``decl_name``
    defaults to the syndrome register's own name; a value naming no register
    of the circuit exercises the ``SYN_CREG_NAME`` check. Returns the circuit, the
    ``syndrome_cregs`` declarations, and the register declaration mapping.
    """
    qreg = QuantumRegister(size, "q_data")
    areg = QuantumRegister(1, "a_syn")
    creg = ClassicalRegister(1, "c_syn")
    circuit = QuantumCircuit(qreg, areg, creg)
    circuit.reset(areg[0])
    for i in range(size):
        circuit.cx(qreg[i], areg[0])
    circuit.measure(areg[0], creg[0])
    registers = {
        qreg: data_block_decl(size=size, block_index=block_index),
        areg: InheritedRegisterDecl(
            scope=RegisterScope.BLOCK,
            target=RegisterTemplateEntry("a_syn", 1, RegisterPurpose.SYNDROME)),
        creg: DynamicRegisterDecl(scope=RegisterScope.OUTPUT, size=1),
    }
    syndrome_cregs = (SyndromeCregDecl(name=decl_name, source=source),)
    return circuit, syndrome_cregs, registers


def make_syndrome_measurement_variant(
        *, name: str = "sm", size: int = 1) -> SyndromeMeasurementVariant:
    """A minimal syndrome-measurement variant over one data block and one output syndrome register."""
    circuit, syndrome_cregs, registers = syndrome_scaffold(size=size)
    return SyndromeMeasurementVariant(
        name=name, circuit=circuit, registers=registers,
        fault_tolerant=False, syndrome_cregs=syndrome_cregs,
    )


def assert_construction_engine_agreement(
        build_bad: Callable[[], object], base_dict: dict,
        mutate: Callable[[dict], None], rule_id: str) -> None:
    """Lock a model construction check to its engine rule under one shared id.

    Asserts the typed authority rejects the bad object with ``ValueError`` and
    that the dict engine flags the mirrored mutation under ``rule_id``.
    """
    with pytest.raises(ValueError):
        build_bad()
    engine_rule_ids = {t[0] for t in triples(mutate_and_validate(base_dict, mutate))}
    assert rule_id in engine_rule_ids
