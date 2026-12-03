"""Contract tests for ``qecx.model`` code-data classes."""
from __future__ import annotations

import numpy as np
import pytest

from qecx.model import (
    AsymmetricDistance,
    CSSCodeData,
    PauliProductOperator,
    StabilizerCodeData,
    SubsystemCSSCodeData,
    SubsystemStabilizerCodeData,
    SyndromeSource,
)
from qecx.algebra import gf2_rref, paulis_to_symplectic

from .conftest import assert_construction_engine_agreement


_PAULI_TUPLE_FIELDS = frozenset({
    "logical_operators_X", "logical_operators_Z",
    "stabilizer_generators", "gauge_generators",
})


def _ppos(*ss: str) -> tuple[PauliProductOperator, ...]:
    """Wrap big-endian Pauli strings in ``PauliProductOperator`` tuples."""
    return tuple(PauliProductOperator.from_big_endian(s) for s in ss)


def _wrap_pauli_fields(d: dict) -> dict:
    """Return ``d`` with Pauli-tuple field entries wrapped as PPO tuples.

    Entries that are not str-tuples (e.g. a deliberately wrong type or an
    int) pass through unchanged.
    """
    out = {}
    for k, v in d.items():
        if (k in _PAULI_TUPLE_FIELDS
                and isinstance(v, tuple)
                and all(isinstance(s, str) for s in v)):
            out[k] = _ppos(*v)
        else:
            out[k] = v
    return out


# ---------------------------------------------------------------------------
# Frozen-dataclass contract (all concrete subclasses)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cls",
    [
        AsymmetricDistance,
        CSSCodeData,
        StabilizerCodeData,
        SubsystemCSSCodeData,
        SubsystemStabilizerCodeData,
    ],
    ids=lambda c: c.__name__,
)
def test_concrete_subclass_is_frozen(cls):
    params = cls.__dict__.get("__dataclass_params__")
    assert params is not None and params.frozen is True


# ---------------------------------------------------------------------------
# AsymmetricDistance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"X": 0, "Z": 1}, id="x_zero"),
        pytest.param({"X": -1, "Z": 1}, id="x_negative"),
        pytest.param({"X": 1, "Z": 0}, id="z_zero"),
        pytest.param({"X": 1, "Z": -1}, id="z_negative"),
    ],
)
def test_asymmetric_distance_invalid(kwargs):
    with pytest.raises(ValueError):
        AsymmetricDistance(**kwargs)


# ---------------------------------------------------------------------------
# CSSCodeData: constructor validation, CSS-purity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "override",
    [
        pytest.param({"n": 0}, id="n_zero"),
        pytest.param({"n": -1}, id="n_negative"),
        pytest.param({"k": 0}, id="k_zero"),
        pytest.param({"k": -1}, id="k_negative"),
        pytest.param({"k": 5}, id="k_gt_n"),
        pytest.param({"d": 0}, id="d_zero"),
        pytest.param({"d": -1}, id="d_negative"),
        pytest.param(
            {"H_X": np.array([[1, 1, 1, 1, 1]], dtype=np.uint8)},
            id="H_X_wrong_columns",
        ),
        pytest.param(
            {"H_X": np.array([1, 1, 1, 1], dtype=np.uint8)},
            id="H_X_one_d",
        ),
        pytest.param(
            {"H_Z": np.array([[1, 1, 1, 1, 1]], dtype=np.uint8)},
            id="H_Z_wrong_columns",
        ),
        pytest.param(
            {"H_Z": np.array([1, 1, 1, 1], dtype=np.uint8)},
            id="H_Z_one_d",
        ),
        pytest.param({"logical_operators_X": ()}, id="logical_operators_X_empty"),
        pytest.param(
            {"logical_operators_X": ("XXII", "XIXI", "XIIX")},
            id="logical_operators_X_too_long",
        ),
        pytest.param(
            {"logical_operators_X": ("XXIII", "XIXI")},
            id="logical_operators_X_entry_wrong_length",
        ),
        pytest.param({"logical_operators_Z": ()}, id="logical_operators_Z_empty"),
        pytest.param(
            {"logical_operators_Z": ("ZIZI", "ZZII", "IZZI")},
            id="logical_operators_Z_too_long",
        ),
        pytest.param(
            {"logical_operators_Z": ("ZIZII", "ZZII")},
            id="logical_operators_Z_entry_wrong_length",
        ),
        pytest.param(
            {"logical_operators_X": ("XAII", "XIXI")},
            id="logical_operators_X_bad_alphabet",
        ),
        pytest.param(
            {"logical_operators_Z": ("ZAZI", "ZZII")},
            id="logical_operators_Z_bad_alphabet",
        ),
    ],
)
def test_css_code_data_invalid(valid_css_kwargs_422, override):
    with pytest.raises(ValueError):
        bad = {**valid_css_kwargs_422, **_wrap_pauli_fields(override)}
        CSSCodeData(**bad)


@pytest.mark.parametrize(
    "override",
    [
        pytest.param(
            {"logical_operators_X": ("YYZZ", "XIXI")},
            id="mixed_L_X_0",
        ),
        pytest.param(
            {"logical_operators_X": ("XXII", "YZYZ")},
            id="mixed_L_X_1",
        ),
        pytest.param(
            {"logical_operators_Z": ("YXYX", "ZZII")},
            id="mixed_L_Z_0",
        ),
        pytest.param(
            {"logical_operators_Z": ("ZIZI", "YYXX")},
            id="mixed_L_Z_1",
        ),
    ],
)
def test_css_code_data_accepts_mixed_pauli_logical_operators(
    valid_css_kwargs_422, override,
):
    """CSS-shape ``__post_init__`` admits mixed-Pauli coset representatives.

    The override values are mathematically valid logical-operator
    representatives obtained from the canonical pure-X / pure-Z
    operators by multiplication with a stabilizer of the ``[[4, 2, 2]]``
    code:

    * ``"YYZZ" = "XXII" * "ZZZZ"`` (canonical ``L_X_0`` times the
      Z-stabilizer).
    * ``"YZYZ" = "XIXI" * "ZZZZ"``.
    * ``"YXYX" = "ZIZI" * "XXXX"`` (canonical ``L_Z_0`` times the
      X-stabilizer).
    * ``"YYXX" = "ZZII" * "XXXX"``.
    """
    kwargs = {**valid_css_kwargs_422, **_wrap_pauli_fields(override)}
    CSSCodeData(**kwargs)


# ---------------------------------------------------------------------------
# StabilizerCodeData: constructor validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "override",
    [
        pytest.param({"n": 0}, id="n_zero"),
        pytest.param({"n": -1}, id="n_negative"),
        pytest.param({"k": -1}, id="k_negative"),
        pytest.param({"k": 6}, id="k_gt_n"),
        pytest.param({"logical_operators_X": ()}, id="logical_operators_X_empty"),
        pytest.param(
            {"logical_operators_X": ("XXXXX", "XXXXX")},
            id="logical_operators_X_too_long",
        ),
        pytest.param({"logical_operators_Z": ()}, id="logical_operators_Z_empty"),
        pytest.param(
            {"logical_operators_Z": ("ZZZZZ", "ZZZZZ")},
            id="logical_operators_Z_too_long",
        ),
        pytest.param(
            {"stabilizer_generators": ("XZZX", "IXZZX", "XIXZZ", "ZXIXZ")},
            id="stabilizer_generator_wrong_length",
        ),
        pytest.param(
            {"stabilizer_generators": ("XZZXA", "IXZZX", "XIXZZ", "ZXIXZ")},
            id="stabilizer_generator_bad_alphabet",
        ),
        pytest.param(
            {"logical_operators_X": ("XXXX",)},
            id="logical_operators_X_entry_wrong_length",
        ),
        pytest.param(
            {"logical_operators_X": ("XXXXA",)},
            id="logical_operators_X_bad_alphabet",
        ),
        pytest.param(
            {"logical_operators_Z": ("ZZZZ",)},
            id="logical_operators_Z_entry_wrong_length",
        ),
        pytest.param(
            {"logical_operators_Z": ("ZZZZA",)},
            id="logical_operators_Z_bad_alphabet",
        ),
    ],
)
def test_stabilizer_code_data_invalid(valid_stabilizer_kwargs_5qubit, override):
    with pytest.raises(ValueError):
        bad = {**valid_stabilizer_kwargs_5qubit, **_wrap_pauli_fields(override)}
        StabilizerCodeData(**bad)


def test_stabilizer_code_data_accepts_mixed_pauli_logical_Z(
    valid_stabilizer_kwargs_5qubit_mixed,
):
    """Stabilizer-shape classes admit the full ``{I, X, Y, Z}`` logical alphabet."""
    StabilizerCodeData(**valid_stabilizer_kwargs_5qubit_mixed)


# ---------------------------------------------------------------------------
# SubsystemCSSCodeData: constructor validation, CSS-purity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "override",
    [
        pytest.param({"n": 0}, id="n_zero"),
        pytest.param({"n": -1}, id="n_negative"),
        pytest.param({"k": -1}, id="k_negative"),
        pytest.param({"k": 10}, id="k_gt_n"),
        pytest.param(
            {"gauge_X": np.array([[1, 0, 0, 1, 0, 0, 0, 0]], dtype=np.uint8)},
            id="gauge_X_wrong_columns",
        ),
        pytest.param(
            {"gauge_X": np.array([1, 0, 0, 1, 0, 0, 0, 0, 0], dtype=np.uint8)},
            id="gauge_X_one_d",
        ),
        pytest.param(
            {"gauge_Z": np.array([[1, 1, 0, 0, 0, 0, 0, 0]], dtype=np.uint8)},
            id="gauge_Z_wrong_columns",
        ),
        pytest.param(
            {"gauge_Z": np.array([1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.uint8)},
            id="gauge_Z_one_d",
        ),
        pytest.param({"logical_operators_X": ()}, id="logical_operators_X_empty"),
        pytest.param(
            {"logical_operators_X": ("XXXIIIIII", "XXXIIIIII")},
            id="logical_operators_X_too_long",
        ),
        pytest.param(
            {"logical_operators_X": ("XXXIIIII",)},
            id="logical_operators_X_entry_wrong_length",
        ),
        pytest.param({"logical_operators_Z": ()}, id="logical_operators_Z_empty"),
        pytest.param(
            {"logical_operators_Z": ("ZIIZIIZII", "ZIIZIIZII")},
            id="logical_operators_Z_too_long",
        ),
        pytest.param(
            {"logical_operators_Z": ("ZIIZIIZI",)},
            id="logical_operators_Z_entry_wrong_length",
        ),
        pytest.param(
            {"logical_operators_X": ("XXXIIIIIA",)},
            id="logical_operators_X_bad_alphabet",
        ),
        pytest.param(
            {"logical_operators_Z": ("ZIIZIIZIA",)},
            id="logical_operators_Z_bad_alphabet",
        ),
    ],
)
def test_subsystem_css_code_data_invalid(valid_subsystem_css_kwargs_bs913, override):
    with pytest.raises(ValueError):
        bad = {**valid_subsystem_css_kwargs_bs913, **_wrap_pauli_fields(override)}
        SubsystemCSSCodeData(**bad)


@pytest.mark.parametrize(
    "override",
    [
        pytest.param(
            {"logical_operators_X": ("YXYZIZZIZ",)},
            id="mixed_L_X",
        ),
        pytest.param(
            {"logical_operators_Z": ("YXXZIIYXX",)},
            id="mixed_L_Z",
        ),
    ],
)
def test_subsystem_css_code_data_accepts_mixed_pauli_logical_operators(
    valid_subsystem_css_kwargs_bs913, override,
):
    """Subsystem-CSS ``__post_init__`` admits mixed-Pauli coset representatives.

    The override values are mathematically valid logical-operator
    representatives for the Bacon-Shor ``[[9, 1, 3]]`` code, obtained
    from the canonical pure-X / pure-Z operators by multiplication with
    a stabilizer of the (auto-derived) stabilizer group:

    * ``"YXYZIZZIZ" = "XXXIIIIII" * "ZIZZIZZIZ"`` (canonical ``L_X``
      times one of the auto-derived Z-stabilizers).
    * ``"YXXZIIYXX" = "ZIIZIIZII" * "XXXIIIXXX"`` (canonical ``L_Z``
      times one of the auto-derived X-stabilizers).
    """
    kwargs = {**valid_subsystem_css_kwargs_bs913, **_wrap_pauli_fields(override)}
    SubsystemCSSCodeData(**kwargs)


# ---------------------------------------------------------------------------
# SubsystemStabilizerCodeData: constructor validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "override",
    [
        pytest.param({"n": 0}, id="n_zero"),
        pytest.param({"n": -1}, id="n_negative"),
        pytest.param({"k": -1}, id="k_negative"),
        pytest.param({"k": 10}, id="k_gt_n"),
        pytest.param({"logical_operators_X": ()}, id="logical_operators_X_empty"),
        pytest.param(
            {"logical_operators_X": ("XXXIIIIII", "XXXIIIIII")},
            id="logical_operators_X_too_long",
        ),
        pytest.param({"logical_operators_Z": ()}, id="logical_operators_Z_empty"),
        pytest.param(
            {"logical_operators_Z": ("ZIIZIIZII", "ZIIZIIZII")},
            id="logical_operators_Z_too_long",
        ),
        pytest.param(
            {
                "gauge_generators": (
                    "XIIXIIII",
                    "IXIIXIIII", "IIXIIXIII", "IIIXIIXII",
                    "IIIIXIIXI", "IIIIIXIIX",
                    "ZZIIIIIII", "IZZIIIIII", "IIIZZIIII", "IIIIZZIII",
                    "IIIIIIZZI", "IIIIIIIZZ",
                )
            },
            id="gauge_generator_wrong_length",
        ),
        pytest.param(
            {
                "gauge_generators": (
                    "XAIXIIIII",
                    "IXIIXIIII", "IIXIIXIII", "IIIXIIXII",
                    "IIIIXIIXI", "IIIIIXIIX",
                    "ZZIIIIIII", "IZZIIIIII", "IIIZZIIII", "IIIIZZIII",
                    "IIIIIIZZI", "IIIIIIIZZ",
                )
            },
            id="gauge_generator_bad_alphabet",
        ),
        pytest.param(
            {"logical_operators_X": ("XXXIIIII",)},
            id="logical_operators_X_entry_wrong_length",
        ),
        pytest.param(
            {"logical_operators_X": ("XXXIIIIIA",)},
            id="logical_operators_X_bad_alphabet",
        ),
        pytest.param(
            {"logical_operators_Z": ("ZIIZIIZI",)},
            id="logical_operators_Z_entry_wrong_length",
        ),
        pytest.param(
            {"logical_operators_Z": ("ZIIZIIZIA",)},
            id="logical_operators_Z_bad_alphabet",
        ),
    ],
)
def test_subsystem_stabilizer_code_data_invalid(
    valid_subsystem_stabilizer_kwargs_bs913, override,
):
    with pytest.raises(ValueError):
        bad = {
            **valid_subsystem_stabilizer_kwargs_bs913,
            **_wrap_pauli_fields(override),
        }
        SubsystemStabilizerCodeData(**bad)


# ---------------------------------------------------------------------------
# CSSCodeData: cached derivations and trivial aliases
# ---------------------------------------------------------------------------


def test_css_code_data_stabilizer_generators_422(
    valid_css_kwargs_422, expected_css_props_422,
):
    code = CSSCodeData(**valid_css_kwargs_422)
    assert code.stabilizer_generators == expected_css_props_422["stabilizer_generators"]


def test_css_code_data_stabilizer_matrix_block_split_422(valid_css_kwargs_422):
    """X-block in ``[:, :n)`` matches ``H_X``; Z-block in ``[:, n:)`` matches ``H_Z``."""
    code = CSSCodeData(**valid_css_kwargs_422)
    n = code.n
    x_rows = code.H_X.shape[0]
    assert np.array_equal(code.stabilizer_matrix[:x_rows, :n], code.H_X)
    assert np.array_equal(
        code.stabilizer_matrix[:x_rows, n:], np.zeros_like(code.H_X),
    )
    assert np.array_equal(
        code.stabilizer_matrix[x_rows:, :n], np.zeros_like(code.H_Z),
    )
    assert np.array_equal(code.stabilizer_matrix[x_rows:, n:], code.H_Z)


def test_css_code_data_gauge_matrix_block_split_422(valid_css_kwargs_422):
    """``gauge_matrix`` is a trivial alias of ``stabilizer_matrix``."""
    code = CSSCodeData(**valid_css_kwargs_422)
    n = code.n
    x_rows = code.H_X.shape[0]
    assert np.array_equal(code.gauge_matrix[:x_rows, :n], code.H_X)
    assert np.array_equal(code.gauge_matrix[x_rows:, n:], code.H_Z)


@pytest.mark.parametrize(
    "gauge_attr,stabilizer_attr",
    [
        pytest.param("gauge_X", "H_X", id="gauge_X_aliases_H_X"),
        pytest.param("gauge_Z", "H_Z", id="gauge_Z_aliases_H_Z"),
        pytest.param(
            "gauge_generators", "stabilizer_generators",
            id="gauge_generators_aliases_stabilizer_generators",
        ),
        pytest.param(
            "gauge_matrix", "stabilizer_matrix",
            id="gauge_matrix_aliases_stabilizer_matrix",
        ),
    ],
)
def test_css_code_data_trivial_alias_422(
    valid_css_kwargs_422, gauge_attr, stabilizer_attr,
):
    code = CSSCodeData(**valid_css_kwargs_422)
    actual = getattr(code, gauge_attr)
    expected = getattr(code, stabilizer_attr)
    if isinstance(actual, np.ndarray):
        assert np.array_equal(actual, expected)
    else:
        assert actual == expected


def test_css_code_data_H_X_H_Z_commute_422(valid_css_kwargs_422):
    """CSS symplectic commutation: ``H_X @ H_Z.T == 0 mod 2``."""
    code = CSSCodeData(**valid_css_kwargs_422)
    product = (code.H_X.astype(int) @ code.H_Z.T.astype(int)) % 2
    assert np.array_equal(product, np.zeros_like(product))


def test_css_code_data_stabilizer_generators_steane(
    valid_css_kwargs_steane, expected_css_props_steane,
):
    code = CSSCodeData(**valid_css_kwargs_steane)
    assert code.stabilizer_generators == expected_css_props_steane[
        "stabilizer_generators"
    ]


def test_css_code_data_stabilizer_matrix_block_split_steane(valid_css_kwargs_steane):
    code = CSSCodeData(**valid_css_kwargs_steane)
    n = code.n
    x_rows = code.H_X.shape[0]
    assert np.array_equal(code.stabilizer_matrix[:x_rows, :n], code.H_X)
    assert np.array_equal(
        code.stabilizer_matrix[:x_rows, n:], np.zeros_like(code.H_X),
    )
    assert np.array_equal(
        code.stabilizer_matrix[x_rows:, :n], np.zeros_like(code.H_Z),
    )
    assert np.array_equal(code.stabilizer_matrix[x_rows:, n:], code.H_Z)


def test_css_code_data_H_X_H_Z_commute_steane(valid_css_kwargs_steane):
    code = CSSCodeData(**valid_css_kwargs_steane)
    product = (code.H_X.astype(int) @ code.H_Z.T.astype(int)) % 2
    assert np.array_equal(product, np.zeros_like(product))


# ---------------------------------------------------------------------------
# StabilizerCodeData: cached derivations and trivial aliases
# ---------------------------------------------------------------------------


def test_stabilizer_code_data_stabilizer_matrix_5qubit(
    valid_stabilizer_kwargs_5qubit, expected_stabilizer_props_5qubit,
):
    code = StabilizerCodeData(**valid_stabilizer_kwargs_5qubit)
    expected = expected_stabilizer_props_5qubit["stabilizer_matrix"]
    assert code.stabilizer_matrix.shape == (4, 2 * 5)
    assert np.array_equal(code.stabilizer_matrix, expected)


def test_stabilizer_code_data_stabilizer_matrix_symplectic_encoding_5qubit(
    valid_stabilizer_kwargs_5qubit,
):
    """X-block / Z-block agree with the Pauli-string assembly."""
    code = StabilizerCodeData(**valid_stabilizer_kwargs_5qubit)
    n = code.n
    m = len(code.stabilizer_generators)
    expected_x = np.zeros((m, n), dtype=np.uint8)
    expected_z = np.zeros((m, n), dtype=np.uint8)
    for row, pauli in enumerate(code.stabilizer_generators):
        for col, char in enumerate(pauli):
            if char in ("X", "Y"):
                expected_x[row, col] = 1
            if char in ("Z", "Y"):
                expected_z[row, col] = 1
    assert np.array_equal(code.stabilizer_matrix[:, :n], expected_x)
    assert np.array_equal(code.stabilizer_matrix[:, n:], expected_z)


@pytest.mark.parametrize(
    "gauge_attr,stabilizer_attr",
    [
        pytest.param(
            "gauge_generators", "stabilizer_generators",
            id="gauge_generators_aliases_stabilizer_generators",
        ),
        pytest.param(
            "gauge_matrix", "stabilizer_matrix",
            id="gauge_matrix_aliases_stabilizer_matrix",
        ),
    ],
)
def test_stabilizer_code_data_trivial_alias_5qubit(
    valid_stabilizer_kwargs_5qubit, gauge_attr, stabilizer_attr,
):
    code = StabilizerCodeData(**valid_stabilizer_kwargs_5qubit)
    actual = getattr(code, gauge_attr)
    expected = getattr(code, stabilizer_attr)
    if isinstance(actual, np.ndarray):
        assert np.array_equal(actual, expected)
    else:
        assert actual == expected


# ---------------------------------------------------------------------------
# SubsystemCSSCodeData: cached derivations and seeded S-fields
# ---------------------------------------------------------------------------


def test_subsystem_css_code_data_H_X_auto_derived_bs913(
    valid_subsystem_css_kwargs_bs913, expected_subsystem_css_props_bs913,
):
    """No ``declared_H_X``: ``H_X`` first-access returns the canonical RREF basis."""
    code = SubsystemCSSCodeData(**valid_subsystem_css_kwargs_bs913)
    assert np.array_equal(code.H_X, expected_subsystem_css_props_bs913["H_X"])


def test_subsystem_css_code_data_H_Z_auto_derived_bs913(
    valid_subsystem_css_kwargs_bs913, expected_subsystem_css_props_bs913,
):
    """No ``declared_H_Z``: ``H_Z`` first-access returns the canonical RREF basis."""
    code = SubsystemCSSCodeData(**valid_subsystem_css_kwargs_bs913)
    assert np.array_equal(code.H_Z, expected_subsystem_css_props_bs913["H_Z"])


def test_subsystem_css_code_data_stabilizer_generators_bs913(
    valid_subsystem_css_kwargs_bs913, expected_subsystem_css_props_bs913,
):
    code = SubsystemCSSCodeData(**valid_subsystem_css_kwargs_bs913)
    assert code.stabilizer_generators == expected_subsystem_css_props_bs913[
        "stabilizer_generators"
    ]


def test_subsystem_css_code_data_stabilizer_matrix_block_split_bs913(
    valid_subsystem_css_kwargs_bs913, expected_subsystem_css_props_bs913,
):
    """X-block agrees with ``H_X`` rows; Z-block agrees with ``H_Z`` rows."""
    code = SubsystemCSSCodeData(**valid_subsystem_css_kwargs_bs913)
    n = code.n
    x_rows = code.H_X.shape[0]
    assert np.array_equal(code.stabilizer_matrix[:x_rows, :n], code.H_X)
    assert np.array_equal(
        code.stabilizer_matrix[:x_rows, n:], np.zeros_like(code.H_X),
    )
    assert np.array_equal(
        code.stabilizer_matrix[x_rows:, :n], np.zeros_like(code.H_Z),
    )
    assert np.array_equal(code.stabilizer_matrix[x_rows:, n:], code.H_Z)


def test_subsystem_css_code_data_gauge_generators_bs913(
    valid_subsystem_css_kwargs_bs913, expected_subsystem_css_props_bs913,
):
    code = SubsystemCSSCodeData(**valid_subsystem_css_kwargs_bs913)
    assert code.gauge_generators == expected_subsystem_css_props_bs913[
        "gauge_generators"
    ]


def test_subsystem_css_code_data_gauge_matrix_block_split_bs913(
    valid_subsystem_css_kwargs_bs913,
):
    """X-block agrees with ``gauge_X``; Z-block agrees with ``gauge_Z``."""
    code = SubsystemCSSCodeData(**valid_subsystem_css_kwargs_bs913)
    n = code.n
    g_x = code.gauge_X.shape[0]
    assert np.array_equal(code.gauge_matrix[:g_x, :n], code.gauge_X)
    assert np.array_equal(
        code.gauge_matrix[:g_x, n:], np.zeros_like(code.gauge_X),
    )
    assert np.array_equal(
        code.gauge_matrix[g_x:, :n], np.zeros_like(code.gauge_Z),
    )
    assert np.array_equal(code.gauge_matrix[g_x:, n:], code.gauge_Z)


def test_subsystem_css_code_data_H_X_H_Z_commute_bs913(
    valid_subsystem_css_kwargs_bs913,
):
    """CSS-shape derived ``H_X`` / ``H_Z`` commute: ``H_X @ H_Z.T == 0 mod 2``."""
    code = SubsystemCSSCodeData(**valid_subsystem_css_kwargs_bs913)
    product = (code.H_X.astype(int) @ code.H_Z.T.astype(int)) % 2
    assert np.array_equal(product, np.zeros_like(product))


# ---------------------------------------------------------------------------
# SubsystemStabilizerCodeData: cached derivations
# ---------------------------------------------------------------------------


def _symplectic_commutes(a, b, n):
    """Return True iff rows of ``a`` (symplectic ``(*, 2n)``) commute with rows of ``b``."""
    a_int = a.astype(int)
    b_int = b.astype(int)
    a_x, a_z = a_int[:, :n], a_int[:, n:]
    b_x, b_z = b_int[:, :n], b_int[:, n:]
    commutator = (a_x @ b_z.T + a_z @ b_x.T) % 2
    return np.array_equal(commutator, np.zeros_like(commutator))


def test_subsystem_stabilizer_code_data_stabilizer_generators_auto_bs913(
    valid_subsystem_stabilizer_kwargs_bs913,
    expected_subsystem_stabilizer_props_bs913,
):
    """No ``declared_stabilizer_generators``: returns the symplectic-RREF default."""
    code = SubsystemStabilizerCodeData(
        **valid_subsystem_stabilizer_kwargs_bs913,
    )
    assert code.stabilizer_generators == expected_subsystem_stabilizer_props_bs913[
        "stabilizer_generators"
    ]


def test_subsystem_stabilizer_code_data_stabilizer_matrix_auto_bs913(
    valid_subsystem_stabilizer_kwargs_bs913,
    expected_subsystem_stabilizer_props_bs913,
):
    code = SubsystemStabilizerCodeData(
        **valid_subsystem_stabilizer_kwargs_bs913,
    )
    expected = expected_subsystem_stabilizer_props_bs913["stabilizer_matrix"]
    assert code.stabilizer_matrix.shape == (4, 2 * 9)
    assert np.array_equal(code.stabilizer_matrix, expected)


def test_subsystem_stabilizer_code_data_stabilizer_matrix_symplectic_encoding_bs913(
    valid_subsystem_stabilizer_kwargs_bs913,
):
    """X-block / Z-block agree with the Pauli-string assembly."""
    code = SubsystemStabilizerCodeData(
        **valid_subsystem_stabilizer_kwargs_bs913,
    )
    n = code.n
    m = len(code.stabilizer_generators)
    expected_x = np.zeros((m, n), dtype=np.uint8)
    expected_z = np.zeros((m, n), dtype=np.uint8)
    for row, pauli in enumerate(code.stabilizer_generators):
        for col, char in enumerate(pauli):
            if char in ("X", "Y"):
                expected_x[row, col] = 1
            if char in ("Z", "Y"):
                expected_z[row, col] = 1
    assert np.array_equal(code.stabilizer_matrix[:, :n], expected_x)
    assert np.array_equal(code.stabilizer_matrix[:, n:], expected_z)


def test_subsystem_stabilizer_code_data_gauge_matrix_bs913(
    valid_subsystem_stabilizer_kwargs_bs913,
    expected_subsystem_stabilizer_props_bs913,
):
    code = SubsystemStabilizerCodeData(
        **valid_subsystem_stabilizer_kwargs_bs913,
    )
    expected = expected_subsystem_stabilizer_props_bs913["gauge_matrix"]
    assert code.gauge_matrix.shape == (12, 2 * 9)
    assert np.array_equal(code.gauge_matrix, expected)


def test_subsystem_stabilizer_code_data_gauge_matrix_symplectic_encoding_bs913(
    valid_subsystem_stabilizer_kwargs_bs913,
):
    """X-block / Z-block agree with the Pauli-string assembly of ``gauge_generators``."""
    code = SubsystemStabilizerCodeData(
        **valid_subsystem_stabilizer_kwargs_bs913,
    )
    n = code.n
    g = len(code.gauge_generators)
    expected_x = np.zeros((g, n), dtype=np.uint8)
    expected_z = np.zeros((g, n), dtype=np.uint8)
    for row, pauli in enumerate(code.gauge_generators):
        for col, char in enumerate(pauli):
            if char in ("X", "Y"):
                expected_x[row, col] = 1
            if char in ("Z", "Y"):
                expected_z[row, col] = 1
    assert np.array_equal(code.gauge_matrix[:, :n], expected_x)
    assert np.array_equal(code.gauge_matrix[:, n:], expected_z)


def test_subsystem_stabilizer_code_data_stabilizer_commutes_with_gauges_bs913(
    valid_subsystem_stabilizer_kwargs_bs913,
):
    """Auto-derived stabilizer rows commute symplectically with every gauge row."""
    code = SubsystemStabilizerCodeData(
        **valid_subsystem_stabilizer_kwargs_bs913,
    )
    assert _symplectic_commutes(code.stabilizer_matrix, code.gauge_matrix, code.n)


# ---------------------------------------------------------------------------
# Empty (0, 2n) stabilizer / gauge matrix corner case
# ---------------------------------------------------------------------------


def test_stabilizer_code_data_empty_stabilizer_matrix_2qubit(
    valid_stabilizer_kwargs_2qubit_zero_rank,
):
    """``stabilizer_generators = ()`` gives ``stabilizer_matrix.shape == (0, 2n)``."""
    code = StabilizerCodeData(**valid_stabilizer_kwargs_2qubit_zero_rank)
    assert code.stabilizer_matrix.shape == (0, 2 * code.n)


# ---------------------------------------------------------------------------
# Declared-field seeding for the subsystem code-data classes
# ---------------------------------------------------------------------------


def test_subsystem_css_code_data_H_X_seeded_bs913(
    valid_subsystem_css_kwargs_bs913, expected_subsystem_css_props_bs913,
):
    """With ``declared_H_X``, ``H_X`` returns the seed (not the auto-derived form)."""
    custom = expected_subsystem_css_props_bs913["custom_H_X"]
    code = SubsystemCSSCodeData(
        **valid_subsystem_css_kwargs_bs913, declared_H_X=custom,
    )
    assert np.array_equal(code.H_X, custom)
    assert not np.array_equal(code.H_X, expected_subsystem_css_props_bs913["H_X"])


def test_subsystem_css_code_data_H_Z_seeded_bs913(
    valid_subsystem_css_kwargs_bs913, expected_subsystem_css_props_bs913,
):
    """With ``declared_H_Z``, ``H_Z`` returns the seed (not the auto-derived form)."""
    custom = expected_subsystem_css_props_bs913["custom_H_Z"]
    code = SubsystemCSSCodeData(
        **valid_subsystem_css_kwargs_bs913, declared_H_Z=custom,
    )
    assert np.array_equal(code.H_Z, custom)
    assert not np.array_equal(code.H_Z, expected_subsystem_css_props_bs913["H_Z"])


def test_subsystem_css_code_data_mixed_seed_bs913(
    valid_subsystem_css_kwargs_bs913, expected_subsystem_css_props_bs913,
):
    """Seeding only ``H_X`` leaves ``H_Z`` to its auto-derived value."""
    custom_H_X = expected_subsystem_css_props_bs913["custom_H_X"]
    code = SubsystemCSSCodeData(
        **valid_subsystem_css_kwargs_bs913, declared_H_X=custom_H_X,
    )
    assert np.array_equal(code.H_X, custom_H_X)
    assert np.array_equal(code.H_Z, expected_subsystem_css_props_bs913["H_Z"])


def test_subsystem_stabilizer_code_data_stabilizer_generators_seeded_bs913(
    valid_subsystem_stabilizer_kwargs_bs913,
    expected_subsystem_stabilizer_props_bs913,
):
    """With ``declared_stabilizer_generators``, returns the seed (not the default)."""
    seed = expected_subsystem_stabilizer_props_bs913["custom_stabilizer_generators"]
    code = SubsystemStabilizerCodeData(
        **valid_subsystem_stabilizer_kwargs_bs913,
        declared_stabilizer_generators=seed,
    )
    assert code.stabilizer_generators == seed
    assert code.stabilizer_generators != expected_subsystem_stabilizer_props_bs913[
        "stabilizer_generators"
    ]


def test_subsystem_stabilizer_code_data_stabilizer_matrix_seeded_bs913(
    valid_subsystem_stabilizer_kwargs_bs913,
    expected_subsystem_stabilizer_props_bs913,
):
    """Seeded ``stabilizer_generators`` propagate to ``stabilizer_matrix``."""
    seed = expected_subsystem_stabilizer_props_bs913["custom_stabilizer_generators"]
    expected = expected_subsystem_stabilizer_props_bs913["custom_stabilizer_matrix"]
    code = SubsystemStabilizerCodeData(
        **valid_subsystem_stabilizer_kwargs_bs913,
        declared_stabilizer_generators=seed,
    )
    assert np.array_equal(code.stabilizer_matrix, expected)


# ---------------------------------------------------------------------------
# Seed identity and no re-derivation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "seed_kwarg_name,expected_field_name",
    [
        pytest.param("declared_H_X", "H_X", id="H_X"),
        pytest.param("declared_H_Z", "H_Z", id="H_Z"),
    ],
)
def test_subsystem_css_code_data_seed_mutation_does_not_leak_bs913(
    valid_subsystem_css_kwargs_bs913,
    expected_subsystem_css_props_bs913,
    seed_kwarg_name,
    expected_field_name,
):
    """Mutating the seed array after construction does not affect the dataclass field."""
    custom_key = f"custom_{expected_field_name}"
    seed = expected_subsystem_css_props_bs913[custom_key].copy()
    pristine = seed.copy()
    code = SubsystemCSSCodeData(
        **valid_subsystem_css_kwargs_bs913,
        **{seed_kwarg_name: seed},
    )
    seed[0, 0] ^= 1  # mutate the original seed array
    assert np.array_equal(getattr(code, expected_field_name), pristine)


@pytest.mark.parametrize(
    "seed_kwarg_name,expected_field_name",
    [
        pytest.param("declared_H_X", "H_X", id="H_X"),
        pytest.param("declared_H_Z", "H_Z", id="H_Z"),
    ],
)
def test_subsystem_css_code_data_seed_skips_derivation_bs913(
    valid_subsystem_css_kwargs_bs913,
    expected_subsystem_css_props_bs913,
    seed_kwarg_name,
    expected_field_name,
    monkeypatch,
):
    seed = expected_subsystem_css_props_bs913[f"custom_{expected_field_name}"]
    descriptor = SubsystemCSSCodeData.__dict__[expected_field_name]
    # Relies on the stdlib-internal attribute ``functools.cached_property.func``
    # to test that the derivation function is not invoked.
    monkeypatch.setattr(
        descriptor,
        "func",
        lambda self: pytest.fail(
            f"{expected_field_name} auto-derivation invoked despite seed",
        ),
    )
    code = SubsystemCSSCodeData(
        **valid_subsystem_css_kwargs_bs913, **{seed_kwarg_name: seed},
    )
    _ = getattr(code, expected_field_name)


def test_subsystem_stabilizer_code_data_seed_identity_bs913(
    valid_subsystem_stabilizer_kwargs_bs913,
    expected_subsystem_stabilizer_props_bs913,
):
    seed = expected_subsystem_stabilizer_props_bs913["custom_stabilizer_generators"]
    code = SubsystemStabilizerCodeData(
        **valid_subsystem_stabilizer_kwargs_bs913,
        declared_stabilizer_generators=seed,
    )
    assert code.stabilizer_generators is seed


def test_subsystem_stabilizer_code_data_seed_skips_derivation_bs913(
    valid_subsystem_stabilizer_kwargs_bs913,
    expected_subsystem_stabilizer_props_bs913,
    monkeypatch,
):
    seed = expected_subsystem_stabilizer_props_bs913["custom_stabilizer_generators"]
    descriptor = SubsystemStabilizerCodeData.__dict__["stabilizer_generators"]
    # Relies on the stdlib-internal attribute ``functools.cached_property.func``
    # to test that the derivation function is not invoked.
    monkeypatch.setattr(
        descriptor,
        "func",
        lambda self: pytest.fail(
            "stabilizer_generators auto-derivation invoked despite seed",
        ),
    )
    code = SubsystemStabilizerCodeData(
        **valid_subsystem_stabilizer_kwargs_bs913,
        declared_stabilizer_generators=seed,
    )
    _ = code.stabilizer_generators


# ---------------------------------------------------------------------------
# CSSCodeData: pure-CSS canonical logical-operator derivation
# ---------------------------------------------------------------------------


def test_css_code_data_pure_logical_operators_canonical_422(valid_css_kwargs_422):
    """Canonical pure-X / pure-Z input round-trips unchanged through the cached derivation."""
    code = CSSCodeData(**valid_css_kwargs_422)
    assert code.pure_logical_operators_X == _ppos("XXII", "XIXI")
    assert code.pure_logical_operators_Z == _ppos("ZIZI", "ZZII")


@pytest.mark.parametrize(
    "override,expected_pure_X,expected_pure_Z",
    [
        pytest.param(
            {"logical_operators_X": ("YYZZ", "XIXI")},
            ("XXII", "XIXI"),
            ("ZIZI", "ZZII"),
            id="mixed_L_X_0",
        ),
        pytest.param(
            {"logical_operators_X": ("XXII", "YZYZ")},
            ("XXII", "XIXI"),
            ("ZIZI", "ZZII"),
            id="mixed_L_X_1",
        ),
        pytest.param(
            {"logical_operators_Z": ("YXYX", "ZZII")},
            ("XXII", "XIXI"),
            ("ZIZI", "ZZII"),
            id="mixed_L_Z_0",
        ),
        pytest.param(
            {"logical_operators_Z": ("ZIZI", "YYXX")},
            ("XXII", "XIXI"),
            ("ZIZI", "ZZII"),
            id="mixed_L_Z_1",
        ),
    ],
)
def test_css_code_data_pure_logical_operators_canonicalizes_mixed_pauli_422(
    valid_css_kwargs_422, override, expected_pure_X, expected_pure_Z,
):
    """Mixed-Pauli coset representatives canonicalize to the pure-X / pure-Z form.

    Each override substitutes one row of either ``logical_operators_X`` or
    ``logical_operators_Z`` with a stabilizer-multiplied (mixed) coset
    representative; the non-substituted side stays canonical. The cached
    property recovers the canonical pure-shape form on both sides.
    """
    kwargs = {**valid_css_kwargs_422, **_wrap_pauli_fields(override)}
    code = CSSCodeData(**kwargs)
    assert code.pure_logical_operators_X == _ppos(*expected_pure_X)
    assert code.pure_logical_operators_Z == _ppos(*expected_pure_Z)


def test_css_code_data_pure_logical_operators_canonical_steane(
    valid_css_kwargs_steane,
):
    """Steane canonical inputs round-trip unchanged."""
    code = CSSCodeData(**valid_css_kwargs_steane)
    assert code.pure_logical_operators_X == _ppos("XXXXXXX")
    assert code.pure_logical_operators_Z == _ppos("ZZZZZZZ")


# ---------------------------------------------------------------------------
# SubsystemCSSCodeData: pure-CSS canonical logical-operator derivation
# ---------------------------------------------------------------------------


def test_subsystem_css_code_data_pure_logical_operators_canonical_bs913(
    valid_subsystem_css_kwargs_bs913,
):
    """Canonical pure-X / pure-Z input round-trips unchanged for Bacon-Shor."""
    code = SubsystemCSSCodeData(**valid_subsystem_css_kwargs_bs913)
    assert code.pure_logical_operators_X == _ppos("XXXIIIIII")
    assert code.pure_logical_operators_Z == _ppos("ZIIZIIZII")


@pytest.mark.parametrize(
    "override,expected_pure_X,expected_pure_Z",
    [
        pytest.param(
            {"logical_operators_X": ("YXYZIZZIZ",)},
            ("XXXIIIIII",),
            ("ZIIZIIZII",),
            id="mixed_L_X",
        ),
        pytest.param(
            {"logical_operators_Z": ("YXXZIIYXX",)},
            ("XXXIIIIII",),
            ("ZIIZIIZII",),
            id="mixed_L_Z",
        ),
    ],
)
def test_subsystem_css_code_data_pure_logical_operators_canonicalizes_mixed_pauli_bs913(
    valid_subsystem_css_kwargs_bs913,
    override,
    expected_pure_X,
    expected_pure_Z,
):
    """Mixed-Pauli coset representatives canonicalize to the pure-X / pure-Z form.

    Bacon-Shor mixed-Pauli substitutions parallel the existing
    ``test_subsystem_css_code_data_accepts_mixed_pauli_logical_operators``
    cases; the cached property recovers the canonical pure-shape form
    on both sides.
    """
    kwargs = {**valid_subsystem_css_kwargs_bs913, **_wrap_pauli_fields(override)}
    code = SubsystemCSSCodeData(**kwargs)
    assert code.pure_logical_operators_X == _ppos(*expected_pure_X)
    assert code.pure_logical_operators_Z == _ppos(*expected_pure_Z)


# ---------------------------------------------------------------------------
# SubsystemCSSCodeData: H_X / H_Z gauge-combinations matrices
# ---------------------------------------------------------------------------


def test_subsystem_css_code_data_H_X_gauge_combinations_auto_bs913(
    valid_subsystem_css_kwargs_bs913, expected_subsystem_css_props_bs913,
):
    """No seed: ``H_X_gauge_combinations`` matches the catalog auto-derived value."""
    code = SubsystemCSSCodeData(**valid_subsystem_css_kwargs_bs913)
    assert np.array_equal(
        code.H_X_gauge_combinations,
        expected_subsystem_css_props_bs913["H_X_gauge_combinations"],
    )


def test_subsystem_css_code_data_H_Z_gauge_combinations_auto_bs913(
    valid_subsystem_css_kwargs_bs913, expected_subsystem_css_props_bs913,
):
    """No seed: ``H_Z_gauge_combinations`` matches the catalog auto-derived value."""
    code = SubsystemCSSCodeData(**valid_subsystem_css_kwargs_bs913)
    assert np.array_equal(
        code.H_Z_gauge_combinations,
        expected_subsystem_css_props_bs913["H_Z_gauge_combinations"],
    )


def test_subsystem_css_code_data_H_X_gauge_combinations_seeded_bs913(
    valid_subsystem_css_kwargs_bs913, expected_subsystem_css_props_bs913,
):
    """With ``declared_H_X``, combinations track the textbook custom seed."""
    custom_H_X = expected_subsystem_css_props_bs913["custom_H_X"]
    code = SubsystemCSSCodeData(
        **valid_subsystem_css_kwargs_bs913, declared_H_X=custom_H_X,
    )
    assert np.array_equal(
        code.H_X_gauge_combinations,
        expected_subsystem_css_props_bs913["custom_H_X_gauge_combinations"],
    )


def test_subsystem_css_code_data_H_Z_gauge_combinations_seeded_bs913(
    valid_subsystem_css_kwargs_bs913, expected_subsystem_css_props_bs913,
):
    """With ``declared_H_Z``, combinations track the textbook custom seed."""
    custom_H_Z = expected_subsystem_css_props_bs913["custom_H_Z"]
    code = SubsystemCSSCodeData(
        **valid_subsystem_css_kwargs_bs913, declared_H_Z=custom_H_Z,
    )
    assert np.array_equal(
        code.H_Z_gauge_combinations,
        expected_subsystem_css_props_bs913["custom_H_Z_gauge_combinations"],
    )


@pytest.mark.parametrize(
    "seed_kwargs",
    [
        pytest.param({}, id="auto"),
        pytest.param({"seed_X": True}, id="seeded"),
    ],
)
def test_subsystem_css_code_data_H_X_gauge_combinations_reconstructs_H_X_bs913(
    valid_subsystem_css_kwargs_bs913,
    expected_subsystem_css_props_bs913,
    seed_kwargs,
):
    """``combinations @ gauge_X == H_X (mod 2)`` is the load-bearing contract."""
    if seed_kwargs.get("seed_X"):
        extra = {"declared_H_X": expected_subsystem_css_props_bs913["custom_H_X"]}
    else:
        extra = {}
    code = SubsystemCSSCodeData(**valid_subsystem_css_kwargs_bs913, **extra)
    reconstructed = (
        code.H_X_gauge_combinations.astype(int) @ code.gauge_X.astype(int)
    ) % 2
    assert np.array_equal(reconstructed.astype(np.uint8), code.H_X)


@pytest.mark.parametrize(
    "seed_kwargs",
    [
        pytest.param({}, id="auto"),
        pytest.param({"seed_Z": True}, id="seeded"),
    ],
)
def test_subsystem_css_code_data_H_Z_gauge_combinations_reconstructs_H_Z_bs913(
    valid_subsystem_css_kwargs_bs913,
    expected_subsystem_css_props_bs913,
    seed_kwargs,
):
    """``combinations @ gauge_Z == H_Z (mod 2)`` is the load-bearing contract."""
    if seed_kwargs.get("seed_Z"):
        extra = {"declared_H_Z": expected_subsystem_css_props_bs913["custom_H_Z"]}
    else:
        extra = {}
    code = SubsystemCSSCodeData(**valid_subsystem_css_kwargs_bs913, **extra)
    reconstructed = (
        code.H_Z_gauge_combinations.astype(int) @ code.gauge_Z.astype(int)
    ) % 2
    assert np.array_equal(reconstructed.astype(np.uint8), code.H_Z)


def test_subsystem_css_code_data_H_X_gauge_combinations_read_only_bs913(
    valid_subsystem_css_kwargs_bs913,
):
    """``H_X_gauge_combinations`` returns a read-only array."""
    code = SubsystemCSSCodeData(**valid_subsystem_css_kwargs_bs913)
    assert code.H_X_gauge_combinations.flags.writeable is False


def test_subsystem_css_code_data_H_Z_gauge_combinations_read_only_bs913(
    valid_subsystem_css_kwargs_bs913,
):
    """``H_Z_gauge_combinations`` returns a read-only array."""
    code = SubsystemCSSCodeData(**valid_subsystem_css_kwargs_bs913)
    assert code.H_Z_gauge_combinations.flags.writeable is False


def test_subsystem_css_code_data_H_X_gauge_combinations_shape_bs913(
    valid_subsystem_css_kwargs_bs913,
):
    """Shape is ``(m_X, g_X)`` for the Bacon-Shor fixture (``(2, 6)``)."""
    code = SubsystemCSSCodeData(**valid_subsystem_css_kwargs_bs913)
    assert code.H_X_gauge_combinations.shape == (
        code.H_X.shape[0], code.gauge_X.shape[0],
    )


def test_subsystem_css_code_data_H_Z_gauge_combinations_shape_bs913(
    valid_subsystem_css_kwargs_bs913,
):
    """Shape is ``(m_Z, g_Z)`` for the Bacon-Shor fixture (``(2, 6)``)."""
    code = SubsystemCSSCodeData(**valid_subsystem_css_kwargs_bs913)
    assert code.H_Z_gauge_combinations.shape == (
        code.H_Z.shape[0], code.gauge_Z.shape[0],
    )


# ---------------------------------------------------------------------------
# SubsystemStabilizerCodeData: stabilizer-gauge-combinations matrix
# ---------------------------------------------------------------------------


def test_subsystem_stabilizer_code_data_stabilizer_gauge_combinations_auto_bs913(
    valid_subsystem_stabilizer_kwargs_bs913,
    expected_subsystem_stabilizer_props_bs913,
):
    """No seed: ``stabilizer_gauge_combinations`` matches the catalog auto-derived value."""
    code = SubsystemStabilizerCodeData(**valid_subsystem_stabilizer_kwargs_bs913)
    assert np.array_equal(
        code.stabilizer_gauge_combinations,
        expected_subsystem_stabilizer_props_bs913[
            "stabilizer_gauge_combinations"
        ],
    )


def test_subsystem_stabilizer_code_data_stabilizer_gauge_combinations_seeded_bs913(
    valid_subsystem_stabilizer_kwargs_bs913,
    expected_subsystem_stabilizer_props_bs913,
):
    """With ``declared_stabilizer_generators``, combinations track the textbook seed."""
    seed = expected_subsystem_stabilizer_props_bs913["custom_stabilizer_generators"]
    code = SubsystemStabilizerCodeData(
        **valid_subsystem_stabilizer_kwargs_bs913,
        declared_stabilizer_generators=seed,
    )
    assert np.array_equal(
        code.stabilizer_gauge_combinations,
        expected_subsystem_stabilizer_props_bs913[
            "custom_stabilizer_gauge_combinations"
        ],
    )


@pytest.mark.parametrize(
    "seed_kwargs",
    [
        pytest.param({}, id="auto"),
        pytest.param({"seed": True}, id="seeded"),
    ],
)
def test_subsystem_stabilizer_code_data_stabilizer_gauge_combinations_reconstructs_stabilizer_matrix_bs913(
    valid_subsystem_stabilizer_kwargs_bs913,
    expected_subsystem_stabilizer_props_bs913,
    seed_kwargs,
):
    """``combinations @ gauge_matrix == stabilizer_matrix (mod 2)`` locks the combinations contract."""
    if seed_kwargs.get("seed"):
        extra = {
            "declared_stabilizer_generators":
                expected_subsystem_stabilizer_props_bs913[
                    "custom_stabilizer_generators"
                ],
        }
    else:
        extra = {}
    code = SubsystemStabilizerCodeData(
        **valid_subsystem_stabilizer_kwargs_bs913, **extra,
    )
    reconstructed = (
        code.stabilizer_gauge_combinations.astype(int)
        @ code.gauge_matrix.astype(int)
    ) % 2
    assert np.array_equal(reconstructed.astype(np.uint8), code.stabilizer_matrix)


def test_subsystem_stabilizer_code_data_stabilizer_gauge_combinations_read_only_bs913(
    valid_subsystem_stabilizer_kwargs_bs913,
):
    """``stabilizer_gauge_combinations`` returns a read-only array."""
    code = SubsystemStabilizerCodeData(**valid_subsystem_stabilizer_kwargs_bs913)
    assert code.stabilizer_gauge_combinations.flags.writeable is False


def test_subsystem_stabilizer_code_data_stabilizer_gauge_combinations_shape_bs913(
    valid_subsystem_stabilizer_kwargs_bs913,
):
    """Shape is ``(m, g)`` for the Bacon-Shor fixture (``(4, 12)``)."""
    code = SubsystemStabilizerCodeData(**valid_subsystem_stabilizer_kwargs_bs913)
    assert code.stabilizer_gauge_combinations.shape == (
        code.stabilizer_matrix.shape[0], code.gauge_matrix.shape[0],
    )


# ---------------------------------------------------------------------------
# Cross-class consistency: SubsystemCSS gauge data via SubsystemStabilizer
# ---------------------------------------------------------------------------


def test_subsystem_css_and_stabilizer_share_stabilizer_matrix_bs913(
    valid_subsystem_css_kwargs_bs913,
    valid_subsystem_stabilizer_kwargs_from_bs913_subsystem_css,
):
    """Both representations of Bacon-Shor produce the same symplectic stabilizer matrix."""
    css = SubsystemCSSCodeData(**valid_subsystem_css_kwargs_bs913)
    stab = SubsystemStabilizerCodeData(
        **valid_subsystem_stabilizer_kwargs_from_bs913_subsystem_css,
    )
    # The two representations encode the same physical code via different
    # constructor surfaces; the derived symplectic ``stabilizer_matrix``
    # is the canonical algebraic invariant they must agree on.
    assert np.array_equal(css.stabilizer_matrix, stab.stabilizer_matrix)


def test_subsystem_css_and_stabilizer_share_stabilizer_generators_bs913(
    valid_subsystem_css_kwargs_bs913,
    valid_subsystem_stabilizer_kwargs_from_bs913_subsystem_css,
):
    """Both representations of Bacon-Shor produce the same canonical-RREF stabilizer Pauli generators."""
    css = SubsystemCSSCodeData(**valid_subsystem_css_kwargs_bs913)
    stab = SubsystemStabilizerCodeData(
        **valid_subsystem_stabilizer_kwargs_from_bs913_subsystem_css,
    )
    # Both derivations route through the same canonical-RREF reduction
    # on the symplectic gauge group; the resulting Pauli-string tuple is
    # therefore order- and content-identical.
    assert css.stabilizer_generators == stab.stabilizer_generators


def test_subsystem_css_H_X_gauge_combinations_match_stabilizer_X_block_bs913(
    valid_subsystem_css_kwargs_bs913,
    valid_subsystem_stabilizer_kwargs_from_bs913_subsystem_css,
):
    """X-stabilizer / X-gauge sub-block of ``stabilizer_gauge_combinations`` matches ``H_X_gauge_combinations``."""
    css = SubsystemCSSCodeData(**valid_subsystem_css_kwargs_bs913)
    stab = SubsystemStabilizerCodeData(
        **valid_subsystem_stabilizer_kwargs_from_bs913_subsystem_css,
    )
    # The shared ``stabilizer_generators`` lays out rows 0:2 as the two
    # X-stabilizers and rows 2:4 as the two Z-stabilizers (catalog
    # ordering). The conftest's 12-element ``gauge_generators`` packs
    # X-gauges into columns 0:6 and Z-gauges into 6:12. So the (X-stab,
    # X-gauge) sub-block at rows 0:2 / cols 0:6 is the CSS form's
    # ``H_X_gauge_combinations``.
    assert np.array_equal(
        css.H_X_gauge_combinations,
        stab.stabilizer_gauge_combinations[0:2, 0:6],
    )


def test_subsystem_css_H_Z_gauge_combinations_match_stabilizer_Z_block_bs913(
    valid_subsystem_css_kwargs_bs913,
    valid_subsystem_stabilizer_kwargs_from_bs913_subsystem_css,
):
    """Z-stabilizer / Z-gauge sub-block of ``stabilizer_gauge_combinations`` matches ``H_Z_gauge_combinations``."""
    css = SubsystemCSSCodeData(**valid_subsystem_css_kwargs_bs913)
    stab = SubsystemStabilizerCodeData(
        **valid_subsystem_stabilizer_kwargs_from_bs913_subsystem_css,
    )
    # Symmetric to the X-block check: rows 2:4 are the Z-stabilizers and
    # columns 6:12 are the Z-gauges in the conftest's gauge ordering,
    # so the (Z-stab, Z-gauge) sub-block of ``stabilizer_gauge_combinations``
    # is the CSS form's ``H_Z_gauge_combinations``.
    assert np.array_equal(
        css.H_Z_gauge_combinations,
        stab.stabilizer_gauge_combinations[2:4, 6:12],
    )


def test_subsystem_stabilizer_gauge_combinations_cross_blocks_are_zero_bs913(
    valid_subsystem_stabilizer_kwargs_from_bs913_subsystem_css,
):
    """Cross-sector blocks of ``stabilizer_gauge_combinations`` are zero.

    X-stabilizer rows have zero coefficients on Z-gauges and Z-stabilizer
    rows have zero coefficients on X-gauges; the CSS-shape gauge group
    has no cross-sector coupling.
    """
    stab = SubsystemStabilizerCodeData(
        **valid_subsystem_stabilizer_kwargs_from_bs913_subsystem_css,
    )
    # CSS-shape Bacon-Shor: each X-stabilizer is a product of X-gauges
    # only, and each Z-stabilizer is a product of Z-gauges only. With
    # rows 0:2 = X-stabilizers and rows 2:4 = Z-stabilizers, and columns
    # 0:6 = X-gauges and 6:12 = Z-gauges, the off-diagonal blocks
    # encoding "X-stab uses Z-gauge" and "Z-stab uses X-gauge" must
    # therefore be zero.
    assert np.array_equal(
        stab.stabilizer_gauge_combinations[0:2, 6:12],
        np.zeros((2, 6), dtype=np.uint8),
    )
    assert np.array_equal(
        stab.stabilizer_gauge_combinations[2:4, 0:6],
        np.zeros((2, 6), dtype=np.uint8),
    )


# ---------------------------------------------------------------------------
# Defensive immutability: read-only ndarray surfaces
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fixture_name,code_cls,attr_names",
    [
        pytest.param(
            "valid_css_kwargs_422", CSSCodeData,
            ("H_X", "H_Z", "stabilizer_matrix", "gauge_X", "gauge_Z", "gauge_matrix"),
            id="CSSCodeData",
        ),
        pytest.param(
            "valid_subsystem_css_kwargs_bs913", SubsystemCSSCodeData,
            (
                "gauge_X", "gauge_Z", "H_X", "H_Z",
                "stabilizer_matrix", "gauge_matrix",
                "H_X_gauge_combinations", "H_Z_gauge_combinations",
            ),
            id="SubsystemCSSCodeData",
        ),
        pytest.param(
            "valid_stabilizer_kwargs_5qubit", StabilizerCodeData,
            ("stabilizer_matrix", "gauge_matrix"),
            id="StabilizerCodeData",
        ),
        pytest.param(
            "valid_subsystem_stabilizer_kwargs_bs913", SubsystemStabilizerCodeData,
            ("stabilizer_matrix", "gauge_matrix", "stabilizer_gauge_combinations"),
            id="SubsystemStabilizerCodeData",
        ),
    ],
)
def test_ndarray_surfaces_are_read_only(request, fixture_name, code_cls, attr_names):
    """Every ndarray surface (stored field or derived matrix) is sealed read-only."""
    kwargs = request.getfixturevalue(fixture_name)
    code = code_cls(**kwargs)
    for attr in attr_names:
        arr = getattr(code, attr)
        assert arr.flags.writeable is False, f"{attr} is writeable"


def test_caller_supplied_ndarray_remains_writeable_after_construction_422():
    """Defensive copy isolates ``CSSCodeData`` from caller mutations of input H_X / H_Z."""
    h_x = np.array([[1, 1, 1, 1]], dtype=np.uint8)
    h_z = np.array([[1, 1, 1, 1]], dtype=np.uint8)
    CSSCodeData(
        n=4, k=2, d=2,
        H_X=h_x, H_Z=h_z,
        logical_operators_X=_ppos("XXII", "XIXI"),
        logical_operators_Z=_ppos("ZIZI", "ZZII"),
    )
    assert h_x.flags.writeable is True
    assert h_z.flags.writeable is True


def test_caller_supplied_ndarray_remains_writeable_after_construction_bs913():
    """Defensive copy isolates ``SubsystemCSSCodeData`` from caller mutations of input gauge_X / gauge_Z."""
    gauge_X = np.array(
        [[1, 0, 0, 1, 0, 0, 0, 0, 0],
         [0, 1, 0, 0, 1, 0, 0, 0, 0],
         [0, 0, 1, 0, 0, 1, 0, 0, 0],
         [0, 0, 0, 1, 0, 0, 1, 0, 0],
         [0, 0, 0, 0, 1, 0, 0, 1, 0],
         [0, 0, 0, 0, 0, 1, 0, 0, 1]],
        dtype=np.uint8,
    )
    gauge_Z = np.array(
        [[1, 1, 0, 0, 0, 0, 0, 0, 0],
         [0, 1, 1, 0, 0, 0, 0, 0, 0],
         [0, 0, 0, 1, 1, 0, 0, 0, 0],
         [0, 0, 0, 0, 1, 1, 0, 0, 0],
         [0, 0, 0, 0, 0, 0, 1, 1, 0],
         [0, 0, 0, 0, 0, 0, 0, 1, 1]],
        dtype=np.uint8,
    )
    SubsystemCSSCodeData(
        n=9, k=1, d=3,
        gauge_X=gauge_X, gauge_Z=gauge_Z,
        logical_operators_X=_ppos("XXXIIIIII"),
        logical_operators_Z=_ppos("ZIIZIIZII"),
    )
    assert gauge_X.flags.writeable is True
    assert gauge_Z.flags.writeable is True


# ---------------------------------------------------------------------------
# Defensive ValueError: invalid coset representatives and inconsistent seeds
# ---------------------------------------------------------------------------


def test_css_pure_logical_operators_X_invalid_coset_raises():
    """Accessing ``pure_logical_operators_X`` raises when a row's Z-component is outside ``rowspace(H_Z)``."""
    # 'YIII' has Z-component (1,0,0,0); H_Z = [[1,1,1,1]] has rowspace
    # {(0,0,0,0), (1,1,1,1)}, so (1,0,0,0) is not a stabilizer combination.
    code = CSSCodeData(
        n=4, k=2, d=2,
        H_X=np.array([[1, 1, 1, 1]], dtype=np.uint8),
        H_Z=np.array([[1, 1, 1, 1]], dtype=np.uint8),
        logical_operators_X=_ppos("YIII", "XIXI"),
        logical_operators_Z=_ppos("ZIZI", "ZZII"),
    )
    with pytest.raises(ValueError):
        code.pure_logical_operators_X


def test_css_pure_logical_operators_Z_invalid_coset_raises():
    """Accessing ``pure_logical_operators_Z`` raises when a row's X-component is outside ``rowspace(H_X)``."""
    # Symmetric to the X case: 'YIII' has X-component (1,0,0,0) not in
    # rowspace(H_X) = {(0,0,0,0), (1,1,1,1)}.
    code = CSSCodeData(
        n=4, k=2, d=2,
        H_X=np.array([[1, 1, 1, 1]], dtype=np.uint8),
        H_Z=np.array([[1, 1, 1, 1]], dtype=np.uint8),
        logical_operators_X=_ppos("XXII", "XIXI"),
        logical_operators_Z=_ppos("YIII", "ZZII"),
    )
    with pytest.raises(ValueError):
        code.pure_logical_operators_Z


def test_subsystem_css_pure_logical_operators_X_invalid_coset_raises(
    valid_subsystem_css_kwargs_bs913,
):
    """``SubsystemCSSCodeData.pure_logical_operators_X`` raises when Z-component is outside ``rowspace(H_Z)``."""
    # 'YIIIIIIII' has Z-component e_0 = (1,0,0,...,0); the auto-derived
    # H_Z rows are the two Bacon-Shor weight-6 Z-checks, both of which
    # have support on six qubits, so any F2 combination has weight in
    # {0, 6}. The single-bit vector e_0 is therefore not in the rowspace.
    kwargs = dict(valid_subsystem_css_kwargs_bs913)
    kwargs["logical_operators_X"] = _ppos("YIIIIIIII")
    code = SubsystemCSSCodeData(**kwargs)
    with pytest.raises(ValueError):
        code.pure_logical_operators_X


def test_subsystem_css_H_X_gauge_combinations_invalid_seed_raises(
    valid_subsystem_css_kwargs_bs913,
):
    """``SubsystemCSSCodeData.H_X_gauge_combinations`` raises when ``declared_H_X`` is outside ``rowspace(gauge_X)``."""
    # An X on the top row (qubits 0, 1, 2) has odd weight on each vertical
    # gauge pair (i, i+3), so it is outside rowspace(gauge_X); it is also
    # orthogonal to the derived Z-stabilizers, so construction accepts it
    # and the gauge-membership check is what rejects it.
    bad_h_x = np.array(
        [[1, 1, 1, 0, 0, 0, 0, 0, 0]], dtype=np.uint8,
    )
    code = SubsystemCSSCodeData(
        **valid_subsystem_css_kwargs_bs913, declared_H_X=bad_h_x,
    )
    with pytest.raises(ValueError):
        code.H_X_gauge_combinations


def test_subsystem_css_H_Z_gauge_combinations_invalid_seed_raises(
    valid_subsystem_css_kwargs_bs913,
):
    """``SubsystemCSSCodeData.H_Z_gauge_combinations`` raises when ``declared_H_Z`` is outside ``rowspace(gauge_Z)``."""
    # A Z on the left column (qubits 0, 3, 6) has odd weight on each
    # horizontal gauge pair, so it is outside rowspace(gauge_Z); it is also
    # orthogonal to the derived X-stabilizers, so construction accepts it
    # and the gauge-membership check is what rejects it.
    bad_h_z = np.array(
        [[1, 0, 0, 1, 0, 0, 1, 0, 0]], dtype=np.uint8,
    )
    code = SubsystemCSSCodeData(
        **valid_subsystem_css_kwargs_bs913, declared_H_Z=bad_h_z,
    )
    with pytest.raises(ValueError):
        code.H_Z_gauge_combinations


def test_subsystem_stabilizer_gauge_combinations_invalid_seed_raises(
    valid_subsystem_stabilizer_kwargs_bs913,
):
    """``SubsystemStabilizerCodeData.stabilizer_gauge_combinations`` raises when a seeded stabilizer is not in the gauge group."""
    # 'XIIIIIIII' (single-X on qubit 0) is not in the Bacon-Shor gauge
    # group, which is generated by weight-2 X-pairs and weight-2 Z-pairs.
    bad_stabs = _ppos("XIIIIIIII")
    code = SubsystemStabilizerCodeData(
        **valid_subsystem_stabilizer_kwargs_bs913,
        declared_stabilizer_generators=bad_stabs,
    )
    with pytest.raises(ValueError):
        code.stabilizer_gauge_combinations


# ---------------------------------------------------------------------------
# Construction rejection: CSS stabilizer orthogonality (mirrors CSS_ORTHOGONALITY)
# ---------------------------------------------------------------------------


def test_css_code_data_rejects_non_orthogonal_stabilizers(css_qecx_dict):
    """Construction rejects ``H_X @ H_Z.T != 0`` over GF(2), agreeing with CSS_ORTHOGONALITY."""
    def build_bad() -> CSSCodeData:
        # <row, row> = 1 mod 2, so the single X- and Z-checks anticommute.
        return CSSCodeData(
            n=2, k=1, d=1,
            H_X=np.array([[1, 1]], dtype=np.uint8),
            H_Z=np.array([[1, 0]], dtype=np.uint8),
            logical_operators_X=_ppos("XI"),
            logical_operators_Z=_ppos("ZI"),
        )

    def mutate(d: dict) -> None:
        d["code"]["H_X"] = [[1, 1]]
        d["code"]["H_Z"] = [[1, 0]]

    assert_construction_engine_agreement(
        build_bad, css_qecx_dict, mutate, "CSS_ORTHOGONALITY")


def test_subsystem_css_code_data_rejects_non_orthogonal_declared_stabilizers(
        subsystem_css_qecx_dict):
    """Construction rejects a non-orthogonal declared H_X / H_Z pair, agreeing with CSS_ORTHOGONALITY."""
    def build_bad() -> SubsystemCSSCodeData:
        # Effective stabilizers are the declared matrices; <row, row> = 1
        # mod 2 breaks X/Z commutation on the trivial [[4, 4, 1]] surface.
        return SubsystemCSSCodeData(
            n=4, k=4, d=1,
            gauge_X=np.zeros((0, 4), dtype=np.uint8),
            gauge_Z=np.zeros((0, 4), dtype=np.uint8),
            logical_operators_X=_ppos("XIII", "IXII", "IIXI", "IIIX"),
            logical_operators_Z=_ppos("ZIII", "IZII", "IIZI", "IIIZ"),
            declared_H_X=np.array([[1, 1, 0, 0]], dtype=np.uint8),
            declared_H_Z=np.array([[1, 0, 0, 0]], dtype=np.uint8),
        )

    def mutate(d: dict) -> None:
        d["code"]["H_X"] = [[1, 1, 0, 0]]
        d["code"]["H_Z"] = [[1, 0, 0, 0]]

    assert_construction_engine_agreement(
        build_bad, subsystem_css_qecx_dict, mutate, "CSS_ORTHOGONALITY")


# ---------------------------------------------------------------------------
# Cross-class consistency: CSS as SubsystemCSS; Stabilizer as SubsystemStabilizer;
# logical-pair anti-commutation
# ---------------------------------------------------------------------------


def test_css_as_subsystem_css_with_trivial_gauge_422(valid_css_kwargs_422):
    """CSS data and SubsystemCSS data with trivial gauge agree on canonical invariants."""
    css = CSSCodeData(**valid_css_kwargs_422)
    subsystem = SubsystemCSSCodeData(
        n=valid_css_kwargs_422["n"],
        k=valid_css_kwargs_422["k"],
        d=valid_css_kwargs_422["d"],
        gauge_X=valid_css_kwargs_422["H_X"],
        gauge_Z=valid_css_kwargs_422["H_Z"],
        logical_operators_X=valid_css_kwargs_422["logical_operators_X"],
        logical_operators_Z=valid_css_kwargs_422["logical_operators_Z"],
    )
    # For [[4, 2, 2]] the parity-check matrices are already in canonical
    # RREF (single rows), so the subsystem derivation produces the same
    # H_X / H_Z arrays and the same stabilizer-generator tuple.
    assert np.array_equal(css.stabilizer_matrix, subsystem.stabilizer_matrix)
    assert css.stabilizer_generators == subsystem.stabilizer_generators
    assert np.array_equal(css.H_X, subsystem.H_X)
    assert np.array_equal(css.H_Z, subsystem.H_Z)
    assert css.pure_logical_operators_X == subsystem.pure_logical_operators_X
    assert css.pure_logical_operators_Z == subsystem.pure_logical_operators_Z


def test_css_as_subsystem_css_with_trivial_gauge_steane(valid_css_kwargs_steane):
    """CSS data and SubsystemCSS data with trivial gauge agree on the canonical Steane invariants.

    The subsystem-CSS derivation routes H_X / H_Z through an additional
    RREF reduction so the row ordering may differ. Equivalence is checked
    on the RREF-canonicalised matrices and via the canonical pure-logical
    representatives.
    """
    css = CSSCodeData(**valid_css_kwargs_steane)
    subsystem = SubsystemCSSCodeData(
        n=valid_css_kwargs_steane["n"],
        k=valid_css_kwargs_steane["k"],
        d=valid_css_kwargs_steane["d"],
        gauge_X=valid_css_kwargs_steane["H_X"],
        gauge_Z=valid_css_kwargs_steane["H_Z"],
        logical_operators_X=valid_css_kwargs_steane["logical_operators_X"],
        logical_operators_Z=valid_css_kwargs_steane["logical_operators_Z"],
    )
    css_h_x_rref, _ = gf2_rref(np.array(css.H_X, dtype=np.uint8))
    sub_h_x_rref, _ = gf2_rref(np.array(subsystem.H_X, dtype=np.uint8))
    assert np.array_equal(css_h_x_rref, sub_h_x_rref)
    css_h_z_rref, _ = gf2_rref(np.array(css.H_Z, dtype=np.uint8))
    sub_h_z_rref, _ = gf2_rref(np.array(subsystem.H_Z, dtype=np.uint8))
    assert np.array_equal(css_h_z_rref, sub_h_z_rref)
    css_stab_rref, _ = gf2_rref(np.array(css.stabilizer_matrix, dtype=np.uint8))
    sub_stab_rref, _ = gf2_rref(
        np.array(subsystem.stabilizer_matrix, dtype=np.uint8),
    )
    assert np.array_equal(css_stab_rref, sub_stab_rref)
    assert css.pure_logical_operators_X == subsystem.pure_logical_operators_X
    assert css.pure_logical_operators_Z == subsystem.pure_logical_operators_Z


def test_stabilizer_as_subsystem_stabilizer_with_gauge_eq_stabilizers_5qubit(
    valid_stabilizer_kwargs_5qubit,
):
    """StabilizerCodeData and SubsystemStabilizerCodeData built from the same generators span the same stabilizer group."""
    # When the gauge group is abelian (i.e., it IS the stabilizer group),
    # the center-of-gauge derivation reduces to a symplectic-RREF of that
    # group. The derived basis differs from the input in general but
    # spans the same F2 rowspace, so RREF-canonical forms agree.
    stab = StabilizerCodeData(**valid_stabilizer_kwargs_5qubit)
    subsystem = SubsystemStabilizerCodeData(
        n=valid_stabilizer_kwargs_5qubit["n"],
        k=valid_stabilizer_kwargs_5qubit["k"],
        d=valid_stabilizer_kwargs_5qubit["d"],
        gauge_generators=valid_stabilizer_kwargs_5qubit["stabilizer_generators"],
        logical_operators_X=valid_stabilizer_kwargs_5qubit["logical_operators_X"],
        logical_operators_Z=valid_stabilizer_kwargs_5qubit["logical_operators_Z"],
    )
    stab_rref, _ = gf2_rref(np.array(stab.stabilizer_matrix, dtype=np.uint8))
    subsystem_rref, _ = gf2_rref(
        np.array(subsystem.stabilizer_matrix, dtype=np.uint8),
    )
    assert np.array_equal(stab_rref, subsystem_rref)


@pytest.mark.parametrize(
    "fixture_name,code_cls",
    [
        pytest.param(
            "valid_css_kwargs_422", CSSCodeData, id="CSSCodeData_422",
        ),
        pytest.param(
            "valid_stabilizer_kwargs_5qubit", StabilizerCodeData,
            id="StabilizerCodeData_513",
        ),
        pytest.param(
            "valid_subsystem_css_kwargs_bs913", SubsystemCSSCodeData,
            id="SubsystemCSSCodeData_bs913",
        ),
        pytest.param(
            "valid_subsystem_stabilizer_kwargs_bs913",
            SubsystemStabilizerCodeData,
            id="SubsystemStabilizerCodeData_bs913",
        ),
    ],
)
def test_logical_operator_anticommutation_pair(request, fixture_name, code_cls):
    """L_X[i] anti-commutes with L_Z[j] iff ``i == j``; otherwise they commute (mod 2)."""
    kwargs = request.getfixturevalue(fixture_name)
    code = code_cls(**kwargs)
    lx_sympl = paulis_to_symplectic(code.logical_operators_X, code.n)
    lz_sympl = paulis_to_symplectic(code.logical_operators_Z, code.n)
    n = code.n
    a_lx = lx_sympl[:, :n].astype(int)
    b_lx = lx_sympl[:, n:].astype(int)
    a_lz = lz_sympl[:, :n].astype(int)
    b_lz = lz_sympl[:, n:].astype(int)
    # Symplectic inner product: (a_lx . b_lz) + (b_lx . a_lz) mod 2.
    commutator = (a_lx @ b_lz.T + b_lx @ a_lz.T) % 2
    expected = np.eye(code.k, dtype=np.uint8)
    assert np.array_equal(commutator.astype(np.uint8), expected)


# ---------------------------------------------------------------------------
# Value-based equality and hashing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fixture_name,code_cls",
    [
        pytest.param("valid_css_kwargs_422", CSSCodeData, id="CSSCodeData"),
        pytest.param(
            "valid_stabilizer_kwargs_5qubit", StabilizerCodeData,
            id="StabilizerCodeData",
        ),
        pytest.param(
            "valid_subsystem_css_kwargs_bs913", SubsystemCSSCodeData,
            id="SubsystemCSSCodeData",
        ),
        pytest.param(
            "valid_subsystem_stabilizer_kwargs_bs913",
            SubsystemStabilizerCodeData,
            id="SubsystemStabilizerCodeData",
        ),
    ],
)
def test_code_data_equal_content_instances_equal_and_hash_equal(
    request, fixture_name, code_cls,
):
    """Independently constructed instances with equal content compare and hash equal."""
    kwargs = request.getfixturevalue(fixture_name)
    first = code_cls(**kwargs)
    second = code_cls(**kwargs)
    assert first == second
    assert hash(first) == hash(second)


@pytest.mark.parametrize(
    "fixture_name,code_cls,override",
    [
        pytest.param(
            "valid_css_kwargs_422", CSSCodeData,
            {"H_X": np.array([[1, 1, 0, 0]], dtype=np.uint8)},
            id="CSSCodeData_H_X_differs",
        ),
        pytest.param(
            "valid_stabilizer_kwargs_5qubit", StabilizerCodeData,
            {"stabilizer_generators": ("ZZZXI", "IXZZX", "XIXZZ", "ZXIXZ")},
            id="StabilizerCodeData_generator",
        ),
        pytest.param(
            "valid_subsystem_css_kwargs_bs913", SubsystemCSSCodeData,
            {"logical_operators_X": ("YXYZIZZIZ",)},
            id="SubsystemCSSCodeData_logical_X",
        ),
        pytest.param(
            "valid_subsystem_stabilizer_kwargs_bs913",
            SubsystemStabilizerCodeData,
            {"logical_operators_Z": ("YXXZIIYXX",)},
            id="SubsystemStabilizerCodeData_logical_Z",
        ),
    ],
)
def test_code_data_single_differing_field_unequal(
    request, fixture_name, code_cls, override,
):
    """A single differing declared field makes otherwise identical instances unequal."""
    kwargs = request.getfixturevalue(fixture_name)
    base = code_cls(**kwargs)
    changed = code_cls(**{**kwargs, **_wrap_pauli_fields(override)})
    assert base != changed


def test_code_data_cross_class_instances_unequal_422(valid_css_kwargs_422):
    """Different concrete classes never compare equal, even with agreeing content."""
    css = CSSCodeData(**valid_css_kwargs_422)
    # Trivial-gauge subsystem form of the same [[4, 2, 2]] code: all shared
    # observables agree, so only the concrete type distinguishes them.
    subsystem = SubsystemCSSCodeData(
        n=valid_css_kwargs_422["n"],
        k=valid_css_kwargs_422["k"],
        d=valid_css_kwargs_422["d"],
        gauge_X=valid_css_kwargs_422["H_X"],
        gauge_Z=valid_css_kwargs_422["H_Z"],
        logical_operators_X=valid_css_kwargs_422["logical_operators_X"],
        logical_operators_Z=valid_css_kwargs_422["logical_operators_Z"],
    )
    assert css != subsystem
    assert subsystem != css


def test_code_data_unrelated_type_comparison_is_unequal(valid_css_kwargs_422):
    """Comparison with an unrelated type reports unequal instead of raising."""
    code = CSSCodeData(**valid_css_kwargs_422)
    assert (code == "not code data") is False
    assert (code != "not code data") is True


def test_subsystem_css_code_data_seeded_with_derived_values_unequal_to_unseeded_bs913(
    valid_subsystem_css_kwargs_bs913,
):
    """Declaring the exact ``H_X`` / ``H_Z`` that derivation produces still marks the
    instance as authored, so it is unequal to the unseeded one; the effective matrices
    still match."""
    unseeded = SubsystemCSSCodeData(**valid_subsystem_css_kwargs_bs913)
    seeded = SubsystemCSSCodeData(
        **valid_subsystem_css_kwargs_bs913,
        declared_H_X=unseeded.H_X,
        declared_H_Z=unseeded.H_Z,
    )
    assert seeded != unseeded
    assert np.array_equal(seeded.H_X, unseeded.H_X)
    assert np.array_equal(seeded.H_Z, unseeded.H_Z)


def test_subsystem_stabilizer_code_data_seeded_with_derived_values_unequal_to_unseeded_bs913(
    valid_subsystem_stabilizer_kwargs_bs913,
):
    """Declaring the exact ``stabilizer_generators`` that derivation produces still marks
    the instance as authored, so it is unequal to the unseeded one; the effective
    generators still match."""
    unseeded = SubsystemStabilizerCodeData(
        **valid_subsystem_stabilizer_kwargs_bs913,
    )
    seeded = SubsystemStabilizerCodeData(
        **valid_subsystem_stabilizer_kwargs_bs913,
        declared_stabilizer_generators=unseeded.stabilizer_generators,
    )
    assert seeded != unseeded
    assert seeded.stabilizer_generators == unseeded.stabilizer_generators


def test_subsystem_css_code_data_divergent_seed_unequal_bs913(
    valid_subsystem_css_kwargs_bs913, expected_subsystem_css_props_bs913,
):
    """A valid-shaped but different ``declared_H_X`` makes the instance unequal to the unseeded one."""
    unseeded = SubsystemCSSCodeData(**valid_subsystem_css_kwargs_bs913)
    seeded = SubsystemCSSCodeData(
        **valid_subsystem_css_kwargs_bs913,
        declared_H_X=expected_subsystem_css_props_bs913["custom_H_X"],
    )
    assert seeded != unseeded


def test_subsystem_stabilizer_code_data_divergent_seed_unequal_bs913(
    valid_subsystem_stabilizer_kwargs_bs913,
    expected_subsystem_stabilizer_props_bs913,
):
    """A valid but different stabilizer-generator seed makes the instance unequal to the unseeded one."""
    unseeded = SubsystemStabilizerCodeData(
        **valid_subsystem_stabilizer_kwargs_bs913,
    )
    seeded = SubsystemStabilizerCodeData(
        **valid_subsystem_stabilizer_kwargs_bs913,
        declared_stabilizer_generators=(
            expected_subsystem_stabilizer_props_bs913[
                "custom_stabilizer_generators"
            ]
        ),
    )
    assert seeded != unseeded


def test_code_data_equal_instances_collapse_in_set_422(valid_css_kwargs_422):
    """Equal-content instances deduplicate to a single set entry."""
    first = CSSCodeData(**valid_css_kwargs_422)
    second = CSSCodeData(**valid_css_kwargs_422)
    assert len({first, second}) == 1


# ---------------------------------------------------------------------------
# Syndrome-operator counts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fixture_name", "code_cls", "expected_counts"),
    [
        pytest.param(
            "valid_css_kwargs_422",
            CSSCodeData,
            {SyndromeSource.H_X: 1, SyndromeSource.H_Z: 1},
            id="css",
        ),
        pytest.param(
            "valid_css_kwargs_shor913",
            CSSCodeData,
            {SyndromeSource.H_X: 2, SyndromeSource.H_Z: 6},
            id="css_shor913",
        ),
        pytest.param(
            "valid_stabilizer_kwargs_5qubit",
            StabilizerCodeData,
            {SyndromeSource.STABILIZER_GENERATORS: 4},
            id="stabilizer",
        ),
        pytest.param(
            "valid_subsystem_css_kwargs_bs913",
            SubsystemCSSCodeData,
            {SyndromeSource.GAUGE_X: 6, SyndromeSource.GAUGE_Z: 6},
            id="subsystem_css",
        ),
        pytest.param(
            "valid_subsystem_stabilizer_kwargs_bs913",
            SubsystemStabilizerCodeData,
            {SyndromeSource.GAUGE_GENERATORS: 12},
            id="subsystem_stabilizer",
        ),
    ],
)
def test_syndrome_operator_count_declared_sources(
    request, fixture_name, code_cls, expected_counts
):
    """Each source the class declares answers the operator count of the fixture's code."""
    code = code_cls(**request.getfixturevalue(fixture_name))
    # The case keeps one expectation per declared source.
    assert set(expected_counts) == set(code_cls.syndrome_sources)
    assert {
        source: code.syndrome_operator_count(source)
        for source in code_cls.syndrome_sources
    } == expected_counts


@pytest.mark.parametrize(
    ("fixture_name", "code_cls", "source"),
    [
        pytest.param(
            "valid_css_kwargs_422", CSSCodeData,
            SyndromeSource.GAUGE_X, id="css_gauge_X"),
        pytest.param(
            "valid_stabilizer_kwargs_5qubit", StabilizerCodeData,
            SyndromeSource.H_X, id="stabilizer_H_X"),
        pytest.param(
            "valid_subsystem_css_kwargs_bs913", SubsystemCSSCodeData,
            SyndromeSource.STABILIZER_GENERATORS, id="subsystem_css_stabilizer_generators"),
        pytest.param(
            "valid_subsystem_stabilizer_kwargs_bs913", SubsystemStabilizerCodeData,
            SyndromeSource.GAUGE_X, id="subsystem_stabilizer_gauge_X"),
    ],
)
def test_syndrome_operator_count_undeclared_source_is_none(
    request, fixture_name, code_cls, source
):
    """A source the class does not declare answers ``None``, readable field or not."""
    code = code_cls(**request.getfixturevalue(fixture_name))
    assert source not in code_cls.syndrome_sources
    assert code.syndrome_operator_count(source) is None


def test_syndrome_operator_count_seeded_stabilizers_undeclared_source_is_none(
    valid_subsystem_stabilizer_kwargs_bs913,
    expected_subsystem_stabilizer_props_bs913,
):
    """An authored stabilizer seed leaves ``stabilizer_generators`` a non-source of the code."""
    seed = expected_subsystem_stabilizer_props_bs913["custom_stabilizer_generators"]
    code = SubsystemStabilizerCodeData(
        **valid_subsystem_stabilizer_kwargs_bs913,
        declared_stabilizer_generators=seed,
    )
    # The seeded field is populated, so only the source guard can answer None.
    assert len(code.stabilizer_generators) == len(seed)
    assert code.syndrome_operator_count(SyndromeSource.STABILIZER_GENERATORS) is None
