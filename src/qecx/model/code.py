"""
code.py

Code data for QECX documents.

Contents
--------
- CodeData: Nominal base shared by every algebraic code-data class.
- AsymmetricDistance: Separate X- and Z-distances for codes where d_X != d_Z.
- CSSCodeData: Algebraic surface for a CSS code.
- StabilizerCodeData: Algebraic surface for a general stabilizer code.
- SubsystemCSSCodeData: Algebraic surface for a subsystem CSS code.
- SubsystemStabilizerCodeData: Algebraic surface for a subsystem stabilizer code.
"""
from __future__ import annotations

from abc import ABC
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType
from typing import ClassVar

import numpy as np
from beartype import beartype
from numpy.typing import NDArray

from ..algebra import (
    binary_rows_to_paulis,
    gf2_left_null_space,
    gf2_rref,
    gf2_solve_left,
    gf2_symplectic_inner_product,
    paulis_to_symplectic,
    symplectic_to_paulis,
)
from .primitives import PauliProductOperator
from .registers import SyndromeSource


def _validate_n_k(n: int, k: int) -> None:
    """Validate the ``(n, k)`` invariants shared by every algebraic code-data class.

    Raises:
        ValueError: If ``n < 1``, ``k < 1``, or ``k > n``.
    """
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    if k > n:
        raise ValueError(f"k must not exceed n, got k={k}, n={n}")


def _validate_distance(d: int | AsymmetricDistance) -> None:
    """Validate the code distance when given as a plain int; ``AsymmetricDistance`` bounds its own X and Z.

    Raises:
        ValueError: If ``d`` is an int less than 1.
    """
    if isinstance(d, int) and d < 1:
        raise ValueError(f"d must be at least 1, got {d}")


def _own_ndarray_field(instance, attr_name: str, n: int) -> None:
    """Validate the named ndarray field is 2-D with ``n`` columns and replace it with an owned read-only copy.

    Raises:
        ValueError: If the field is not two-dimensional or its column
            count is not ``n``.
    """
    arr = getattr(instance, attr_name)
    if arr.ndim != 2:
        raise ValueError(
            f"{attr_name} must be two-dimensional, "
            f"got ndim={arr.ndim}"
        )
    if arr.shape[1] != n:
        raise ValueError(
            f"{attr_name} must have {n} columns, "
            f"got shape={arr.shape}"
        )
    owned = np.asarray(arr).copy()
    owned.setflags(write=False)
    # object.__setattr__ bypasses the frozen-dataclass guard.
    object.__setattr__(instance, attr_name, owned)


def _validate_logical_operators_pair(instance, k: int, n: int) -> None:
    """Normalize the logical-operator pair to tuples and validate length-``k`` and per-entry length-``n`` invariants.

    Pauli-alphabet validation already runs in
    ``PauliProductOperator.__post_init__``.

    Raises:
        ValueError: If either field has length other than ``k`` or
            contains an entry whose length differs from ``n``.
    """
    for attr_name in ("logical_operators_X", "logical_operators_Z"):
        tup = getattr(instance, attr_name)
        if len(tup) != k:
            raise ValueError(
                f"{attr_name} must have length {k}, "
                f"got {len(tup)}"
            )
        _validate_pauli_field_lengths(instance, attr_name, n)


def _validate_pauli_field_lengths(
        instance, attr_name: str, n: int) -> None:
    """Normalize the named Pauli-sequence field to a tuple and validate each entry has length ``n``.

    Sequence input is stored as a tuple, the frozen class's canonical
    form, mirroring ``_own_ndarray_field`` for the matrix fields.

    Raises:
        ValueError: If any entry has length other than ``n``.
    """
    # object.__setattr__ bypasses the frozen-dataclass guard.
    object.__setattr__(instance, attr_name, tuple(getattr(instance, attr_name)))
    for entry in getattr(instance, attr_name):
        if len(entry) != n:
            raise ValueError(
                f"{attr_name} entries must have length {n}, "
                f"got {entry!r} of length {len(entry)}"
            )


def _validate_css_orthogonality(
        h_x: NDArray[np.uint8], h_z: NDArray[np.uint8]) -> None:
    """Validate the CSS commutation law ``H_X @ H_Z.T == 0`` over GF(2).

    Nothing is validated unless both matrices are two-dimensional with
    matching column counts.

    Raises:
        ValueError: If both matrices are two-dimensional with matching
            column counts and their GF(2) product has any nonzero entry.
    """
    if h_x.ndim != 2 or h_z.ndim != 2:
        return
    if h_x.shape[1] != h_z.shape[1]:
        return
    product = (h_x.astype(int) @ h_z.T.astype(int)) % 2
    if np.any(product != 0):
        raise ValueError(
            "H_X @ H_Z.T must be zero over GF(2); CSS codes require "
            "commuting X- and Z-stabilizers"
        )


def _array_key(arr: NDArray[np.uint8]) -> tuple[tuple[int, ...], bytes]:
    """Return the hashable value key ``(shape, raw bytes)`` of an array.

    Shape plus raw bytes determines the contents exactly for the owned,
    C-contiguous, fixed-dtype arrays held by the code-data classes.
    """
    return (arr.shape, arr.tobytes())


class CodeData(ABC):
    """Nominal base shared by every algebraic code-data class.

    ``CodeData`` should not be instantiated directly. Forward
    compatibility: subclass it instead, declaring the three class
    constants: the serialized code type, the syndrome sources the type
    carries, and the optional declared-seed fields.

    Attributes:
        code_type (ClassVar[str]): Code type the serialized form
            declares the class under.
        syndrome_sources (ClassVar[frozenset[SyndromeSource]]): Syndrome
            sources a code of the type carries.
        declared_seed_fields (ClassVar[frozenset[str]]): Code fields the
            serialized form admits as authored seeds of derived
            surfaces.
    """
    code_type: ClassVar[str]
    syndrome_sources: ClassVar[frozenset[SyndromeSource]]
    declared_seed_fields: ClassVar[frozenset[str]]

    @beartype
    def syndrome_operator_count(self, source: SyndromeSource) -> int | None:
        """Return how many syndrome operators the code carries for one source.

        Args:
            source (SyndromeSource): The addressed syndrome source.

        Returns:
            int | None: The operator count, or ``None`` for a source
            the code type does not carry. The answer is ``None`` there
            even when the field the source names is readable, as it is
            for an authored seed or a derived surface.
        """
        if source not in type(self).syndrome_sources:
            return None
        # The source's value is the name of the code field its checks come from.
        return len(getattr(self, source.value))


@beartype
@dataclass(frozen=True, slots=True)
class AsymmetricDistance:
    """Separate X- and Z-distances for codes where ``d_X`` differs from ``d_Z``.

    Both distances are positive integers: the minimum weight of an
    undetected Pauli error of the corresponding type.

    Attributes:
        X (int): Minimum weight of an undetected X-error.
        Z (int): Minimum weight of an undetected Z-error.
    """
    X: int
    Z: int

    def __post_init__(self) -> None:
        """Validate that both distances are at least one.

        Raises:
            ValueError: If ``X`` or ``Z`` is less than ``1``.
        """
        if self.X < 1:
            raise ValueError(f"X must be at least 1, got {self.X}")
        if self.Z < 1:
            raise ValueError(f"Z must be at least 1, got {self.Z}")


# Model dataclasses carry slots=True; the four code-data classes are the
# exception, because their cached_property accessors need an instance
# __dict__ to cache into (and to hold primed seeds).
@beartype
@dataclass(frozen=True, eq=False)
class CSSCodeData(CodeData):
    """Algebraic surface for a CSS code.

    Instances compare and hash by value over the declared field
    contents; comparison is type-strict across code-data classes.
    Certain coset-representative invariants are verified on first access
    of the derived ``pure_logical_operators_X`` / ``pure_logical_operators_Z``
    properties rather than at construction.

    Attributes:
        code_type (ClassVar[str]): Code type the serialized form
            declares the class under.
        syndrome_sources (ClassVar[frozenset[SyndromeSource]]): Syndrome
            sources a code of the type carries.
        declared_seed_fields (ClassVar[frozenset[str]]): Code fields the
            serialized form admits as authored seeds of derived
            surfaces.
        n (int): Physical-qubit count.
        k (int): Logical-qubit count.
        d (int | AsymmetricDistance): Code distance: a symmetric integer
            of at least 1, or split X/Z via ``AsymmetricDistance``.
        H_X (NDArray[np.uint8]): CSS X-stabilizer parity-check matrix,
            shape ``(m_X, n)``.
        H_Z (NDArray[np.uint8]): CSS Z-stabilizer parity-check matrix,
            shape ``(m_Z, n)``.
        logical_operators_X (tuple[PauliProductOperator, ...]): Length-``k``
            tuple of length-``n`` Pauli products. The canonical CSS choice
            is purely ``{"I", "X"}`` per row; other coset representatives
            obtained by multiplication with elements of the stabilizer
            group are also admitted.
        logical_operators_Z (tuple[PauliProductOperator, ...]): Length-``k``
            tuple of length-``n`` Pauli products. The canonical CSS choice
            is purely ``{"I", "Z"}`` per row; other coset representatives
            are also admitted.
        stabilizer_generators (tuple[PauliProductOperator, ...]): X-type
            Paulis from ``H_X`` rows followed by Z-type Paulis from
            ``H_Z`` rows.
        stabilizer_matrix (NDArray[np.uint8]): Symplectic-form view of
            ``stabilizer_generators``, shape ``(m_X + m_Z, 2n)``.
        pure_logical_operators_X (tuple[PauliProductOperator, ...]):
            Canonical pure-X representatives of ``logical_operators_X``
            within the stabilizer coset; each row purely ``{"I", "X"}``.
        pure_logical_operators_Z (tuple[PauliProductOperator, ...]):
            Canonical pure-Z representatives of ``logical_operators_Z``
            within the stabilizer coset; each row purely ``{"I", "Z"}``.
        gauge_X (NDArray[np.uint8]): Trivial-gauge alias of ``H_X``.
        gauge_Z (NDArray[np.uint8]): Trivial-gauge alias of ``H_Z``.
        gauge_generators (tuple[PauliProductOperator, ...]): Trivial-gauge
            alias of ``stabilizer_generators``.
        gauge_matrix (NDArray[np.uint8]): Trivial-gauge alias of
            ``stabilizer_matrix``.
    """
    code_type: ClassVar[str] = "css"
    syndrome_sources: ClassVar[frozenset[SyndromeSource]] = frozenset(
        {SyndromeSource.H_X, SyndromeSource.H_Z}
    )
    declared_seed_fields: ClassVar[frozenset[str]] = frozenset()

    n: int
    k: int
    d: int | AsymmetricDistance
    H_X: NDArray[np.uint8]
    H_Z: NDArray[np.uint8]
    logical_operators_X: Sequence[PauliProductOperator]
    logical_operators_Z: Sequence[PauliProductOperator]

    def __post_init__(self) -> None:
        """Replace ndarray fields with owned read-only copies and validate invariants.

        Raises:
            ValueError: If ``n < 1``, ``k < 1``, or ``k > n``.
            ValueError: If ``d`` is an int less than ``1``.
            ValueError: If ``H_X`` or ``H_Z`` is not two-dimensional or
                has a column count other than ``n``.
            ValueError: If ``H_X @ H_Z.T`` is nonzero over GF(2).
            ValueError: If ``logical_operators_X`` or
                ``logical_operators_Z`` has length other than ``k``, or
                if any entry has length other than ``n``.
        """
        _validate_n_k(self.n, self.k)
        _validate_distance(self.d)
        _own_ndarray_field(self, "H_X", self.n)
        _own_ndarray_field(self, "H_Z", self.n)
        _validate_css_orthogonality(self.H_X, self.H_Z)
        _validate_logical_operators_pair(self, self.k, self.n)

    def _comparison_key(self) -> tuple:
        """Return the hashable value key: every declared field in canonical form."""
        return (
            self.n,
            self.k,
            self.d,
            _array_key(self.H_X),
            _array_key(self.H_Z),
            self.logical_operators_X,
            self.logical_operators_Z,
        )

    def __eq__(self, other: object) -> bool:
        """Value equality: same concrete class and equal comparison key.

        Returns:
            bool: Whether the comparison keys agree; ``NotImplemented``
            (deferring to the reflected comparison) when ``other`` is of
            a different type.
        """
        if type(self) is not type(other):
            return NotImplemented
        return self._comparison_key() == other._comparison_key()

    def __hash__(self) -> int:
        """Hash over the same comparison key that equality uses.

        Returns:
            int: Hash of the comparison key.
        """
        return hash(self._comparison_key())

    @cached_property
    def stabilizer_generators(self) -> tuple[PauliProductOperator, ...]:
        """X-type Paulis from ``H_X`` rows followed by Z-type Paulis from ``H_Z`` rows."""
        return (
            *binary_rows_to_paulis(self.H_X, "X"),
            *binary_rows_to_paulis(self.H_Z, "Z"),
        )

    @cached_property
    def stabilizer_matrix(self) -> NDArray[np.uint8]:
        """Symplectic-form view of ``stabilizer_generators``, shape ``(m_X + m_Z, 2n)``."""
        matrix = paulis_to_symplectic(self.stabilizer_generators, self.n)
        matrix.setflags(write=False)
        return matrix

    @cached_property
    def pure_logical_operators_X(self) -> tuple[PauliProductOperator, ...]:
        """Canonical pure-X representatives of ``logical_operators_X`` within the stabilizer coset.

        Each row is purely ``{"I", "X"}``.
        """
        # Each row of logical_operators_X has symplectic decomposition
        # (a, b) with X-component a and Z-component b. Multiplying by a
        # Z-stabilizer combination c @ H_Z (which has zero X-component
        # and Z-component c @ H_Z) leaves a unchanged and replaces b
        # with b + c @ H_Z. Choosing c such that c @ H_Z == b cancels
        # the Z-component; the existence of such c is guaranteed for
        # valid CSS logicals (b lies in rowspace(H_Z)).
        sympl = paulis_to_symplectic(self.logical_operators_X, self.n)
        canonical = np.zeros_like(sympl)
        for i in range(sympl.shape[0]):
            x_component = sympl[i, :self.n]
            z_component = sympl[i, self.n:]
            if gf2_solve_left(self.H_Z, z_component) is None:
                raise ValueError(
                    f"logical_operators_X[{i}] is not a valid CSS coset "
                    f"representative: its Z-component is not in "
                    f"rowspace(H_Z)"
                )
            canonical[i, :self.n] = x_component
        return symplectic_to_paulis(canonical, self.n)

    @cached_property
    def pure_logical_operators_Z(self) -> tuple[PauliProductOperator, ...]:
        """Canonical pure-Z representatives of ``logical_operators_Z`` within the stabilizer coset.

        Each row is purely ``{"I", "Z"}``.
        """
        # Symmetric to pure_logical_operators_X: each row (a, b) is
        # canonicalized by multiplying by an X-stabilizer combination
        # c @ H_X that cancels the X-component a. The new X-component
        # is a + c @ H_X == 0 by construction; the Z-component b is
        # unchanged because X-stabilizers have zero Z-component.
        sympl = paulis_to_symplectic(self.logical_operators_Z, self.n)
        canonical = np.zeros_like(sympl)
        for i in range(sympl.shape[0]):
            x_component = sympl[i, :self.n]
            z_component = sympl[i, self.n:]
            if gf2_solve_left(self.H_X, x_component) is None:
                raise ValueError(
                    f"logical_operators_Z[{i}] is not a valid CSS coset "
                    f"representative: its X-component is not in "
                    f"rowspace(H_X)"
                )
            canonical[i, self.n:] = z_component
        return symplectic_to_paulis(canonical, self.n)

    @property
    def gauge_X(self) -> NDArray[np.uint8]:
        """Trivial-gauge alias returning ``self.H_X``."""
        return self.H_X

    @property
    def gauge_Z(self) -> NDArray[np.uint8]:
        """Trivial-gauge alias returning ``self.H_Z``."""
        return self.H_Z

    @property
    def gauge_generators(self) -> tuple[PauliProductOperator, ...]:
        """Trivial-gauge alias returning ``self.stabilizer_generators``."""
        return self.stabilizer_generators

    @property
    def gauge_matrix(self) -> NDArray[np.uint8]:
        """Trivial-gauge alias returning ``self.stabilizer_matrix``."""
        return self.stabilizer_matrix


@beartype
@dataclass(frozen=True, eq=False)
class StabilizerCodeData(CodeData):
    """Algebraic surface for a general stabilizer code.

    Instances compare and hash by value over the declared field
    contents; comparison is type-strict across code-data classes.

    Attributes:
        code_type (ClassVar[str]): Code type the serialized form
            declares the class under.
        syndrome_sources (ClassVar[frozenset[SyndromeSource]]): Syndrome
            sources a code of the type carries.
        declared_seed_fields (ClassVar[frozenset[str]]): Code fields the
            serialized form admits as authored seeds of derived
            surfaces.
        n (int): Physical-qubit count.
        k (int): Logical-qubit count.
        d (int | AsymmetricDistance): Code distance: a symmetric integer
            of at least 1, or split X/Z via ``AsymmetricDistance``.
        stabilizer_generators (tuple[PauliProductOperator, ...]):
            Pauli-product stabilizer generators of length ``n`` each.
        logical_operators_X (tuple[PauliProductOperator, ...]): Length-``k``
            tuple of length-``n`` Pauli products.
        logical_operators_Z (tuple[PauliProductOperator, ...]): Symmetric
            tuple for the Z-logicals.
        stabilizer_matrix (NDArray[np.uint8]): Symplectic-form view of
            ``stabilizer_generators``, shape ``(m, 2n)``.
        gauge_generators (tuple[PauliProductOperator, ...]): Trivial-gauge
            alias of ``stabilizer_generators``.
        gauge_matrix (NDArray[np.uint8]): Trivial-gauge alias of
            ``stabilizer_matrix``.
    """
    code_type: ClassVar[str] = "stabilizer"
    syndrome_sources: ClassVar[frozenset[SyndromeSource]] = frozenset(
        {SyndromeSource.STABILIZER_GENERATORS}
    )
    declared_seed_fields: ClassVar[frozenset[str]] = frozenset()

    n: int
    k: int
    d: int | AsymmetricDistance
    stabilizer_generators: Sequence[PauliProductOperator]
    logical_operators_X: Sequence[PauliProductOperator]
    logical_operators_Z: Sequence[PauliProductOperator]

    def __post_init__(self) -> None:
        """Validate representation invariants.

        Raises:
            ValueError: If ``n < 1``, ``k < 1``, or ``k > n``.
            ValueError: If ``d`` is an int less than ``1``.
            ValueError: If any entry in ``stabilizer_generators``,
                ``logical_operators_X``, or ``logical_operators_Z`` does
                not have length ``n``.
            ValueError: If ``len(logical_operators_X) != k`` or
                ``len(logical_operators_Z) != k``.
        """
        _validate_n_k(self.n, self.k)
        _validate_distance(self.d)
        _validate_pauli_field_lengths(self, "stabilizer_generators", self.n)
        _validate_logical_operators_pair(self, self.k, self.n)

    def _comparison_key(self) -> tuple:
        """Return the hashable value key: every declared field in canonical form."""
        return (
            self.n,
            self.k,
            self.d,
            self.stabilizer_generators,
            self.logical_operators_X,
            self.logical_operators_Z,
        )

    def __eq__(self, other: object) -> bool:
        """Value equality: same concrete class and equal comparison key.

        Returns:
            bool: Whether the comparison keys agree; ``NotImplemented``
            (deferring to the reflected comparison) when ``other`` is of
            a different type.
        """
        if type(self) is not type(other):
            return NotImplemented
        return self._comparison_key() == other._comparison_key()

    def __hash__(self) -> int:
        """Hash over the same comparison key that equality uses.

        Returns:
            int: Hash of the comparison key.
        """
        return hash(self._comparison_key())

    @cached_property
    def stabilizer_matrix(self) -> NDArray[np.uint8]:
        """Symplectic-form view of ``stabilizer_generators``, shape ``(m, 2n)``."""
        matrix = paulis_to_symplectic(self.stabilizer_generators, self.n)
        matrix.setflags(write=False)
        return matrix

    @property
    def gauge_generators(self) -> tuple[PauliProductOperator, ...]:
        """Trivial-gauge alias returning ``self.stabilizer_generators``."""
        return self.stabilizer_generators

    @property
    def gauge_matrix(self) -> NDArray[np.uint8]:
        """Trivial-gauge alias returning ``self.stabilizer_matrix``."""
        return self.stabilizer_matrix


@beartype
@dataclass(frozen=True, eq=False)
class SubsystemCSSCodeData(CodeData):
    """Algebraic surface for a subsystem CSS code.

    Instances compare and hash by value over the declared field
    contents, with an authored ``H_X`` / ``H_Z`` distinguished from a
    derived one: two codes with equal gauge data but differing on
    whether they declare a stabilizer matrix are unequal. Comparison is
    type-strict across code-data classes. Certain algebraic invariants,
    over coset representatives and gauge-combination consistency, are
    verified on first access of the corresponding derived property
    rather than at construction.

    Attributes:
        code_type (ClassVar[str]): Code type the serialized form
            declares the class under.
        syndrome_sources (ClassVar[frozenset[SyndromeSource]]): Syndrome
            sources a code of the type carries.
        declared_seed_fields (ClassVar[frozenset[str]]): Code fields the
            serialized form admits as authored seeds of derived
            surfaces.
        n (int): Physical-qubit count.
        k (int): Logical-qubit count.
        d (int | AsymmetricDistance): Code distance: a symmetric integer
            of at least 1, or split X/Z via ``AsymmetricDistance``.
        gauge_X (NDArray[np.uint8]): CSS-shape X-gauge generators,
            shape ``(g_X, n)``.
        gauge_Z (NDArray[np.uint8]): CSS-shape Z-gauge generators,
            shape ``(g_Z, n)``.
        logical_operators_X (tuple[PauliProductOperator, ...]): Length-``k``
            tuple of length-``n`` Pauli products. The canonical CSS choice
            is purely ``{"I", "X"}`` per row; other coset representatives
            obtained by multiplication with elements of the stabilizer
            group are also admitted.
        logical_operators_Z (tuple[PauliProductOperator, ...]): Length-``k``
            tuple of length-``n`` Pauli products. The canonical CSS choice
            is purely ``{"I", "Z"}`` per row; other coset representatives
            are also admitted.
        declared_H_X (NDArray[np.uint8] | None): Authored X-stabilizer
            parity-check matrix, shape ``(m_X, n)``, or ``None`` to derive
            it from the gauge group.
        declared_H_Z (NDArray[np.uint8] | None): Authored Z-stabilizer
            parity-check matrix, shape ``(m_Z, n)``, or ``None`` to derive
            it from the gauge group.
        H_X (NDArray[np.uint8]): Effective X-stabilizer parity-check
            matrix: ``declared_H_X`` when authored, else the derived
            basis, shape ``(m_X, n)``.
        H_Z (NDArray[np.uint8]): Effective Z-stabilizer parity-check
            matrix: ``declared_H_Z`` when authored, else the derived
            basis, shape ``(m_Z, n)``.
        stabilizer_generators (tuple[PauliProductOperator, ...]): X-type
            Paulis from ``H_X`` rows followed by Z-type Paulis from
            ``H_Z`` rows.
        stabilizer_matrix (NDArray[np.uint8]): Symplectic-form view of
            ``stabilizer_generators``.
        pure_logical_operators_X (tuple[PauliProductOperator, ...]):
            Canonical pure-X representatives of ``logical_operators_X``
            within the stabilizer coset; each row purely ``{"I", "X"}``.
        pure_logical_operators_Z (tuple[PauliProductOperator, ...]):
            Canonical pure-Z representatives of ``logical_operators_Z``
            within the stabilizer coset; each row purely ``{"I", "Z"}``.
        gauge_generators (tuple[PauliProductOperator, ...]): X-type
            Paulis from ``gauge_X`` rows followed by Z-type Paulis from
            ``gauge_Z`` rows.
        gauge_matrix (NDArray[np.uint8]): Symplectic-form view of
            ``gauge_generators``.
        H_X_gauge_combinations (NDArray[np.uint8]): F2 coefficient
            matrix expressing each row of ``H_X`` as a linear
            combination of ``gauge_X`` rows, shape ``(m_X, g_X)``.
        H_Z_gauge_combinations (NDArray[np.uint8]): F2 coefficient
            matrix expressing each row of ``H_Z`` as a linear
            combination of ``gauge_Z`` rows, shape ``(m_Z, g_Z)``.
    """
    code_type: ClassVar[str] = "subsystem_css"
    syndrome_sources: ClassVar[frozenset[SyndromeSource]] = frozenset(
        {SyndromeSource.GAUGE_X, SyndromeSource.GAUGE_Z}
    )
    declared_seed_fields: ClassVar[frozenset[str]] = frozenset({"H_X", "H_Z"})

    n: int
    k: int
    d: int | AsymmetricDistance
    gauge_X: NDArray[np.uint8]
    gauge_Z: NDArray[np.uint8]
    logical_operators_X: Sequence[PauliProductOperator]
    logical_operators_Z: Sequence[PauliProductOperator]
    declared_H_X: NDArray[np.uint8] | None = None
    declared_H_Z: NDArray[np.uint8] | None = None

    def __post_init__(self) -> None:
        """Replace ndarray fields with owned read-only copies, validate, and prime seeded caches.

        Raises:
            ValueError: If ``n < 1``, ``k < 1``, or ``k > n``.
            ValueError: If ``d`` is an int less than ``1``.
            ValueError: If ``gauge_X`` or ``gauge_Z`` is not
                two-dimensional or has a column count other than ``n``.
            ValueError: If ``logical_operators_X`` or
                ``logical_operators_Z`` has length other than ``k``, or
                if any entry has length other than ``n``.
            ValueError: If a declared ``H_X`` / ``H_Z`` is not
                two-dimensional or has a column count other than ``n``.
            ValueError: If the effective ``H_X @ H_Z.T`` is nonzero over
                GF(2).
        """
        _validate_n_k(self.n, self.k)
        _validate_distance(self.d)
        _own_ndarray_field(self, "gauge_X", self.n)
        _own_ndarray_field(self, "gauge_Z", self.n)
        _validate_logical_operators_pair(self, self.k, self.n)

        # A declared H_X / H_Z is owned-copied like the gauge inputs and
        # primes the derivation cache, so the accessor returns it as-is.
        for field_name, accessor_name in (
                ("declared_H_X", "H_X"), ("declared_H_Z", "H_Z")):
            if getattr(self, field_name) is None:
                continue
            _own_ndarray_field(self, field_name, self.n)
            # object.__setattr__ bypasses the frozen-dataclass guard.
            object.__setattr__(self, accessor_name, getattr(self, field_name))

        # Effective stabilizers commute; the accessors return the declared
        # matrix when authored, else the gauge-derived basis.
        _validate_css_orthogonality(self.H_X, self.H_Z)

    def _comparison_key(self) -> tuple:
        """Return the hashable value key: every declared field, with authored ``H_X`` / ``H_Z`` distinguished from derived."""
        return (
            self.n,
            self.k,
            self.d,
            _array_key(self.gauge_X),
            _array_key(self.gauge_Z),
            self.logical_operators_X,
            self.logical_operators_Z,
            None if self.declared_H_X is None else _array_key(self.declared_H_X),
            None if self.declared_H_Z is None else _array_key(self.declared_H_Z),
        )

    def __eq__(self, other: object) -> bool:
        """Value equality: same concrete class and equal comparison key.

        Returns:
            bool: Whether the comparison keys agree; ``NotImplemented``
            (deferring to the reflected comparison) when ``other`` is of
            a different type.
        """
        if type(self) is not type(other):
            return NotImplemented
        return self._comparison_key() == other._comparison_key()

    def __hash__(self) -> int:
        """Hash over the same comparison key that equality uses.

        Returns:
            int: Hash of the comparison key.
        """
        return hash(self._comparison_key())

    @cached_property
    def H_X(self) -> NDArray[np.uint8]:
        """X-stabilizer subspace basis within the gauge group, shape ``(m_X, n)``.

        Returns ``declared_H_X`` when authored; otherwise the canonical
        RREF basis in qubit-index column ordering.
        """
        product = (
            self.gauge_X.astype(int) @ self.gauge_Z.T.astype(int)
        ) % 2
        coeffs = gf2_left_null_space(product.astype(np.uint8))
        combined = (
            coeffs.astype(int) @ self.gauge_X.astype(int)
        ) % 2
        reduced, _ = gf2_rref(combined.astype(np.uint8))
        nonzero_mask = np.any(reduced != 0, axis=1)
        result = reduced[nonzero_mask].copy()
        result.setflags(write=False)
        return result

    @cached_property
    def H_Z(self) -> NDArray[np.uint8]:
        """Z-stabilizer subspace basis within the gauge group, shape ``(m_Z, n)``.

        Returns ``declared_H_Z`` when authored; otherwise the canonical
        RREF basis in qubit-index column ordering.
        """
        product = (
            self.gauge_Z.astype(int) @ self.gauge_X.T.astype(int)
        ) % 2
        coeffs = gf2_left_null_space(product.astype(np.uint8))
        combined = (
            coeffs.astype(int) @ self.gauge_Z.astype(int)
        ) % 2
        reduced, _ = gf2_rref(combined.astype(np.uint8))
        nonzero_mask = np.any(reduced != 0, axis=1)
        result = reduced[nonzero_mask].copy()
        result.setflags(write=False)
        return result

    @cached_property
    def stabilizer_generators(self) -> tuple[PauliProductOperator, ...]:
        """X-type Paulis from ``H_X`` rows followed by Z-type Paulis from ``H_Z`` rows."""
        return (
            *binary_rows_to_paulis(self.H_X, "X"),
            *binary_rows_to_paulis(self.H_Z, "Z"),
        )

    @cached_property
    def stabilizer_matrix(self) -> NDArray[np.uint8]:
        """Symplectic-form view of ``stabilizer_generators``."""
        matrix = paulis_to_symplectic(self.stabilizer_generators, self.n)
        matrix.setflags(write=False)
        return matrix

    @cached_property
    def pure_logical_operators_X(self) -> tuple[PauliProductOperator, ...]:
        """Canonical pure-X representatives of ``logical_operators_X`` within the stabilizer coset.

        Each row is purely ``{"I", "X"}``.
        """
        # Each row of logical_operators_X has symplectic decomposition
        # (a, b) with X-component a and Z-component b. Multiplying by a
        # Z-stabilizer combination c @ H_Z cancels the Z-component while
        # leaving a unchanged; existence of c is guaranteed for valid
        # subsystem-CSS logicals (b lies in rowspace(H_Z)). H_Z is the
        # derived (or seeded) stabilizer subspace basis.
        sympl = paulis_to_symplectic(self.logical_operators_X, self.n)
        canonical = np.zeros_like(sympl)
        for i in range(sympl.shape[0]):
            x_component = sympl[i, :self.n]
            z_component = sympl[i, self.n:]
            if gf2_solve_left(self.H_Z, z_component) is None:
                raise ValueError(
                    f"logical_operators_X[{i}] is not a valid CSS coset "
                    f"representative: its Z-component is not in "
                    f"rowspace(H_Z)"
                )
            canonical[i, :self.n] = x_component
        return symplectic_to_paulis(canonical, self.n)

    @cached_property
    def pure_logical_operators_Z(self) -> tuple[PauliProductOperator, ...]:
        """Canonical pure-Z representatives of ``logical_operators_Z`` within the stabilizer coset.

        Each row is purely ``{"I", "Z"}``.
        """
        # Symmetric: cancel the X-component of each row via an
        # X-stabilizer combination c @ H_X. The new X-component is zero
        # by construction; the Z-component is unchanged because
        # X-stabilizers have zero Z-component.
        sympl = paulis_to_symplectic(self.logical_operators_Z, self.n)
        canonical = np.zeros_like(sympl)
        for i in range(sympl.shape[0]):
            x_component = sympl[i, :self.n]
            z_component = sympl[i, self.n:]
            if gf2_solve_left(self.H_X, x_component) is None:
                raise ValueError(
                    f"logical_operators_Z[{i}] is not a valid CSS coset "
                    f"representative: its X-component is not in "
                    f"rowspace(H_X)"
                )
            canonical[i, self.n:] = z_component
        return symplectic_to_paulis(canonical, self.n)

    @cached_property
    def gauge_generators(self) -> tuple[PauliProductOperator, ...]:
        """X-type Paulis from ``gauge_X`` rows followed by Z-type Paulis from ``gauge_Z`` rows."""
        return (
            *binary_rows_to_paulis(self.gauge_X, "X"),
            *binary_rows_to_paulis(self.gauge_Z, "Z"),
        )

    @cached_property
    def gauge_matrix(self) -> NDArray[np.uint8]:
        """Symplectic-form view of ``gauge_generators``."""
        matrix = paulis_to_symplectic(self.gauge_generators, self.n)
        matrix.setflags(write=False)
        return matrix

    @cached_property
    def H_X_gauge_combinations(self) -> NDArray[np.uint8]:
        """F2 coefficient matrix expressing each row of ``H_X`` as a linear combination of ``gauge_X`` rows.

        Shape ``(m_X, g_X)``.
        """
        # Each row of H_X (auto-derived or seeded) lies in rowspace(gauge_X)
        # by the CSS algebraic structure: auto-derived rows are c @ gauge_X
        # for c in the left null space of gauge_X @ gauge_Z.T, and seeded
        # rows are trusted to satisfy the same constraint by loader
        # convention. Solving c @ gauge_X == H_X[i] row by row over F2
        # recovers the gauge combinations directly.
        rows = []
        for i in range(self.H_X.shape[0]):
            coeffs = gf2_solve_left(self.gauge_X, self.H_X[i])
            if coeffs is None:
                raise ValueError(
                    f"H_X[{i}] is not in the F2 rowspace of gauge_X; "
                    f"the seed is inconsistent with the gauge group"
                )
            rows.append(coeffs)
        if rows:
            result = np.array(rows, dtype=np.uint8)
        else:
            result = np.zeros((0, self.gauge_X.shape[0]), dtype=np.uint8)
        result.setflags(write=False)
        return result

    @cached_property
    def H_Z_gauge_combinations(self) -> NDArray[np.uint8]:
        """F2 coefficient matrix expressing each row of ``H_Z`` as a linear combination of ``gauge_Z`` rows.

        Shape ``(m_Z, g_Z)``.
        """
        # Symmetric to H_X_gauge_combinations: every row of H_Z lies in
        # rowspace(gauge_Z) by the CSS algebraic structure (auto-derived)
        # or by loader contract (seeded). Solving c @ gauge_Z == H_Z[i]
        # row by row over F2 recovers the gauge combinations directly.
        rows = []
        for i in range(self.H_Z.shape[0]):
            coeffs = gf2_solve_left(self.gauge_Z, self.H_Z[i])
            if coeffs is None:
                raise ValueError(
                    f"H_Z[{i}] is not in the F2 rowspace of gauge_Z; "
                    f"the seed is inconsistent with the gauge group"
                )
            rows.append(coeffs)
        if rows:
            result = np.array(rows, dtype=np.uint8)
        else:
            result = np.zeros((0, self.gauge_Z.shape[0]), dtype=np.uint8)
        result.setflags(write=False)
        return result


@beartype
@dataclass(frozen=True, eq=False)
class SubsystemStabilizerCodeData(CodeData):
    """Algebraic surface for a subsystem stabilizer code.

    Instances compare and hash by value over the declared field
    contents, with authored ``stabilizer_generators`` distinguished from
    derived: two codes with equal gauge data but differing on whether
    they declare the stabilizer generators are unequal. Comparison is
    type-strict across code-data classes. The gauge-combination
    consistency of the stabilizer basis is verified on first access of
    ``stabilizer_gauge_combinations`` rather than at construction.

    Attributes:
        code_type (ClassVar[str]): Code type the serialized form
            declares the class under.
        syndrome_sources (ClassVar[frozenset[SyndromeSource]]): Syndrome
            sources a code of the type carries.
        declared_seed_fields (ClassVar[frozenset[str]]): Code fields the
            serialized form admits as authored seeds of derived
            surfaces.
        n (int): Physical-qubit count.
        k (int): Logical-qubit count.
        d (int | AsymmetricDistance): Code distance: a symmetric integer
            of at least 1, or split X/Z via ``AsymmetricDistance``.
        gauge_generators (tuple[PauliProductOperator, ...]): Pauli-product
            gauge generators of length ``n`` each.
        logical_operators_X (tuple[PauliProductOperator, ...]): Length-``k``
            tuple of length-``n`` Pauli products.
        logical_operators_Z (tuple[PauliProductOperator, ...]): Symmetric
            tuple for the Z-logicals.
        declared_stabilizer_generators (tuple[PauliProductOperator, ...] | None):
            Authored stabilizer generators of length ``n`` each, or
            ``None`` to derive them from the gauge group.
        stabilizer_generators (tuple[PauliProductOperator, ...]): Effective
            stabilizer generators: ``declared_stabilizer_generators`` when
            authored, else the derived center-of-gauge basis.
        stabilizer_matrix (NDArray[np.uint8]): Symplectic-form view of
            ``stabilizer_generators``.
        gauge_matrix (NDArray[np.uint8]): Symplectic-form view of
            ``gauge_generators``.
        stabilizer_gauge_combinations (NDArray[np.uint8]): F2 coefficient
            matrix expressing each row of the derived
            ``stabilizer_matrix`` as a linear combination of
            ``gauge_generators`` (in their symplectic representation),
            shape ``(m, g)``.
    """
    code_type: ClassVar[str] = "subsystem_stabilizer"
    syndrome_sources: ClassVar[frozenset[SyndromeSource]] = frozenset(
        {SyndromeSource.GAUGE_GENERATORS}
    )
    declared_seed_fields: ClassVar[frozenset[str]] = frozenset({"stabilizer_generators"})

    n: int
    k: int
    d: int | AsymmetricDistance
    gauge_generators: Sequence[PauliProductOperator]
    logical_operators_X: Sequence[PauliProductOperator]
    logical_operators_Z: Sequence[PauliProductOperator]
    declared_stabilizer_generators: (
        Sequence[PauliProductOperator] | None
    ) = None

    def __post_init__(self) -> None:
        """Validate representation invariants and prime the seeded stabilizer-generators cache.

        Raises:
            ValueError: If ``n < 1``, ``k < 1``, or ``k > n``.
            ValueError: If ``d`` is an int less than ``1``.
            ValueError: If any entry in ``gauge_generators``,
                ``logical_operators_X``, ``logical_operators_Z``, or a
                declared ``stabilizer_generators`` does not have length
                ``n``.
            ValueError: If ``len(logical_operators_X) != k`` or
                ``len(logical_operators_Z) != k``.
        """
        _validate_n_k(self.n, self.k)
        _validate_distance(self.d)
        _validate_pauli_field_lengths(self, "gauge_generators", self.n)
        _validate_logical_operators_pair(self, self.k, self.n)

        if self.declared_stabilizer_generators is not None:
            _validate_pauli_field_lengths(
                self, "declared_stabilizer_generators", self.n,
            )
            # Prime the derivation cache so the effective accessor returns
            # the authored generators without recomputation.
            # object.__setattr__ bypasses the frozen-dataclass guard.
            object.__setattr__(
                self, "stabilizer_generators",
                self.declared_stabilizer_generators,
            )

    def _comparison_key(self) -> tuple:
        """Return the hashable value key over every declared field.

        Authored ``stabilizer_generators`` are distinguished from derived.
        """
        return (
            self.n,
            self.k,
            self.d,
            self.gauge_generators,
            self.logical_operators_X,
            self.logical_operators_Z,
            self.declared_stabilizer_generators,
        )

    def __eq__(self, other: object) -> bool:
        """Value equality: same concrete class and equal comparison key.

        Returns:
            bool: Whether the comparison keys agree; ``NotImplemented``
            (deferring to the reflected comparison) when ``other`` is of
            a different type.
        """
        if type(self) is not type(other):
            return NotImplemented
        return self._comparison_key() == other._comparison_key()

    def __hash__(self) -> int:
        """Hash over the same comparison key that equality uses.

        Returns:
            int: Hash of the comparison key.
        """
        return hash(self._comparison_key())

    @cached_property
    def stabilizer_generators(self) -> tuple[PauliProductOperator, ...]:
        """Pauli-product basis for the center of the gauge group, length ``n`` each.

        Returns ``declared_stabilizer_generators`` when authored;
        otherwise the canonical symplectic-RREF basis.
        """
        # The center of the gauge group is the set of gauge-group
        # elements that commute with every gauge generator. In
        # symplectic representation, the F2 combinations ``c`` of gauge
        # rows whose product lies in the center are exactly the
        # solutions of ``c @ K = 0 (mod 2)``, where ``K`` is the
        # pairwise symplectic commutator. The basis of those ``c``
        # vectors is the left null space of ``K``; expanding each
        # coefficient row back through the gauge matrix recovers a
        # symplectic basis for the center.
        gauge_symplectic = paulis_to_symplectic(
            self.gauge_generators, self.n,
        )
        commutator = gf2_symplectic_inner_product(gauge_symplectic, self.n)
        coeffs = gf2_left_null_space(commutator)
        combined = (
            coeffs.astype(int) @ gauge_symplectic.astype(int)
        ) % 2
        reduced, _ = gf2_rref(combined.astype(np.uint8))
        nonzero_mask = np.any(reduced != 0, axis=1)
        reduced_nonzero = reduced[nonzero_mask]
        return symplectic_to_paulis(reduced_nonzero, self.n)

    @cached_property
    def stabilizer_matrix(self) -> NDArray[np.uint8]:
        """Symplectic-form view of ``stabilizer_generators``."""
        matrix = paulis_to_symplectic(self.stabilizer_generators, self.n)
        matrix.setflags(write=False)
        return matrix

    @cached_property
    def gauge_matrix(self) -> NDArray[np.uint8]:
        """Symplectic-form view of ``gauge_generators``."""
        matrix = paulis_to_symplectic(self.gauge_generators, self.n)
        matrix.setflags(write=False)
        return matrix

    @cached_property
    def stabilizer_gauge_combinations(self) -> NDArray[np.uint8]:
        """F2 coefficient matrix expressing each row of ``stabilizer_matrix`` as a combination of ``gauge_generators`` rows.

        ``gauge_generators`` is taken in its symplectic representation.
        Shape ``(m, g)``.
        """
        # Each row of stabilizer_matrix lies in the F2 rowspace of the
        # symplectic gauge matrix: auto-derived stabilizers are produced
        # by the center-of-gauge construction (combinations from the
        # commutator left null space), and seeded stabilizers are trusted
        # to satisfy the same constraint by loader contract. Solving
        # c @ gauge_matrix == stabilizer_matrix[i] row by row recovers
        # the combinations.
        rows = []
        for i in range(self.stabilizer_matrix.shape[0]):
            coeffs = gf2_solve_left(
                self.gauge_matrix, self.stabilizer_matrix[i],
            )
            if coeffs is None:
                raise ValueError(
                    f"stabilizer_matrix row {i} is not in the F2 rowspace "
                    f"of gauge_matrix; the seed is inconsistent with the "
                    f"gauge group"
                )
            rows.append(coeffs)
        if rows:
            result = np.array(rows, dtype=np.uint8)
        else:
            result = np.zeros(
                (0, self.gauge_matrix.shape[0]), dtype=np.uint8,
            )
        result.setflags(write=False)
        return result


# Wire code type -> the class carrying that type's algebraic surface, keyed by
# the classes' own declarations.
_CODE_DATA_CLASSES: Mapping[str, type[CodeData]] = MappingProxyType({
    code_class.code_type: code_class
    for code_class in (
        CSSCodeData,
        StabilizerCodeData,
        SubsystemCSSCodeData,
        SubsystemStabilizerCodeData,
    )
})
