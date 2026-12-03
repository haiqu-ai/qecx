"""
algebra.py

GF(2) and symplectic algebra helpers: Pauli/symplectic conversions and
binary linear algebra over F2, used by the code-data classes.

Contents
--------
- paulis_to_symplectic: ``PauliProductOperator`` tuple to ``(m, 2n)`` symplectic matrix.
- symplectic_to_paulis: ``(m, 2n)`` symplectic matrix to ``PauliProductOperator`` tuple.
- binary_rows_to_paulis: Binary-row matrix to length-``n`` ``PauliProductOperator`` tuple.
- gf2_rref: Reduced row echelon form over F2 with pivot-column indices.
- gf2_left_null_space: Row basis for the left null space over F2.
- gf2_solve_left: Solve ``c @ A = b (mod 2)`` for ``c`` over F2.
- gf2_symplectic_inner_product: Pairwise symplectic inner products of symplectic rows.
"""
from __future__ import annotations

import numpy as np
from beartype import beartype
from numpy.typing import NDArray

from .model.primitives import PauliProductOperator

__all__ = [
    "paulis_to_symplectic",
    "symplectic_to_paulis",
    "binary_rows_to_paulis",
    "gf2_rref",
    "gf2_left_null_space",
    "gf2_solve_left",
    "gf2_symplectic_inner_product",
]


@beartype
def paulis_to_symplectic(
        paulis: tuple[PauliProductOperator, ...], n: int) -> NDArray[np.uint8]:
    """Encode a tuple of length-``n`` Pauli products as an ``(m, 2n)`` symplectic matrix.

    Uses the standard Pauli-to-symplectic map ``I = (0, 0)``,
    ``X = (1, 0)``, ``Z = (0, 1)``, ``Y = (1, 1)``: the X-block occupies
    columns ``[0, n)`` and the Z-block occupies columns ``[n, 2n)``.

    Args:
        paulis (tuple[PauliProductOperator, ...]): Length-``m`` tuple of
            length-``n`` Pauli products. Iteration is big-endian: the
            character at index ``0`` corresponds to qubit ``0`` (the
            leftmost column of the X- and Z-blocks).
        n (int): Pauli-product length (equivalently, physical-qubit count).

    Returns:
        NDArray[np.uint8]: Fresh writeable array of shape ``(m, 2n)``.
        Returns a ``(0, 2n)`` array on an empty input tuple. Callers that
        store the matrix on an immutable container are responsible for
        sealing it via ``setflags(write=False)``.
    """
    m = len(paulis)
    matrix = np.zeros((m, 2 * n), dtype=np.uint8)
    for row, pauli in enumerate(paulis):
        for col, char in enumerate(pauli):
            if char in ("X", "Y"):
                matrix[row, col] = 1
            if char in ("Z", "Y"):
                matrix[row, n + col] = 1
    return matrix


@beartype
def symplectic_to_paulis(
        matrix: NDArray[np.uint8], n: int) -> tuple[PauliProductOperator, ...]:
    """Decode an ``(m, 2n)`` symplectic matrix to a tuple of length-``n`` Pauli products.

    Inverse of :func:`paulis_to_symplectic`. Reads each row position
    ``i`` as the pair ``(matrix[r, i], matrix[r, n + i])`` and maps
    ``(0, 0) -> "I"``, ``(1, 0) -> "X"``, ``(0, 1) -> "Z"``,
    ``(1, 1) -> "Y"``.

    Args:
        matrix (NDArray[np.uint8]): Symplectic matrix of shape
            ``(m, 2n)``. X-block in columns ``[0, n)`` and Z-block in
            columns ``[n, 2n)``.
        n (int): Pauli-product length (equivalently, physical-qubit count).

    Returns:
        tuple[PauliProductOperator, ...]: Length-``m`` tuple of length-``n``
        Pauli products in big-endian form. Returns ``()`` on an input
        with zero rows.
    """
    # Map (x_bit, z_bit) pairs to the Pauli alphabet. Position ordering
    # is big-endian: index 0 carries the column-0 bits of the X- and
    # Z-blocks.
    char_table = {(0, 0): "I", (1, 0): "X", (0, 1): "Z", (1, 1): "Y"}
    result: list[PauliProductOperator] = []
    for row in matrix:
        chars = [
            char_table[(int(row[col]), int(row[n + col]))]
            for col in range(n)
        ]
        result.append(PauliProductOperator.from_big_endian("".join(chars)))
    return tuple(result)


@beartype
def binary_rows_to_paulis(
        matrix: NDArray[np.uint8], char: str) -> tuple[PauliProductOperator, ...]:
    """Convert each binary row to a length-``n`` Pauli product with ``char`` at 1-positions.

    Columns containing ``0`` emit ``"I"``; columns containing ``1`` emit
    ``char``. The intended ``char`` is ``"X"`` for X-type CSS generators
    and ``"Z"`` for Z-type CSS generators.

    Args:
        matrix (NDArray[np.uint8]): Binary matrix of shape ``(m, n)``.
        char (str): Character emitted at columns with value ``1``.

    Returns:
        tuple[PauliProductOperator, ...]: Length-``m`` tuple of
        length-``n`` Pauli products in big-endian form.
    """
    return tuple(
        PauliProductOperator.from_big_endian(
            "".join(char if bit else "I" for bit in row)
        )
        for row in matrix
    )


@beartype
def gf2_rref(
        matrix: NDArray[np.uint8]) -> tuple[NDArray[np.uint8], list[int]]:
    """Reduce a binary matrix to reduced row echelon form over F2.

    Args:
        matrix (NDArray[np.uint8]): Input binary matrix of shape ``(m, n)``.

    Returns:
        tuple[NDArray[np.uint8], list[int]]: A freshly allocated
        ``(m, n)`` array holding the reduced row echelon form, and the
        list of pivot-column indices in ascending order. An input with
        zero rows or zero columns yields a copy of the input and an
        empty pivot list.
    """
    reduced = matrix.copy()
    m, n = reduced.shape
    if m == 0 or n == 0:
        return reduced, []
    # Gaussian elimination over F2: scan columns left to right. For each
    # column, pick a pivot row at or below the current pivot position
    # (swap it in if needed), then XOR-eliminate that column out of every
    # other row, both below AND above the pivot. The "above" elimination
    # is what makes the output reduced row echelon form rather than mere
    # row echelon form.
    pivots: list[int] = []
    pivot_row = 0
    for col in range(n):
        if pivot_row >= m:
            break
        target = -1
        for row in range(pivot_row, m):
            if reduced[row, col] == 1:
                target = row
                break
        if target == -1:
            continue
        if target != pivot_row:
            reduced[[pivot_row, target]] = reduced[[target, pivot_row]]
        for row in range(m):
            if row != pivot_row and reduced[row, col] == 1:
                reduced[row] ^= reduced[pivot_row]
        pivots.append(col)
        pivot_row += 1
    return reduced, pivots


@beartype
def gf2_left_null_space(
        matrix: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Compute a row basis for the left null space of a binary matrix over F2.

    The returned basis spans all vectors ``c`` of length ``m`` such that
    ``c @ matrix == 0 (mod 2)``. Basis rows are produced in the row
    order yielded by :func:`gf2_rref` on the augmented matrix
    ``[matrix | I_m]``.

    Args:
        matrix (NDArray[np.uint8]): Input binary matrix of shape ``(m, n)``.

    Returns:
        NDArray[np.uint8]: Freshly allocated array of shape ``(k, m)``
        where ``k = m - rank(matrix)``. An input with zero rows or zero
        columns yields the ``m``-by-``m`` identity (every row is in the
        left null space when ``n == 0``) or a ``(0, 0)`` array when
        ``m == 0``.
    """
    m, n = matrix.shape
    if m == 0:
        return np.zeros((0, 0), dtype=np.uint8)
    if n == 0:
        return np.eye(m, dtype=np.uint8)
    # Augmented-matrix trick: row-reduce [matrix | I_m]. The row
    # operations applied to ``matrix`` are mirrored on ``I_m``; whenever
    # the matrix-side of a row reduces to zero, the I-side of that row
    # records the F2 linear combination of original rows that produced
    # the zero vector. Those combination coefficients are exactly the
    # left null space basis.
    augmented = np.concatenate(
        [matrix.astype(np.uint8), np.eye(m, dtype=np.uint8)], axis=1,
    )
    reduced, _ = gf2_rref(augmented)
    left = reduced[:, :n]
    right = reduced[:, n:]
    zero_row_mask = np.all(left == 0, axis=1)
    return right[zero_row_mask].copy()


@beartype
def gf2_solve_left(
        A: NDArray[np.uint8], b: NDArray[np.uint8]) -> NDArray[np.uint8] | None:
    """Solve the left F2 linear system ``c @ A == b (mod 2)`` for the coefficient row ``c``.

    Returns a length-``m`` row vector ``c`` such that
    ``(c @ A) % 2 == b`` if one exists, or ``None`` when ``b`` lies
    outside ``rowspace(A)``. The choice between equivalent solutions
    (when ``A`` has a non-trivial left null space) is an implementation
    detail; callers needing a particular representative should compose
    with the null-space basis themselves.

    Args:
        A (NDArray[np.uint8]): Coefficient matrix of shape ``(m, n)``.
        b (NDArray[np.uint8]): Target row vector of shape ``(n,)``.

    Returns:
        NDArray[np.uint8] | None: Freshly allocated length-``m`` row
        vector ``c`` satisfying ``(c @ A) % 2 == b``, or ``None`` if no
        such ``c`` exists. With ``n == 0`` the equation ``c @ A == b``
        holds trivially for any ``c`` and the all-zeros length-``m``
        vector is returned. With ``m == 0`` the all-zeros vector of
        shape ``(0,)`` is returned when ``b`` is all zeros, else
        ``None``.
    """
    m, n = A.shape
    if n == 0:
        # No columns: ``c @ A`` is the empty row regardless of ``c``,
        # which is equal to ``b`` (also empty). Any ``c`` works; return
        # the canonical all-zeros choice.
        return np.zeros(m, dtype=np.uint8)
    if m == 0:
        # No rows: only ``c`` is the empty vector and ``c @ A`` is the
        # length-``n`` zero row. Solvable iff ``b`` is also zero.
        if np.any(b):
            return None
        return np.zeros(0, dtype=np.uint8)
    # Augmented-matrix trick (companion to gf2_left_null_space):
    # row-reduce [A | I_m] over the full ``n + m`` columns. The first
    # ``n`` columns produce R (the RREF of A); the trailing ``m``
    # columns record the F2 row operations as P (P @ A == R). Pivots
    # whose column index falls in ``[0, n)`` come from the A-side and
    # index the rowspace basis of A; pivots at column index ``>= n``
    # belong to rows whose left side reduced to zero and are part of
    # the left-null-space record only. Build the candidate solution in
    # the RREF basis by setting ``d[row_idx] = b[col_idx]`` for each
    # A-side pivot. If ``d @ R != b``, ``b`` has a component outside
    # rowspace(A) and no solution exists. Otherwise ``(d @ P) % 2``
    # transports the combination coefficients back to the original
    # A-row basis.
    augmented = np.concatenate(
        [A.astype(np.uint8), np.eye(m, dtype=np.uint8)], axis=1,
    )
    reduced, pivots = gf2_rref(augmented)
    R = reduced[:, :n]
    P = reduced[:, n:]
    d = np.zeros(m, dtype=np.uint8)
    for row_idx, col_idx in enumerate(pivots):
        if col_idx >= n:
            break
        d[row_idx] = b[col_idx]
    candidate_row = (d.astype(int) @ R.astype(int)) % 2
    if not np.array_equal(candidate_row.astype(np.uint8), b.astype(np.uint8)):
        return None
    return ((d.astype(int) @ P.astype(int)) % 2).astype(np.uint8)


@beartype
def gf2_symplectic_inner_product(
        matrix: NDArray[np.uint8], n: int) -> NDArray[np.uint8]:
    """Pairwise F2 symplectic inner products of the rows of a symplectic matrix.

    For rows ``i``, ``j`` with X-block / Z-block decomposition
    ``(a_i, b_i)`` and ``(a_j, b_j)``, the ``(i, j)`` entry is
    ``a_i . b_j + a_j . b_i (mod 2)``. Two Pauli operators commute iff
    their symplectic inner product is ``0``; the resulting matrix is
    therefore the F2 commutator table and is symmetric.

    Args:
        matrix (NDArray[np.uint8]): Symplectic matrix of shape
            ``(m, 2n)``; X-block in columns ``[0, n)`` and Z-block in
            columns ``[n, 2n)``.
        n (int): Pauli-string length (equivalently, physical-qubit count).

    Returns:
        NDArray[np.uint8]: Freshly allocated array of shape ``(m, m)``.
        Returns the ``(0, 0)`` array when ``m == 0`` and the ``(m, m)``
        zero matrix when ``n == 0`` (every row trivially commutes with
        every row in the absence of qubits).
    """
    m = matrix.shape[0]
    if m == 0:
        return np.zeros((0, 0), dtype=np.uint8)
    if n == 0:
        return np.zeros((m, m), dtype=np.uint8)
    # Block decomposition: each row splits as ``(a, b)`` with ``a`` the
    # X-block and ``b`` the Z-block. The F2 symplectic inner product
    # between rows ``i`` and ``j`` is ``a_i . b_j + a_j . b_i``, which
    # is the (i, j) entry of ``A B^T + B A^T``. The resulting matrix is
    # symmetric by construction.
    a = matrix[:, :n].astype(int)
    b = matrix[:, n:].astype(int)
    product = (a @ b.T + b @ a.T) % 2
    return product.astype(np.uint8)
