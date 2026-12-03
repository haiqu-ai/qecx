"""
primitives.py

Cross-cutting value primitives for QECX documents.

Contents
--------
- TYPES_REPR_ENDIAN: Module-level constant controlling ``__repr__`` rendering for ``PauliProductOperator``.
- PauliProductOperator: Endianness-typed wrapper for a single Pauli product over ``{I, X, Y, Z}``.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

from beartype import beartype

TYPES_REPR_ENDIAN: Literal["big", "little"] = "big"
"""Module-level constant selecting the endianness shown by ``PauliProductOperator.__repr__``.

Controls only the rendered output of ``repr(...)``; stored values and
equality semantics are unaffected. Renders the annotated form
``PauliProductOperator(be=...)`` when set to ``"big"``; the ``le=...``
form when set to ``"little"``.
"""


_PAULI_ALPHABET: frozenset[str] = frozenset("IXYZ")
"""Allowed characters in a ``PauliProductOperator``: identity plus the three Paulis."""


@beartype
@dataclass(frozen=True, slots=True)
class PauliProductOperator:
    """Endianness-typed wrapper for a single Pauli product over ``{"I", "X", "Y", "Z"}``.

    Stores the canonical big-endian form (qubit 0 at position 0); the
    matching little-endian view is available on access. Construct via
    ``from_big_endian`` / ``from_little_endian`` and read via the
    ``big_endian`` / ``little_endian`` properties; instances built from
    different endiannesses compare and hash equal whenever they denote
    the same observable (``from_big_endian("IZ") == from_little_endian("ZI")``).

    Alphabet contract: every character of the input must be in
    ``{"I", "X", "Y", "Z"}``. No phase is carried, no whitespace is permitted,
    no signed-Pauli prefix is parsed. ``__post_init__`` raises ``ValueError``
    listing the offending characters on any alphabet violation.

    Attributes:
        _be (str): Canonical big-endian form of the Pauli product.
            Stored directly; access externally via ``big_endian``.
        big_endian (str): Canonical big-endian view of the Pauli
            product, with the leftmost character at qubit 0.
        little_endian (str): Little-endian view of the Pauli product,
            with the rightmost character at qubit 0.
    """

    _be: str

    @classmethod
    @beartype
    def from_big_endian(cls, s: str) -> PauliProductOperator:
        """Construct a ``PauliProductOperator`` from a big-endian Pauli string.

        Big-endian convention: the leftmost character is qubit 0;
        ``s`` is interpreted as-is and stored as the canonical form.
        Alphabet validation runs in ``__post_init__``.

        Args:
            s (str): Big-endian Pauli string over the alphabet
                ``{"I", "X", "Y", "Z"}``.

        Returns:
            PauliProductOperator: Wrapper holding ``s`` as the canonical form.

        Raises:
            ValueError: If any character of ``s`` is outside the alphabet.
        """
        return cls(_be=s)

    @classmethod
    @beartype
    def from_little_endian(cls, s: str) -> PauliProductOperator:
        """Construct a ``PauliProductOperator`` from a little-endian Pauli string.

        Little-endian convention: the rightmost character of ``s`` is
        qubit 0. The input is reversed before storage so that the
        canonical big-endian form has qubit 0 at position 0. Alphabet
        validation runs in ``__post_init__``.

        Args:
            s (str): Little-endian Pauli string over the alphabet
                ``{"I", "X", "Y", "Z"}``.

        Returns:
            PauliProductOperator: Wrapper holding the canonical
            big-endian form equivalent to ``s``.

        Raises:
            ValueError: If any character of ``s`` is outside the alphabet.
        """
        return cls(_be=s[::-1])

    @property
    def big_endian(self) -> str:
        """The canonical big-endian view of the Pauli product.

        Big-endian convention: the leftmost character corresponds to
        qubit 0. Returned directly from canonical storage.

        Returns:
            str: The Pauli product rendered as a big-endian sequence.
        """
        return self._be

    @property
    def little_endian(self) -> str:
        """The little-endian view of the Pauli product.

        Little-endian convention: the rightmost character corresponds
        to qubit 0.

        Returns:
            str: The Pauli product rendered as a little-endian sequence.
        """
        return self._be[::-1]

    def __post_init__(self) -> None:
        """Validate the alphabet of the stored Pauli string.

        Checks every character of ``self._be`` against
        ``{"I", "X", "Y", "Z"}``. Whitespace, lowercase letters,
        signed-Pauli prefixes, and any non-Pauli characters all
        fail this check.

        Raises:
            ValueError: If any character is outside the alphabet; the
                message lists the offending characters.
        """
        bad = set(self._be) - _PAULI_ALPHABET
        if bad:
            raise ValueError(
                f"PauliProductOperator characters must be in {sorted(_PAULI_ALPHABET)!r}, "
                f"got {sorted(bad)!r} in {self._be!r}"
            )

    def __str__(self) -> str:
        """Return the big-endian view of the Pauli product.

        Returns:
            str: The big-endian form of the Pauli product.
        """
        return self._be

    def __len__(self) -> int:
        """Return the number of qubits the Pauli product spans.

        Returns:
            int: ``len(self._be)``; one entry per qubit position,
            including identity placeholders.
        """
        return len(self._be)

    def __iter__(self) -> Iterator[str]:
        """Iterate over the Pauli characters in big-endian order.

        Yields:
            str: One Pauli character per qubit position, in big-endian
            order.
        """
        return iter(self._be)

    def __repr__(self) -> str:
        """Annotated debug representation, endian selected by ``TYPES_REPR_ENDIAN``.

        Renders as ``PauliProductOperator(be='...')`` when the
        module-level constant is ``"big"`` and
        ``PauliProductOperator(le='...')`` when it is ``"little"``.
        """
        if TYPES_REPR_ENDIAN == "big":
            return f"PauliProductOperator(be={self._be!r})"
        return f"PauliProductOperator(le={self.little_endian!r})"
