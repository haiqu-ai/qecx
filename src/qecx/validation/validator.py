"""
validator.py

Two-pass semantic validator for QEC Exchange Format files.

Validation runs in two passes:
  1. JSON Schema validation (structural) using jsonschema Draft 2020-12.
  2. Semantic validation (cross-field checks that JSON Schema cannot express).

Contents
--------
- ValidationError: dataclass representing one validation finding.
- QECXSemanticValidator: two-pass validator driving both schema and semantic checks.
- validate_qecx: convenience wrapper that validates an already-parsed document.
- validate_qecx_file: load a QECX file from disk and validate it.

References
----------
QEC Exchange Format Specification (format_specification.md).
"""
from __future__ import annotations

import functools
import importlib.util
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Literal

import numpy as np
from beartype import beartype
from numpy.typing import NDArray
from qiskit import qasm3 as _qasm3
from qiskit.circuit import QuantumCircuit

from . import rules
from .boundary_barrier import find_boundary_barriers
from .condition_profile import find_condition_profile_violations
from .helper_reset import find_unreset_qubits
from .readout_bits import find_unmeasured_bits
from ..io._load_pipeline import _read_and_resolve
from ..exceptions import QECXValidatorError
from .._vocabulary import (
    REF_ANCHOR_SECTIONS,
    RESERVED_DATA_QREG_KEY,
    STATE_KEY_ALPHABET,
    SYNDROME_SOURCES_BY_CODE_TYPE,
    TEMPLATE_ANCILLA_PURPOSES,
    TEMPLATE_CREG_PURPOSES,
)

try:
    from jsonschema import Draft202012Validator

    _HAS_JSONSCHEMA = True
except ImportError:
    _HAS_JSONSCHEMA = False


# The importer is a separate package; qiskit.qasm3 itself always imports.
_HAS_QASM3 = importlib.util.find_spec("qiskit_qasm3_import") is not None


# Current QECX exchange format version: the version the bundled schema describes
# and that producers stamp. The validator accepts a range around it (_check_version).
CURRENT_QECX_VERSION: str = "0.1"


# Data classes

@dataclass
class ValidationError:
    """A single validation finding.

    Attributes:
        path (str): JSON path to the offending field, e.g. ``"code.H_X"`` or
            ``"operations.syndrome_measurement.variants.non_ft"``.
        rule_id (str): Machine-readable rule identifier, e.g. ``"CSS_ORTHOGONALITY"``.
        message (str): Human-readable description of the problem.
        severity (str): ``"error"`` (must fix) or ``"warning"`` (informational).
    """

    path: str
    rule_id: str
    message: str
    severity: str = "error"


# Matrix loading helper

def _load_matrix(field_value: Any) -> NDArray[np.int64] | None:
    """Convert an inline dense or sparse matrix value to a numpy array.

    Args:
        field_value: Either a 2-D list (dense format) or a dict with ``"rows"`` and
            ``"shape"`` keys (sparse format), or a ``$ref`` object.

    Returns:
        np.ndarray or None: The matrix as a 2-D numpy integer array, or ``None`` if the value is a
            ``$ref`` object (external reference, cannot be resolved here).
    """
    if field_value is None:
        return None

    # $ref object: cannot resolve without archive context
    if isinstance(field_value, dict) and "$ref" in field_value:
        return None

    # Sparse format: {"rows": [[...], ...], "shape": [m, n]}
    if isinstance(field_value, dict) and "rows" in field_value:
        shape = field_value["shape"]
        m, n = shape[0], shape[1]
        mat = np.zeros((m, n), dtype=np.int64)
        for row_idx, cols in enumerate(field_value["rows"]):
            if row_idx >= m:
                break
            for col in cols:
                if 0 <= col < n:
                    mat[row_idx, col] = 1
        return mat

    # Dense format: [[0, 1, ...], ...]
    if isinstance(field_value, list):
        if len(field_value) == 0:
            return np.zeros((0, 0), dtype=np.int64)
        try:
            return np.array(field_value, dtype=np.int64)
        except (ValueError, TypeError):
            # Ragged or non-numeric arrays: return None to signal load failure
            return None

    return None


def _resolve_ref(ref_obj: Any, data: dict) -> tuple[str | None, Any]:
    """Resolve a parametric reference, supporting a single ``*`` projection.

    A reference is a ``{"ref": "<dot.path>"}`` mapping whose dot-path is
    resolved against ``data``. The path is led by a section in
    ``REF_ANCHOR_SECTIONS``; a path led by anything else does not resolve.
    A path with no ``*`` segment resolves to the value at that path. A path with a single
    ``*`` projection segment maps the path suffix over the list at that
    position, resolving to a list with one element per item. Anything that
    is not a reference (a literal value or a list) is returned unchanged.

    Args:
        ref_obj (Any): A ``{"ref": "<dot.path>"}`` mapping, or a literal
            value or list to pass through.
        data (dict): The full parsed document the path is resolved against.

    Returns:
        tuple[str | None, Any]: For a reference, the dot-path and its
        resolved value (a list for a ``*`` projection, otherwise the
        addressed value);
        for a non-reference, ``None`` and the value unchanged.

    Raises:
        ValueError: If a reference cannot be resolved, whether a path is
            led by no anchor section, addresses a missing field, or applies
            a ``*`` where there is no list.
    """
    if not isinstance(ref_obj, dict):
        return None, ref_obj
    ref_path = ref_obj.get("ref")
    if not isinstance(ref_path, str):
        return None, ref_obj

    segments = ref_path.split(".")
    if segments[0] not in REF_ANCHOR_SECTIONS:
        raise ValueError(
            f"ref '{ref_path}' does not resolve to a field in the document.")
    star_positions = [i for i, seg in enumerate(segments) if seg == "*"]
    if len(star_positions) >= 2:
        raise ValueError(f"ref '{ref_path}' has more than one '*' projection.")

    def _walk(segs: list[str], root: Any) -> Any:
        current = root
        for seg in segs:
            if not isinstance(current, dict) or seg not in current:
                raise ValueError(
                    f"ref '{ref_path}' does not resolve to a field in the document.")
            current = current[seg]
        return current

    if not star_positions:
        return ref_path, _walk(segments, data)

    star = star_positions[0]
    prefix = _walk(segments[:star], data)
    if not isinstance(prefix, list):
        raise ValueError(f"ref '{ref_path}' applies '*' to a non-list value.")
    suffix = segments[star + 1:]
    return ref_path, [_walk(suffix, element) for element in prefix]


def _matrix_shape(field_value: Any) -> tuple[int, int] | None:
    """Return (rows, cols) of a matrix without full conversion.

    Returns ``None`` if the field is a ``$ref``, an unrecognized format, or a
    sparse form whose ``shape`` is not a pair of integers.
    """
    if field_value is None:
        return None
    if isinstance(field_value, dict):
        if "$ref" in field_value:
            return None
        if "rows" in field_value and "shape" in field_value:
            s = field_value["shape"]
            if not isinstance(s, (list, tuple)) or len(s) < 2:
                return None
            try:
                return (int(s[0]), int(s[1]))
            except (TypeError, ValueError):
                return None
        return None
    if isinstance(field_value, list):
        m = len(field_value)
        if m == 0:
            return (0, 0)
        n = len(field_value[0]) if isinstance(field_value[0], list) else 0
        return (m, n)
    return None


def _source_operator_count(data: dict, source: str) -> int | None:
    """Return the number of syndrome operators for a code field referenced by *source*.

    Returns ``None`` if the field is absent or is a ``$ref``.
    """
    code = data.get("code", {})
    field_value = code.get(source)
    if field_value is None:
        return None
    # $ref
    if isinstance(field_value, dict) and "$ref" in field_value:
        return None
    # Binary matrix (dense or sparse)
    shape = _matrix_shape(field_value)
    if shape is not None:
        return shape[0]
    # Pauli string list
    if isinstance(field_value, list) and all(isinstance(s, str) for s in field_value):
        return len(field_value)
    # Fallback for list (could be dense matrix rows)
    if isinstance(field_value, list):
        return len(field_value)
    return None


def _source_row_supports(data: dict, source: str) -> list[frozenset[int]] | None:
    """Return the support of each row of the code field *source*, in row order.

    A row's support is the set of qubits where its check acts: the columns
    holding a nonzero entry for a binary-matrix field (``H_X``, ``H_Z``,
    ``gauge_X``, ``gauge_Z``, dense or sparse), the positions of the
    characters other than ``I`` for a Pauli-string field
    (``stabilizer_generators``, ``gauge_generators``).

    Args:
        data (dict): The whole document.
        source (str): The name of the code field.

    Returns:
        list[frozenset[int]] | None: One support per row, or ``None`` when
        the field is absent, a ``$ref``, or not readable in its form.
    """
    code = data.get("code", {})
    field_value = code.get(source) if isinstance(code, dict) else None
    if source in _CODE_MATRIX_FIELDS:
        try:
            if _matrix_shape(field_value) is None:
                return None
            matrix = _load_matrix(field_value)
        except (KeyError, TypeError, ValueError, IndexError):
            # A malformed matrix is a schema finding; its rows stay unread.
            return None
        if matrix is None or matrix.ndim != 2:
            return None
        return [frozenset(int(column) for column in np.flatnonzero(row)) for row in matrix]
    if source in _CODE_PAULI_LIST_FIELDS:
        if not isinstance(field_value, list) or not all(isinstance(string, str) for string in field_value):
            return None
        return [frozenset(j for j, pauli in enumerate(string) if pauli != "I") for string in field_value]
    return None


def _readout_name_message(field: str, name: object, variant_cregs: dict) -> str | None:
    """Return the finding message for a readout entry naming no ``"output"``-scoped creg, else ``None``.

    Args:
        field (str): The readout field holding the entry (``syndrome_cregs``
            or ``transversal_readout_cregs``), quoted in the message.
        name (object): The entry's ``name`` value; a non-string gives ``None``.
        variant_cregs (dict): The variant's ``cregs`` map.

    Returns:
        str | None: The message when ``name`` is absent from ``variant_cregs``
        or names a creg whose scope is not ``"output"``; ``None`` otherwise.
    """
    if not isinstance(name, str):
        return None
    creg_entry = variant_cregs.get(name)
    if not isinstance(creg_entry, dict):
        return f"{field} name '{name}' not found in variant's cregs."
    if creg_entry.get("scope") != "output":
        return (
            f"{field} name '{name}' references a creg with scope "
            f"'{creg_entry.get('scope')}' but must be 'output'."
        )
    return None


def _readout_creg_purpose(name: object, variant_cregs: dict) -> object:
    """Return the ``purpose`` of the creg a readout entry names.

    Args:
        name (object): The entry's ``name`` value.
        variant_cregs (dict): The variant's ``cregs`` map.

    Returns:
        object: The creg's ``purpose`` value; ``None`` when ``name`` is not a
        string, names no creg, or names one without a ``purpose``.
    """
    if not isinstance(name, str):
        return None
    creg_entry = variant_cregs.get(name)
    return creg_entry.get("purpose") if isinstance(creg_entry, dict) else None


def _readout_source_message(source: object, code_type: str, valid_sources: frozenset[str]) -> str | None:
    """Return the finding message for a readout entry whose source the code type does not carry, else ``None``.

    Args:
        source (object): The entry's ``source`` value; a non-string gives ``None``.
        code_type (str): The document's ``code_type``, quoted in the message.
        valid_sources (frozenset[str]): The sources ``code_type`` carries; an
            empty set (an unknown code type) gives ``None``.

    Returns:
        str | None: The message when ``source`` is outside a non-empty
        ``valid_sources``; ``None`` otherwise.
    """
    if not isinstance(source, str) or not valid_sources or source in valid_sources:
        return None
    return f"source '{source}' is not valid for code_type '{code_type}' (valid: {sorted(valid_sources)})."


def _readout_kind_key_findings(
        field: str, entry_path: str, entry: dict, comp_type: str,
        operand_blocks: set[int]) -> list[ValidationError]:
    """Return the findings on a readout entry's ``block_index`` and ``frame`` keys, which depend on the operation kind.

    An absent key and a JSON ``null`` count alike. On a ``logical_gates`` or
    ``logical_measurement`` variant the entry must carry ``block_index``, and
    a present integer ``block_index`` must be one of ``operand_blocks``; on
    every other kind it must carry none. On a ``reset`` variant the entry must
    carry ``frame``. A finding on an absent key points at the entry, one on a
    present key at the key.

    Args:
        field (str): The readout field holding the entry (``syndrome_cregs``
            or ``transversal_readout_cregs``), quoted in the messages.
        entry_path (str): The entry's path, prefixing every finding's path.
        entry (dict): The entry body.
        comp_type (str): The operation kind the entry's variant belongs to.
        operand_blocks (set[int]): The ``block`` labels of the variant's
            operand group; an empty set, as for a kind without operands or a
            malformed operand group, skips the operand comparison.

    Returns:
        list[ValidationError]: The ``block_index`` finding, if any, then the
        ``frame`` finding, if any.
    """
    errors: list[ValidationError] = []
    block_index = entry.get("block_index")
    if comp_type in ("logical_gates", "logical_measurement"):
        if block_index is None:
            errors.append(
                ValidationError(
                    entry_path,
                    rules.READOUT_BLOCK_INDEX_REQUIRED,
                    f"{field} entry in a logical-addressing operation must carry a "
                    "block_index naming its operand block.",
                    "error",
                )
            )
        elif _is_plain_int(block_index) and operand_blocks and block_index not in operand_blocks:
            errors.append(
                ValidationError(
                    f"{entry_path}.block_index",
                    rules.READOUT_BLOCK_INDEX_OPERAND,
                    f"block_index {block_index} does not match any operand block value "
                    f"(operand blocks: {sorted(operand_blocks)}).",
                    "error",
                )
            )
    elif block_index is not None:
        errors.append(
            ValidationError(
                f"{entry_path}.block_index",
                rules.READOUT_BLOCK_INDEX_FORBIDDEN,
                f"{field} entry in a single-block operation must not carry a block_index; "
                "only multi-block operations address blocks by index.",
                "error",
            )
        )
    if comp_type == "reset" and entry.get("frame") is None:
        errors.append(
            ValidationError(
                entry_path,
                rules.READOUT_FRAME_REQUIRED,
                f"{field} entry in a reset variant must carry a frame; the reset kind "
                "has no default frame.",
                "error",
            )
        )
    return errors


def _transversal_readout_shape_findings(
        entry_path: str, entry: dict, *, creg_size: object, n: object,
        row_count: int | None, supports: list[frozenset[int]] | None) -> list[ValidationError]:
    """Return the findings on the shape of a ``transversal_readout_cregs`` entry.

    The register's size must equal ``len(qubits)``, or ``n`` when ``qubits``
    is absent. The entries of ``qubits`` are distinct and lie in
    ``0 .. n - 1``; ``indices`` is strictly increasing and below the
    source's row count; the support of every declared row lies within the
    entries of ``qubits``. A repeated qubit is reported at each later
    occurrence and an index not greater than its predecessor at that
    index; the coverage finding, one per entry, points at ``qubits`` and
    names the uncovered rows, leaving out an index outside the source's
    rows. The coverage check runs only when ``qubits`` is present, the
    register otherwise reading every qubit, and holds only integers.

    Args:
        entry_path (str): The entry's path, prefixing every finding's path.
        entry (dict): The entry body.
        creg_size (object): The ``size`` of the creg the entry names; a
            value that is not an integer, as for a name resolving to no
            creg, skips the size check.
        n (object): The code's ``n``; a value that is not an integer skips
            the checks that need it.
        row_count (int | None): The number of rows of the entry's source,
            ``None`` to skip the index range check.
        supports (list[frozenset[int]] | None): The support of each row of
            the entry's source, ``None`` to skip the coverage check.

    Returns:
        list[ValidationError]: The size finding, then the qubit repeat and
        range findings, the index order and range findings, then the
        coverage finding.
    """
    errors: list[ValidationError] = []
    name = entry.get("name")
    source = entry.get("source")
    qubits = entry.get("qubits")
    indices = entry.get("indices")
    qubits = qubits if isinstance(qubits, list) else None
    indices = indices if isinstance(indices, list) else None

    expected_size = len(qubits) if qubits is not None else n
    if _is_plain_int(creg_size) and _is_plain_int(expected_size) and creg_size != expected_size:
        basis = "qubits has" if qubits is not None else "code.n is"
        errors.append(
            ValidationError(
                entry_path,
                rules.TRO_REG_SIZE,
                f"Register '{name}' has size {creg_size} but {basis} {expected_size}.",
                "error",
            )
        )

    if qubits is not None:
        seen: set[int] = set()
        for j, qubit in enumerate(qubits):
            if not _is_plain_int(qubit):
                continue
            if qubit in seen:
                errors.append(
                    ValidationError(
                        f"{entry_path}.qubits[{j}]",
                        rules.TRO_QUBITS_DISTINCT,
                        f"Qubit {qubit} repeats an earlier entry of qubits; each register bit reads a distinct qubit.",
                        "error",
                    )
                )
            seen.add(qubit)
        if _is_plain_int(n):
            for j, qubit in enumerate(qubits):
                if _is_plain_int(qubit) and not 0 <= qubit < n:
                    errors.append(
                        ValidationError(
                            f"{entry_path}.qubits[{j}]",
                            rules.TRO_QUBITS_RANGE,
                            f"Qubit {qubit} is outside 0 .. code.n - 1 (code.n = {n}).",
                            "error",
                        )
                    )

    if indices is not None:
        for j in range(1, len(indices)):
            earlier, later = indices[j - 1], indices[j]
            if _is_plain_int(earlier) and _is_plain_int(later) and later <= earlier:
                errors.append(
                    ValidationError(
                        f"{entry_path}.indices[{j}]",
                        rules.TRO_INDICES_ORDER,
                        f"Index {later} is not greater than the index {earlier} before it; "
                        "indices is strictly increasing.",
                        "error",
                    )
                )

    if indices is not None and row_count is not None:
        for j, index in enumerate(indices):
            if _is_plain_int(index) and not 0 <= index < row_count:
                errors.append(
                    ValidationError(
                        f"{entry_path}.indices[{j}]",
                        rules.TRO_INDICES_RANGE,
                        f"Index {index} >= source '{source}' operator count {row_count}.",
                        "error",
                    )
                )

    if qubits is not None and supports is not None and all(_is_plain_int(qubit) for qubit in qubits):
        read = set(qubits)
        rows = (
            range(len(supports)) if indices is None
            else [index for index in indices if _is_plain_int(index) and 0 <= index < len(supports)]
        )
        uncovered = [row for row in rows if not supports[row] <= read]
        if uncovered:
            errors.append(
                ValidationError(
                    f"{entry_path}.qubits",
                    rules.TRO_COVERAGE,
                    f"Rows {uncovered} of source '{source}' act on qubits the register does not read.",
                    "error",
                )
            )
    return errors


def _transversal_readouts_repeat_a_check(earlier: dict, later: dict) -> bool:
    """Return whether two ``transversal_readout_cregs`` entries declare a common check of one source.

    An absent ``indices`` names every row of the source, so it shares a
    check with any entry of that source naming at least one row; an empty
    ``indices`` names none.

    Args:
        earlier (dict): The body of the earlier entry.
        later (dict): The body of the later entry.

    Returns:
        bool: Whether both entries carry one string ``source`` and their
        ``indices`` select a common row of it; ``False`` when either
        ``indices`` is present but not a list.
    """
    source = earlier.get("source")
    if not isinstance(source, str) or later.get("source") != source:
        return False
    earlier_indices, later_indices = earlier.get("indices"), later.get("indices")
    if not all(indices is None or isinstance(indices, list) for indices in (earlier_indices, later_indices)):
        return False
    if earlier_indices is None or later_indices is None:
        other = later_indices if earlier_indices is None else earlier_indices
        return other is None or len(other) > 0
    earlier_rows = {index for index in earlier_indices if _is_plain_int(index)}
    return any(_is_plain_int(index) and index in earlier_rows for index in later_indices)


def _transversal_readouts_disagree(earlier: dict, later: dict, creg_size: object) -> bool:
    """Return whether two ``transversal_readout_cregs`` entries naming one register differ in ``block_index`` or ``qubits``.

    ``block_index`` is compared only between two integer values. An absent
    ``qubits`` reads bit ``i`` from block qubit ``i``, so it agrees with a
    list of ``0`` to the register's size minus one; with the size unknown,
    ``qubits`` is compared only between two present lists.

    Args:
        earlier (dict): The body of the earlier entry.
        later (dict): The body of the later entry.
        creg_size (object): The ``size`` of the creg both entries name; a
            value that is not an integer, as for a name resolving to no
            creg, leaves the size unknown.

    Returns:
        bool: Whether the entries differ in ``block_index`` or in the qubits
        the register's bits read; the ``qubits`` comparison is skipped when
        either value is present but not a list.
    """
    earlier_block, later_block = earlier.get("block_index"), later.get("block_index")
    if _is_plain_int(earlier_block) and _is_plain_int(later_block) and earlier_block != later_block:
        return True
    earlier_qubits, later_qubits = earlier.get("qubits"), later.get("qubits")
    if not all(qubits is None or isinstance(qubits, list) for qubits in (earlier_qubits, later_qubits)):
        return False
    if not _is_plain_int(creg_size):
        return earlier_qubits is not None and later_qubits is not None and earlier_qubits != later_qubits
    identity = list(range(creg_size))
    return (identity if earlier_qubits is None else earlier_qubits) != (
        identity if later_qubits is None else later_qubits)


# stabilizer_generators is only meaningful for stabilizer-family code types
_STABILIZER_GENS_ALLOWED_TYPES = {"stabilizer", "subsystem_stabilizer"}
# gauge_generators is only meaningful for subsystem_stabilizer; subsystem_css is deferred
_GAUGE_GENS_ALLOWED_TYPES = {"subsystem_stabilizer"}

# Measurement-basis alphabet for data_measurement outer keys.
# The format restricts to a single character applied uniformly across the block.
_BASIS_KEY_ALPHABET: frozenset[str] = frozenset({"Z", "X", "Y"})

# Operations that act on the whole data register of one code block; every
# variant of these must inherit that register.
_DATA_REGISTER_BOUND_TYPES: frozenset[str] = frozenset(
    {"state_preparation", "reset", "data_measurement"}
)

# All binary matrix field names in the code section
_CODE_MATRIX_FIELDS = {"H_X", "H_Z", "gauge_X", "gauge_Z"}

# Pauli string list fields
_CODE_PAULI_LIST_FIELDS = {"stabilizer_generators", "gauge_generators"}


# Every purpose the schema recognizes; mirrors the schema's purpose enum. The
# rule fires only for one of these that is misplaced; non-string and out-of-enum
# purposes are left to the schema check.
_ALL_REGISTER_PURPOSES: frozenset[str] = frozenset(
    {"logical_data", "logical_measurement", "syndrome", "verification", "flag",
     "cat", "magic_state", "transversal_readout", "custom"}
)

# The logical-readout purposes mark the registers a consumer reads a logical
# result from. A dynamic declaration may carry one only as the register the
# variant designates as its result register.
_READOUT_REGISTER_PURPOSES: frozenset[str] = frozenset(
    {"logical_data", "logical_measurement"}
)

# The kinds carrying a result_creg -> where their result register may stand
# among the readout declarations, quoted in the placement finding.
_RESULT_CREG_PLACEMENT: dict[str, str] = {
    "data_measurement": "a data_measurement's result_creg may appear only in transversal_readout_cregs.",
    "logical_measurement": "a logical_measurement's result_creg may appear in neither readout field.",
}

# Allowed user-named template register names: a conventional identifier (a
# leading ASCII letter, then ASCII letters, digits, and underscores). A
# consumer maps these names onto physical register identifiers, whose
# character class is typically restrictive, so this keeps a file portable.
_REGISTER_NAME_PATTERN: re.Pattern[str] = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


# Operand-group helpers

def _is_plain_int(value: object) -> bool:
    """Return whether *value* is an integer usable as a block or operand index.

    ``bool`` is an ``int`` subclass, so a ``True`` or ``False`` label would
    otherwise pass an ``isinstance(value, int)`` guard and be read as the
    index ``1`` or ``0``.

    Args:
        value (object): The candidate index value.

    Returns:
        bool: ``True`` when *value* is an ``int`` and not a ``bool``.
    """
    return isinstance(value, int) and not isinstance(value, bool)


def _operands_well_formed(operands: list) -> bool:
    """Return whether every operand entry is structurally usable for the
    partition-based operand checks.

    The block-index-consistency and wildcard-soundness checks partition
    operands by block and count them per block. A malformed entry leaves that
    view incomplete, so those checks treat the group as unusable and skip it
    rather than drawing a finding from the surviving entries.

    Args:
        operands (list): The operand-group's operand list.

    Returns:
        bool: ``True`` when every entry is a dict whose ``block`` is a plain
        integer and whose ``logical_qubit`` is ``null`` or a plain integer.
    """
    for op in operands:
        if not isinstance(op, dict):
            return False
        if not _is_plain_int(op.get("block")):
            return False
        logical_qubit = op.get("logical_qubit")
        if logical_qubit is not None and not _is_plain_int(logical_qubit):
            return False
    return True


def _canonical_operand_signature(
    operands: list,
) -> tuple[tuple[int, Any], ...] | None:
    """Return an operand list's ``(block, logical_qubit)`` signature with the
    ``block`` labels canonicalised to first-appearance ranks.

    Operand-group lookup compares only the partition the labels induce, never
    the label values, so two operand lists with agreeing canonicalised
    signatures address the same calls.

    Args:
        operands (list): The operand-group's operand list. Each entry is
            expected to be a dict with a ``block`` index and a
            ``logical_qubit`` value (an integer or ``null``).

    Returns:
        tuple[tuple[int, Any], ...] | None: One ``(block rank, logical_qubit)``
        pair per entry, in declaration order; ``None`` when any operand entry
        is malformed (a non-dict entry, a ``block`` that is not a plain
        integer, or a ``logical_qubit`` that is neither ``null`` nor a plain
        integer).
    """
    # A malformed operand entry leaves the group incomplete: reject the whole
    # list so a caller skips it rather than canonicalising the surviving
    # entries and drawing a false collision against a sibling group.
    if not _operands_well_formed(operands):
        return None
    label_ranks: dict[int, int] = {}
    return tuple(
        (
            label_ranks.setdefault(op.get("block"), len(label_ranks)),
            op.get("logical_qubit"),
        )
        for op in operands
    )


def _agrees_where_both_pin(
    left: tuple[Any, ...],
    right: tuple[Any, ...],
) -> bool:
    """Return whether two operand signatures pin the same logical qubit wherever both pin.

    A call an operand group accepts carries that group's pinned logical
    qubits, so two groups pinning different qubits at one position share no
    call at all.

    Args:
        left (tuple[Any, ...]): Logical qubits of one signature, one entry per
            operand, ``None`` for a wildcard.
        right (tuple[Any, ...]): Logical qubits of the other signature,
            positionally aligned with ``left``.

    Returns:
        bool: Whether no position pins a different logical qubit in the two.
    """
    return all(
        a is None or b is None or a == b
        for a, b in zip(left, right)
    )


def _pins_a_logical_qubit_twice_on_one_block(
    signature: tuple[tuple[int, Any], ...],
) -> bool:
    """Return whether an operand signature pins one logical qubit twice on a
    single block.

    A call's operands on one block are distinct logical qubits, so an operand
    group repeating a concrete ``logical_qubit`` within a block matches no call
    at all.

    Args:
        signature (tuple[tuple[int, Any], ...]): A canonical operand signature,
            one ``(block rank, logical_qubit)`` pair per operand.

    Returns:
        bool: ``True`` when two operands share a block rank and a concrete
        ``logical_qubit``; ``False`` otherwise.
    """
    # Membership over a list compares by equality, so an unhashable
    # logical_qubit value from a schema-invalid document does not raise here.
    seen: list[tuple[int, Any]] = []
    for block_rank, logical_qubit in signature:
        if logical_qubit is None:
            continue
        if (block_rank, logical_qubit) in seen:
            return True
        seen.append((block_rank, logical_qubit))
    return False


# QASM helpers

def _qasm_strip_comments_and_blanks(qasm: str) -> list[str]:
    """Return the fragment's statements (semicolon-terminated lines) with line
    comments (``// ...``) and blank lines removed. Block comments (``/* */``)
    are stripped naively; preamble declarations (``OPENQASM``, ``include``)
    are retained; the caller reads only the first and last *circuit*
    statements.
    """
    # Strip block comments.
    cleaned = re.sub(r"/\*.*?\*/", "", qasm, flags=re.DOTALL)
    # Split into logical statements on semicolon, but preserve a line-number
    # proxy by splitting on newline first then joining. The caller reads the
    # first and last statements that act as circuit operations.
    statements: list[str] = []
    buf: list[str] = []
    for raw_line in cleaned.splitlines():
        line = raw_line.split("//", 1)[0].strip()
        if not line:
            continue
        buf.append(line)
        if line.endswith(";"):
            stmt = " ".join(buf).strip()
            if stmt:
                statements.append(stmt)
            buf = []
    # Tail without terminating semicolon: leave out (invalid QASM anyway).
    return statements


def _qasm_is_circuit_statement(stmt: str) -> bool:
    """True iff ``stmt`` is a circuit-level statement (not a header line).

    Header statements (``OPENQASM``, ``include``) and register declarations
    (``qubit[...]``, ``bit[...]``, ``qreg``, ``creg``) are ignored when
    determining the fragment's first / last circuit statements.
    """
    low = stmt.lower().lstrip()
    if low.startswith("openqasm"):
        return False
    if low.startswith("include"):
        return False
    if low.startswith(("qubit", "bit", "qreg", "creg")):
        return False
    return True


def _qasm_boundary_barrier_hits(qasm: str) -> list[str]:
    """Return a list of human-readable position labels for boundary barriers, read from the fragment text.

    The scan follows no block nesting: the fragment's first and last
    semicolon-terminated circuit statements decide the labels, wherever in the
    fragment they sit.

    An empty list means no boundary-barrier violations.
    """
    hits: list[str] = []
    statements = _qasm_strip_comments_and_blanks(qasm)
    circuit_stmts = [s for s in statements if _qasm_is_circuit_statement(s)]
    if not circuit_stmts:
        return hits
    first = circuit_stmts[0].lower().lstrip()
    last = circuit_stmts[-1].lower().lstrip()
    if first.startswith("barrier"):
        hits.append("begins")
    # Avoid double-reporting when the fragment has exactly one statement and
    # it is a barrier.
    if last.startswith("barrier") and (len(circuit_stmts) > 1 or not hits):
        hits.append("ends")
    return hits


# Leading marker the qasm3 importer prepends to register names it must escape.
_QASM_ESCAPE_PREFIX = "esc_"


def _strip_qasm_escape(name: str) -> str:
    """Return ``name`` without the qasm3 importer's escape prefix, if present."""
    if name.startswith(_QASM_ESCAPE_PREFIX):
        return name[len(_QASM_ESCAPE_PREFIX):]
    return name


# Schema loading (module-level, process-wide cache)


@functools.cache
def _load_packaged_schema() -> dict | None:
    """Load the packaged JSON Schema, cached for the process lifetime."""
    schema_path = Path(__file__).parent / "schema" / f"qecx_v{CURRENT_QECX_VERSION}.schema.json"
    if not schema_path.exists():
        return None
    try:
        with open(schema_path, encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        raise QECXValidatorError(
            f"Packaged schema '{schema_path.name}' is not valid JSON: {e}"
        ) from e


@functools.cache
def _packaged_schema_validator() -> Any | None:
    """Return a process-wide cached ``Draft202012Validator`` instance, or ``None``."""
    if not _HAS_JSONSCHEMA:
        return None
    schema = _load_packaged_schema()
    if schema is None:
        return None
    return Draft202012Validator(schema)


# Validator class

class QECXSemanticValidator:
    """Two-pass validator: JSON Schema (structural) then semantic rules (cross-field).

    Usage::

        validator = QECXSemanticValidator()
        errors = validator.validate(parsed_json, container="inline")
    """

    _LOADER_MAJOR = int(CURRENT_QECX_VERSION.split(".")[0])
    _LOADER_MINOR = int(CURRENT_QECX_VERSION.split(".")[1])

    # Public API

    @beartype
    def validate(self, data: dict, *, container: Literal["inline", "archive"] = "inline") -> list[ValidationError]:
        """Validate a parsed QECX document dict.

        Args:
            data (dict): The parsed JSON document as a Python dict.
            container (Literal["inline", "archive"]): The container form the
                document was read from. ``"inline"`` forbids ``$ref`` objects;
                ``"archive"`` admits them.

        Returns:
            list[ValidationError]: All validation findings. An empty list means the document is valid.
        """
        errors: list[ValidationError] = []
        errors.extend(self._validate_schema(data))
        if not self._has_blocking_schema_errors(errors):
            errors.extend(self._validate_semantic(data, container=container))
        # Final check: a rule id absent from the registry reaching here is a
        # machinery failure, not a document finding.
        for finding in errors:
            if finding.rule_id not in rules.ALL_RULES:
                raise QECXValidatorError(
                    f"Validator emitted unregistered rule id {finding.rule_id!r}."
                )
        return errors

    # Pass 1: JSON Schema

    def _validate_schema(self, data: dict) -> list[ValidationError]:
        """Run JSON Schema validation and return errors."""
        validator = _packaged_schema_validator()
        if validator is None:
            return []
        errors: list[ValidationError] = []
        for error in validator.iter_errors(data):
            path = ".".join(str(p) for p in error.absolute_path) or "<root>"
            errors.append(
                ValidationError(
                    path=path,
                    rule_id=rules.JSON_SCHEMA,
                    message=error.message,
                    severity="error",
                )
            )
        return errors

    def _has_blocking_schema_errors(self, errors: list[ValidationError]) -> bool:
        """Return True if there are schema errors severe enough to skip semantic pass.

        Blocking conditions: missing required top-level keys, wrong types for
        top-level sections (e.g. ``code`` is not an object).
        """
        for err in errors:
            if err.rule_id != "JSON_SCHEMA":
                continue
            # Missing required top-level keys
            if err.path == "<root>" and "required" in err.message.lower():
                return True
            # Wrong type for top-level section
            if err.path in (
                "code", "register_template", "operations", "qec_version",
            ) and "is not of type" in err.message:
                return True
        return False

    # Pass 2: Semantic validation

    def _validate_semantic(
        self, data: dict, *, container: Literal["inline", "archive"] = "inline"
    ) -> list[ValidationError]:
        """Run all semantic validation rules."""
        errors: list[ValidationError] = []

        # Version checks
        errors.extend(self._check_version(data))

        # Archive / $ref checks
        if container == "inline":
            errors.extend(self._check_no_refs(data))

        # Code section
        errors.extend(self._check_code_section(data))

        # Register template section
        errors.extend(self._check_register_template(data))

        # Operations section
        errors.extend(self._check_operations(data))

        # Qubit layout section
        errors.extend(self._check_qubit_layout(data))

        # Error correction cycle section
        errors.extend(self._check_error_correction_cycle(data))

        # References (top-level + variant-level citation keys)
        errors.extend(self._check_references(data))

        # Decoder-config section
        errors.extend(self._check_decoder_config(data))

        return errors

    # Version checks

    def _check_version(self, data: dict) -> list[ValidationError]:
        errors: list[ValidationError] = []
        version_str = data.get("qec_version", "")
        if not isinstance(version_str, str):
            return errors  # schema handles type
        parts = version_str.split(".")
        if len(parts) < 2:
            errors.append(
                ValidationError(
                    "qec_version", rules.VERSION_MAJOR,
                    f"Cannot parse version string '{version_str}'; expected 'major.minor'.",
                    "error",
                )
            )
            return errors
        try:
            major = int(parts[0])
        except ValueError:
            errors.append(
                ValidationError(
                    "qec_version", rules.VERSION_MAJOR,
                    f"Cannot parse major version from '{version_str}'.",
                    "error",
                )
            )
            return errors
        if major != self._LOADER_MAJOR:
            errors.append(
                ValidationError(
                    "qec_version", rules.VERSION_MAJOR,
                    f"Unsupported major version {major} (loader supports {self._LOADER_MAJOR}).",
                    "error",
                )
            )
            return errors
        try:
            minor = int(parts[1])
        except ValueError:
            minor = 0
        if minor > self._LOADER_MINOR:
            errors.append(
                ValidationError(
                    "qec_version", rules.VERSION_MINOR,
                    f"File minor version {minor} is newer than loader minor "
                    f"version {self._LOADER_MINOR}; unknown fields will be ignored.",
                    "warning",
                )
            )
        return errors

    def _check_version_features(self, data: dict) -> list[ValidationError]:
        """Validate that the declared ``qec_version`` covers every format feature the document uses.

        A feature of ``features.FORMAT_FEATURES`` is used when its test holds
        on ``data``, and it needs at least the version that introduced it.
        When the declared version is older than a used feature needs, one
        error at ``qec_version`` names each such feature with the version it
        needs. A ``qec_version`` that is not a ``"major.minor"`` string yields
        none; the schema and version checks report it.

        Args:
            data (dict): The parsed document.

        Returns:
            list[ValidationError]: At most one ``VERSION_FEATURES`` finding.
        """
        raise NotImplementedError(rules.VERSION_FEATURES)

    def _check_required_features(self, data: dict) -> list[ValidationError]:
        """Validate the top-level ``required_features`` list against the format features.

        Two rules, both errors:
          - REQUIRED_FEATURES_KNOWN: every listed name is the name of a feature
            of ``features.FORMAT_FEATURES``; one finding per entry that names
            an unknown feature, at that entry.
          - REQUIRED_FEATURES_COMPLETE: the listed names are exactly the
            must-understand features the document uses, where an absent list
            names none; one finding at ``required_features`` names the used
            must-understand features the list omits and the known features it
            lists that are not must-understand features the document uses.

        An unknown name is reported only as unknown. A ``required_features``
        that is not a list yields no finding of either rule; an entry that is
        not a string yields none and is left out of the comparison; a name
        listed twice counts once in the comparison. The schema check reports
        all three.

        Args:
            data (dict): The parsed document.

        Returns:
            list[ValidationError]: The ``REQUIRED_FEATURES_KNOWN`` findings,
            in list order, followed by at most one
            ``REQUIRED_FEATURES_COMPLETE`` finding.
        """
        raise NotImplementedError(f"{rules.REQUIRED_FEATURES_KNOWN}, {rules.REQUIRED_FEATURES_COMPLETE}")

    # $ref checks (REF_IN_INLINE)

    def _check_no_refs(self, data: dict) -> list[ValidationError]:
        """Walk the entire document and flag any ``$ref`` objects."""
        errors: list[ValidationError] = []
        self._walk_for_refs(data, "", errors)
        return errors

    def _walk_for_refs(
        self, obj: Any, path: str, errors: list[ValidationError]
    ) -> None:
        if isinstance(obj, dict):
            if "$ref" in obj:
                errors.append(
                    ValidationError(
                        path or "<root>",
                        rules.REF_IN_INLINE,
                        f"$ref objects are not allowed in an inline container "
                        f"(found $ref=\"{obj['$ref']}\").",
                        "error",
                    )
                )
            for key, value in obj.items():
                child_path = f"{path}.{key}" if path else key
                self._walk_for_refs(value, child_path, errors)
        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                child_path = f"{path}[{i}]"
                self._walk_for_refs(item, child_path, errors)

    # Code section checks

    def _check_code_section(self, data: dict) -> list[ValidationError]:
        errors: list[ValidationError] = []
        code = data.get("code")
        if not isinstance(code, dict):
            return errors

        code_type = code.get("code_type", "")
        n = code.get("n")
        k = code.get("k")

        if not isinstance(n, int) or n <= 0:
            n = None
        if not isinstance(k, int) or k <= 0:
            k = None

        # CSS-family checks: H_X @ H_Z^T == 0 mod 2, and pure-type logical operators
        if code_type in ("css", "subsystem_css"):
            errors.extend(self._check_css_orthogonality(code))
            errors.extend(self._check_css_logical_purity(code))

        # Check that every parity-check matrix has the correct number of columns (== code.n)
        if n is not None:
            for field_name in _CODE_MATRIX_FIELDS:
                fval = code.get(field_name)
                if fval is None:
                    continue
                shape = _matrix_shape(fval)
                if shape is None:
                    continue  # $ref or unrecognized
                nrows, ncols = shape
                # Skip column check on empty dense matrices (0 rows, 0 cols)
                # since the dense format cannot represent an empty 0xN matrix.
                # The sparse format preserves shape and is checked normally.
                if nrows == 0 and ncols == 0 and isinstance(fval, list):
                    continue
                if ncols != n:
                    errors.append(
                        ValidationError(
                            f"code.{field_name}",
                            rules.MATRIX_COLUMNS,
                            f"Matrix has {ncols} columns but code.n = {n}.",
                            "error",
                        )
                    )

        # Validate logical operator count (== k) and Pauli string length (== n)
        log_ops = code.get("logical_operators")
        if isinstance(log_ops, dict):
            for pauli_type in ("X", "Z"):
                ops = log_ops.get(pauli_type)
                if not isinstance(ops, list):
                    continue
                if k is not None and len(ops) != k:
                    errors.append(
                        ValidationError(
                            f"code.logical_operators.{pauli_type}",
                            rules.LOGICAL_OP_COUNT,
                            f"Expected {k} logical {pauli_type} operators (code.k), "
                            f"got {len(ops)}.",
                            "error",
                        )
                    )
                if n is not None:
                    for idx, op_str in enumerate(ops):
                        if isinstance(op_str, str) and len(op_str) != n:
                            errors.append(
                                ValidationError(
                                    f"code.logical_operators.{pauli_type}[{idx}]",
                                    rules.LOGICAL_OP_LENGTH,
                                    f"Pauli string length {len(op_str)} != code.n = {n}.",
                                    "error",
                                )
                            )

        # Validate Pauli-string generator lengths (== n)
        if n is not None:
            for field_name in _CODE_PAULI_LIST_FIELDS:
                pauli_list = code.get(field_name)
                if not isinstance(pauli_list, list):
                    continue
                for idx, s in enumerate(pauli_list):
                    if isinstance(s, str) and len(s) != n:
                        errors.append(
                            ValidationError(
                                f"code.{field_name}[{idx}]",
                                rules.STABILIZER_GEN_LENGTH,
                                f"Pauli string length {len(s)} != code.n = {n}.",
                                "error",
                            )
                        )

        if (
            code.get("stabilizer_generators") is not None
            and code_type not in _STABILIZER_GENS_ALLOWED_TYPES
        ):
            errors.append(
                ValidationError(
                    "code.stabilizer_generators",
                    rules.STABILIZER_GENS_CODE_TYPE,
                    f"stabilizer_generators is only valid for code_type 'stabilizer' or "
                    f"'subsystem_stabilizer', not '{code_type}'.",
                    "error",
                )
            )
        if (
            code.get("gauge_generators") is not None
            and code_type not in _GAUGE_GENS_ALLOWED_TYPES
        ):
            errors.append(
                ValidationError(
                    "code.gauge_generators",
                    rules.GAUGE_GENS_CODE_TYPE,
                    f"gauge_generators is only valid for code_type 'subsystem_stabilizer', "
                    f"not '{code_type}'.",
                    "error",
                )
            )

        return errors

    def _check_css_orthogonality(self, code: dict) -> list[ValidationError]:
        """CSS_ORTHOGONALITY: H_X @ H_Z.T == 0 (mod 2)."""
        errors: list[ValidationError] = []
        hx = _load_matrix(code.get("H_X"))
        hz = _load_matrix(code.get("H_Z"))
        if hx is None or hz is None:
            return errors  # Cannot check if matrices are $ref or absent
        if hx.ndim != 2 or hz.ndim != 2:
            return errors
        if hx.shape[1] != hz.shape[1]:
            # Column mismatch is caught by MATRIX_COLUMNS; don't double-report
            return errors
        product = (hx @ hz.T) % 2
        if np.any(product != 0):
            errors.append(
                ValidationError(
                    "code",
                    rules.CSS_ORTHOGONALITY,
                    "H_X @ H_Z^T is not zero mod 2. CSS codes require "
                    "H_X * H_Z^T = 0 over GF(2).",
                    "error",
                )
            )
        return errors

    def _check_css_logical_purity(self, code: dict) -> list[ValidationError]:
        """CSS_LOGICAL_PURITY: X logicals are pure-X, Z logicals are pure-Z."""
        errors: list[ValidationError] = []
        log_ops = code.get("logical_operators")
        if not isinstance(log_ops, dict):
            return errors
        allowed = {"X": set("IX"), "Z": set("IZ")}
        for pauli_type in ("X", "Z"):
            ops = log_ops.get(pauli_type)
            if not isinstance(ops, list):
                continue
            for idx, op_str in enumerate(ops):
                if not isinstance(op_str, str):
                    continue
                if set(op_str) - allowed[pauli_type]:
                    errors.append(
                        ValidationError(
                            f"code.logical_operators.{pauli_type}[{idx}]",
                            rules.CSS_LOGICAL_PURITY,
                            f"CSS {pauli_type} logical operator must be a pure-{pauli_type} "
                            f"Pauli string (only 'I' and '{pauli_type}').",
                            "error",
                        )
                    )
        return errors

    # Register template checks

    def _check_register_template(self, data: dict) -> list[ValidationError]:
        errors: list[ValidationError] = []
        reg_tmpl = data.get("register_template")
        if not isinstance(reg_tmpl, dict):
            return errors
        code = data.get("code", {})
        n = code.get("n") if isinstance(code, dict) else None

        pcb = reg_tmpl.get("per_code_block")
        if not isinstance(pcb, dict):
            return errors

        # REG_DATA_QREG_SIZE
        data_qreg = pcb.get(RESERVED_DATA_QREG_KEY)
        if isinstance(data_qreg, dict):
            dq_size = data_qreg.get("size")
            if isinstance(n, int) and isinstance(dq_size, int) and dq_size != n:
                errors.append(
                    ValidationError(
                        "register_template.per_code_block.data_qreg.size",
                        rules.REG_DATA_QREG_SIZE,
                        f"data_qreg.size = {dq_size} but code.n = {n}.",
                        "error",
                    )
                )

            # REG_DATA_QREG_PURPOSE
            purpose = data_qreg.get("purpose")
            if purpose is not None and purpose != "logical_data":
                errors.append(
                    ValidationError(
                        "register_template.per_code_block.data_qreg.purpose",
                        rules.REG_DATA_QREG_PURPOSE,
                        f"data_qreg purpose must be absent or 'logical_data', "
                        f"got '{purpose}'.",
                        "error",
                    )
                )

        # REG_NAME_UNIQUENESS
        all_names = self._collect_template_register_names(reg_tmpl)
        seen: dict[str, str] = {}
        for name, location in all_names:
            if name in seen:
                errors.append(
                    ValidationError(
                        "register_template",
                        rules.REG_NAME_UNIQUENESS,
                        f"Duplicate register name '{name}' found in both "
                        f"'{seen[name]}' and '{location}'.",
                        "error",
                    )
                )
            else:
                seen[name] = location

        # REG_TEMPLATE_PURPOSE
        errors.extend(self._check_template_register_purposes(reg_tmpl))

        # REG_NAME_PATTERN
        errors.extend(self._check_template_register_name_patterns(reg_tmpl))

        return errors

    def _check_template_register_purposes(
            self, reg_tmpl: dict) -> list[ValidationError]:
        """Check that each template register's purpose fits its kind.

        Scans the ``ancilla_qregs`` and ``cregs`` maps of both
        ``per_code_block`` and ``global`` tiers. The purposes a register
        may declare follow its kind, quantum or classical, and are the
        same at either tier. ``data_qreg`` is out of scope here; its
        purpose is covered by the data-register purpose check. An absent
        purpose defaults to custom and is always allowed.

        Args:
            reg_tmpl (dict): The ``register_template`` mapping.

        Returns:
            list[ValidationError]: One ``REG_TEMPLATE_PURPOSE`` error per entry
            whose purpose is invalid for its position.
        """
        errors: list[ValidationError] = []

        # (tier, kind, allowed-set, kind-noun-for-message). Stable order keeps
        # output deterministic across runs.
        positions = (
            ("per_code_block", "ancilla_qregs", TEMPLATE_ANCILLA_PURPOSES, "ancilla"),
            ("global", "ancilla_qregs", TEMPLATE_ANCILLA_PURPOSES, "ancilla"),
            ("per_code_block", "cregs", TEMPLATE_CREG_PURPOSES, "classical"),
            ("global", "cregs", TEMPLATE_CREG_PURPOSES, "classical"),
        )

        for tier, kind, allowed, kind_noun in positions:
            scope = reg_tmpl.get(tier)
            if not isinstance(scope, dict):
                continue
            entries = scope.get(kind)
            if not isinstance(entries, dict):
                continue
            for name, entry in entries.items():
                if not isinstance(entry, dict):
                    continue
                purpose = entry.get("purpose")
                # Non-string or out-of-enum purposes are schema errors; defer to
                # the schema check (and avoid an unhashable-key crash on lists).
                if (not isinstance(purpose, str)
                        or purpose not in _ALL_REGISTER_PURPOSES
                        or purpose in allowed):
                    continue
                allowed_list = ", ".join(sorted(allowed))
                errors.append(
                    ValidationError(
                        f"register_template.{tier}.{kind}.{name}.purpose",
                        rules.REG_TEMPLATE_PURPOSE,
                        f"{kind_noun} register '{name}' in {tier} has purpose "
                        f"'{purpose}', which is not valid here; allowed: "
                        f"{allowed_list}.",
                        "error",
                    )
                )

        return errors

    def _check_template_register_name_patterns(
            self, reg_tmpl: dict) -> list[ValidationError]:
        """Check user-named template register names are valid identifiers.

        Scans the ``ancilla_qregs`` and ``cregs`` maps of both
        ``per_code_block`` and ``global`` tiers. A name that does not match
        ``_REGISTER_NAME_PATTERN`` (a leading letter, then letters, digits,
        and underscores) is not a portable register identifier and may be
        unrepresentable by a consuming tool. ``data_qreg`` is out of scope: it
        is a fixed field, not a user-chosen name.

        Args:
            reg_tmpl (dict): The ``register_template`` mapping.

        Returns:
            list[ValidationError]: One ``REG_NAME_PATTERN`` error per
            user-named register whose name violates the required pattern.
        """
        errors: list[ValidationError] = []

        # (tier, kind). Stable order keeps output deterministic across runs.
        positions = (
            ("per_code_block", "ancilla_qregs"),
            ("global", "ancilla_qregs"),
            ("per_code_block", "cregs"),
            ("global", "cregs"),
        )

        for tier, kind in positions:
            scope = reg_tmpl.get(tier)
            if not isinstance(scope, dict):
                continue
            entries = scope.get(kind)
            if not isinstance(entries, dict):
                continue
            for name in entries:
                if _REGISTER_NAME_PATTERN.match(name):
                    continue
                errors.append(
                    ValidationError(
                        f"register_template.{tier}.{kind}.{name}",
                        rules.REG_NAME_PATTERN,
                        f"register name '{name}' in {tier}.{kind} must match "
                        f"'{_REGISTER_NAME_PATTERN.pattern}'.",
                        "error",
                    )
                )

        return errors

    def _collect_template_register_names(
        self, reg_tmpl: dict
    ) -> list[tuple[str, str]]:
        """Collect all (name, location_string) pairs from register_template.

        Includes data_qreg (named ``"data_qreg"``), all ancilla_qregs keys,
        and all cregs keys from both ``global`` and ``per_code_block``.
        """
        names: list[tuple[str, str]] = []

        for scope_key in ("global", "per_code_block"):
            scope = reg_tmpl.get(scope_key)
            if not isinstance(scope, dict):
                continue

            prefix = f"register_template.{scope_key}"

            # data_qreg (only in per_code_block)
            if scope_key == "per_code_block" and RESERVED_DATA_QREG_KEY in scope:
                names.append((RESERVED_DATA_QREG_KEY, f"{prefix}.data_qreg"))

            # ancilla_qregs
            aq = scope.get("ancilla_qregs")
            if isinstance(aq, dict):
                for name in aq:
                    names.append((name, f"{prefix}.ancilla_qregs.{name}"))

            # cregs
            cr = scope.get("cregs")
            if isinstance(cr, dict):
                for name in cr:
                    names.append((name, f"{prefix}.cregs.{name}"))

        return names

    def _get_all_template_register_names(self, data: dict) -> set[str]:
        """Return the set of all register names from register_template."""
        reg_tmpl = data.get("register_template")
        if not isinstance(reg_tmpl, dict):
            return set()
        return {name for name, _ in self._collect_template_register_names(reg_tmpl)}

    def _resolve_template_register_size(
        self, data: dict, scope: str, ref: str
    ) -> int | None:
        """Look up the size of a template register by scope and ref name.

        Args:
            data (dict): The full parsed document.
            scope (str): ``"global"`` or ``"block"``.
            ref (str): The register name as declared in register_template.

        Returns:
            int or None: The register size, or ``None`` if not found.
        """
        reg_tmpl = data.get("register_template", {})
        if scope == "block":
            scope_key = "per_code_block"
        elif scope == "global":
            scope_key = "global"
        else:
            return None

        scope_data = reg_tmpl.get(scope_key)
        if not isinstance(scope_data, dict):
            return None

        # data_qreg
        if ref == RESERVED_DATA_QREG_KEY and scope_key == "per_code_block":
            dq = scope_data.get(RESERVED_DATA_QREG_KEY)
            return dq.get("size") if isinstance(dq, dict) else None

        # ancilla_qregs
        aq = scope_data.get("ancilla_qregs", {})
        if isinstance(aq, dict) and ref in aq:
            entry = aq[ref]
            return entry.get("size") if isinstance(entry, dict) else None

        # cregs
        cr = scope_data.get("cregs", {})
        if isinstance(cr, dict) and ref in cr:
            entry = cr[ref]
            return entry.get("size") if isinstance(entry, dict) else None

        return None

    def _resolve_template_register_flavor(
        self, data: dict, scope: str, ref: str
    ) -> str | None:
        """Classify a template register ref as quantum or classical.

        Args:
            data (dict): The full parsed document.
            scope (str): ``"global"`` or ``"block"``.
            ref (str): The register name as declared in register_template.

        Returns:
            str or None: ``"quantum"`` for the reserved ``data_qreg`` or an
            ``ancilla_qregs`` entry, ``"classical"`` for a ``cregs`` entry,
            or ``None`` if the ref is not found at the given scope.
        """
        reg_tmpl = data.get("register_template", {})
        if scope == "block":
            scope_key = "per_code_block"
        elif scope == "global":
            scope_key = "global"
        else:
            return None

        scope_data = reg_tmpl.get(scope_key)
        if not isinstance(scope_data, dict):
            return None

        if ref == RESERVED_DATA_QREG_KEY and scope_key == "per_code_block":
            dq = scope_data.get(RESERVED_DATA_QREG_KEY)
            return "quantum" if isinstance(dq, dict) else None

        aq = scope_data.get("ancilla_qregs", {})
        if isinstance(aq, dict) and ref in aq:
            return "quantum"

        cr = scope_data.get("cregs", {})
        if isinstance(cr, dict) and ref in cr:
            return "classical"

        return None

    # Operations checks

    def _check_operations(self, data: dict) -> list[ValidationError]:
        errors: list[ValidationError] = []
        operations = data.get("operations")
        if not isinstance(operations, dict):
            return errors

        # Flat default/variants operations (single `{default, variants}` container).
        flat_dv_types = ["syndrome_measurement"]
        for comp_type in flat_dv_types:
            comp = operations.get(comp_type)
            if not isinstance(comp, dict):
                continue
            errors.extend(self._check_default_variants_operation(
                data, comp_type, comp
            ))

        # Keyed default/variants operations (outer-keyed by target state or basis).
        #   key_kind = "state" → STATE_KEY_VALUE / STATE_KEY_LENGTH
        #   key_kind = "basis" → DEST_BASIS_KEY
        keyed_dv_types: list[tuple[str, str]] = [
            ("state_preparation", "state"),
            ("data_measurement", "basis"),
            ("reset", "state"),
        ]
        for comp_type, key_kind in keyed_dv_types:
            comp = operations.get(comp_type)
            if not isinstance(comp, dict):
                continue
            errors.extend(self._check_keyed_default_variants_operation(
                data, comp_type, comp, key_kind
            ))

        # Logical-addressing operations
        gm_types = ["logical_gates", "logical_measurement"]
        for comp_type in gm_types:
            comp = operations.get(comp_type)
            if not isinstance(comp, dict):
                continue
            errors.extend(self._check_logical_addressing_operation(
                data, comp_type, comp
            ))

        return errors

    # Decoder-config section checks

    def _check_decoder_config(self, data: dict) -> list[ValidationError]:
        """Decoder-agnostic structural validation of ``decoder_config``.

        For each declared decoder slug it checks the structure that holds
        independent of the decoder: that every anchor key under a tag is a
        valid syndrome source for the code type or the reserved
        ``syndrome_measurement`` anchor; that each resolved source value's
        length matches the code's source-operator count and each
        ``syndrome_measurement`` override's length matches the named
        classical register's size; and that a ``syndrome_measurement``
        override names a real variant and a classical register declared in
        that variant and listed in its ``syndrome_cregs``. Parametric
        references are resolved once so the length checks see concrete
        values; a whole-value reference must resolve to a list, and one
        that does not is reported as ``DECODER_REF``. A slug outside the
        reserved decoder set is accepted with a ``warning``-severity finding
        noting that decoder-specific validation does not run for it.

        Args:
            data (dict): The full parsed document.

        Returns:
            list[ValidationError]: The findings, with rule ids
            ``DECODER_TAG_ANCHOR``, ``DECODER_SOURCE_LENGTH``,
            ``DECODER_SYNDROME_VARIANT``, ``DECODER_SYNDROME_CREG``,
            ``DECODER_SYNDROME_CREG_DECLARED``,
            ``DECODER_SYNDROME_CREG_LENGTH``, and ``DECODER_REF`` at severity
            ``error``, and ``DECODER_UNKNOWN_SLUG`` at severity ``warning``;
            empty when the section is absent or fully sound.
        """
        errors: list[ValidationError] = []
        decoder_config = data.get("decoder_config")
        if not isinstance(decoder_config, dict):
            return errors

        # Function-level to break the validator/decoder_validators import cycle
        # (decoder_validators imports ValidationError from this module).
        from .decoder_validators import _DECODER_VALIDATORS, DecoderConfigValidator

        code = data.get("code", {})
        code_type = code.get("code_type", "") if isinstance(code, dict) else ""
        valid_sources = SYNDROME_SOURCES_BY_CODE_TYPE.get(code_type, frozenset())

        variants = {}
        ops = data.get("operations", {})
        if isinstance(ops, dict):
            sm = ops.get("syndrome_measurement", {})
            if isinstance(sm, dict) and isinstance(sm.get("variants"), dict):
                variants = sm["variants"]

        def _resolve_anchor_value(value: Any) -> Any:
            """Resolve an anchor/override value to concrete values.

            Args:
                value (Any): A whole-value ``{"ref": ...}`` mapping, a list of
                    literals or scalar refs, or a plain literal.

            Returns:
                Any: The resolved value; a whole-value ref yields its
                resolved list, a list resolves element-wise, other values
                pass through.

            Raises:
                ValueError: If a contained reference cannot be resolved, or
                    a whole-value ref resolves to a value that is not a list.
            """
            if isinstance(value, dict) and isinstance(value.get("ref"), str):
                ref_path, resolved = _resolve_ref(value, data)
                # A whole-value ref stands for the whole value list, one entry per syndrome operator or register bit.
                if not isinstance(resolved, list):
                    raise ValueError(
                        f"ref '{ref_path}' resolves to a non-list value; a whole-value "
                        f"reference must resolve to a list.")
                return resolved
            if isinstance(value, list):
                return [_resolve_ref(el, data)[1] for el in value]
            return value

        def _resolved_body(body: dict) -> dict:
            """Build a copy of a decoder body with anchor refs resolved.

            Args:
                body (dict): A decoder config body the structural checks
                    left clean.

            Returns:
                dict: The body with each anchor value resolved to concrete
                values, preserving the syndrome_measurement nesting.
            """
            out: dict = {}
            for tag, anchor_map in body.items():
                # 'parameters' is opaque; non-dict tags pass through untouched.
                if tag == "parameters" or not isinstance(anchor_map, dict):
                    out[tag] = anchor_map
                    continue
                resolved_tag: dict = {}
                for anchor_key, value in anchor_map.items():
                    if anchor_key == "syndrome_measurement" and isinstance(value, dict):
                        resolved_tag[anchor_key] = {
                            variant: {
                                creg: _resolve_anchor_value(cval)
                                for creg, cval in creg_map.items()
                            }
                            for variant, creg_map in value.items()
                            if isinstance(creg_map, dict)
                        }
                    else:
                        resolved_tag[anchor_key] = _resolve_anchor_value(value)
                out[tag] = resolved_tag
            return out

        for slug, body in decoder_config.items():
            if not isinstance(body, dict):
                continue

            if slug not in _DECODER_VALIDATORS:
                errors.append(ValidationError(
                    f"decoder_config.{slug}", rules.DECODER_UNKNOWN_SLUG,
                    f"Decoder slug '{slug}' is not in the reserved decoder set; "
                    f"decoder-specific validation does not run for it.",
                    "warning",
                ))

            # Reserved slugs get no unknown-slug warning, so any finding added
            # by the structural tag loop below is what skips the dispatch.
            slug_error_count = len(errors)

            for tag, anchor_map in body.items():
                # 'parameters' is an opaque decoder-specific blob.
                if tag == "parameters" or not isinstance(anchor_map, dict):
                    continue

                # A tag must carry at least one anchor. An empty body declaring
                # no tags stays valid; only a present-but-empty tag is rejected.
                if len(anchor_map) == 0:
                    errors.append(ValidationError(
                        f"decoder_config.{slug}.{tag}", rules.DECODER_TAG_EMPTY,
                        f"Tag '{tag}' carries no anchors; a tag must declare "
                        f"at least one anchor.",
                        "error",
                    ))
                    continue

                for anchor_key, value in anchor_map.items():
                    if anchor_key == "syndrome_measurement":
                        errors.extend(self._check_decoder_syndrome_override(
                            data, slug, tag, value, variants, _resolve_anchor_value))
                    elif anchor_key in valid_sources:
                        anchor_path = f"decoder_config.{slug}.{tag}.{anchor_key}"
                        try:
                            resolved = _resolve_anchor_value(value)
                        except ValueError as exc:
                            errors.append(ValidationError(
                                anchor_path, rules.DECODER_REF, str(exc), "error"))
                            continue
                        operator_count = _source_operator_count(data, anchor_key)
                        if operator_count is not None and isinstance(resolved, list) \
                                and len(resolved) != operator_count:
                            errors.append(ValidationError(
                                anchor_path, rules.DECODER_SOURCE_LENGTH,
                                f"Anchor '{anchor_key}' resolves to length "
                                f"{len(resolved)} but source has {operator_count} operators.",
                                "error",
                            ))
                    else:
                        errors.append(ValidationError(
                            f"decoder_config.{slug}.{tag}.{anchor_key}",
                            rules.DECODER_TAG_ANCHOR,
                            f"Anchor '{anchor_key}' is not a valid syndrome "
                            f"source for code_type '{code_type}' nor the "
                            f"reserved 'syndrome_measurement' anchor.",
                            "error",
                        ))

            # Dispatch a reserved slug the structural checks left clean to its
            # own decoder-specific validator.
            validator_cls = DecoderConfigValidator.for_slug(slug)
            if validator_cls is not None and len(errors) == slug_error_count:
                errors.extend(validator_cls().validate(
                    _resolved_body(body), data,
                    json_path=f"decoder_config.{slug}"))

        return errors

    def _check_decoder_syndrome_override(
        self, data: dict, slug: str, tag: str, value: Any,
        variants: dict[str, Any], resolve_fn: Callable[[Any], Any],
    ) -> list[ValidationError]:
        """Validate a decoder ``syndrome_measurement`` override.

        Each register the override names must be declared in the variant's
        ``cregs`` (``DECODER_SYNDROME_CREG``) and, if declared, listed in its
        ``syndrome_cregs`` (``DECODER_SYNDROME_CREG_DECLARED``); a register
        failing either gets that one finding, and its value is not checked
        further.

        Args:
            data (dict): The full parsed document.
            slug (str): The decoder slug owning the override.
            tag (str): The tag the override sits under.
            value (Any): The override, a ``{variant: {creg: value}}`` mapping.
            variants (dict[str, Any]): The declared syndrome-measurement variants.
            resolve_fn (Callable[[Any], Any]): Resolves an override value to
                concrete values, raising ``ValueError`` on an unresolvable
                reference.

        Returns:
            list[ValidationError]: The findings for this override.
        """
        errors: list[ValidationError] = []
        if not isinstance(value, dict):
            return errors

        for variant_name, creg_map in value.items():
            var_path = f"decoder_config.{slug}.{tag}.syndrome_measurement.{variant_name}"
            variant = variants.get(variant_name)
            if not isinstance(variant, dict):
                errors.append(ValidationError(
                    var_path, rules.DECODER_SYNDROME_VARIANT,
                    f"Variant '{variant_name}' is not a declared "
                    f"syndrome_measurement variant.",
                    "error",
                ))
                continue
            if not isinstance(creg_map, dict):
                continue

            variant_cregs = variant.get("cregs", {})
            if not isinstance(variant_cregs, dict):
                variant_cregs = {}
            syn_cregs = variant.get("syndrome_cregs")
            syndrome_names = {
                entry.get("name") for entry in (syn_cregs if isinstance(syn_cregs, list) else ())
                if isinstance(entry, dict) and isinstance(entry.get("name"), str)
            }

            for creg, cval in creg_map.items():
                creg_path = f"{var_path}.{creg}"
                creg_entry = variant_cregs.get(creg)
                if not isinstance(creg_entry, dict):
                    errors.append(ValidationError(
                        creg_path, rules.DECODER_SYNDROME_CREG,
                        f"Register '{creg}' is not declared in variant "
                        f"'{variant_name}'.",
                        "error",
                    ))
                    continue
                if creg not in syndrome_names:
                    errors.append(ValidationError(
                        creg_path, rules.DECODER_SYNDROME_CREG_DECLARED,
                        f"Register '{creg}' is not listed in the syndrome_cregs of "
                        f"variant '{variant_name}'; an override addresses only those "
                        f"registers.",
                        "error",
                    ))
                    continue
                try:
                    resolved = resolve_fn(cval)
                except ValueError as exc:
                    errors.append(ValidationError(
                        creg_path, rules.DECODER_REF, str(exc), "error"))
                    continue
                size = creg_entry.get("size")
                if isinstance(size, int) and isinstance(resolved, list) \
                        and len(resolved) != size:
                    errors.append(ValidationError(
                        creg_path, rules.DECODER_SYNDROME_CREG_LENGTH,
                        f"Override for register '{creg}' resolves to length "
                        f"{len(resolved)} but the register has size {size}.",
                        "error",
                    ))

        return errors

    def _check_keyed_default_variants_operation(
        self, data: dict, comp_type: str, comp: dict, key_kind: str,
    ) -> list[ValidationError]:
        """Validate a keyed default/variants operation.

        Checks outer-key alphabet and (for state-keyed operations) length ==
        code.k. Each inner container is then passed to
        ``_check_default_variants_operation`` with a ``base_path_override``
        pointing at ``operations.<comp_type>.<outer_key>``.
        """
        errors: list[ValidationError] = []
        base_path = f"operations.{comp_type}"

        code = data.get("code", {})
        k = code.get("k") if isinstance(code, dict) else None

        for outer_key, inner in comp.items():
            outer_path = f"{base_path}.{outer_key}"

            # Outer-key alphabet check
            if key_kind == "state":
                bad_chars = [c for c in outer_key if c not in STATE_KEY_ALPHABET]
                if bad_chars:
                    errors.append(
                        ValidationError(
                            outer_path,
                            rules.STATE_KEY_VALUE,
                            f"Outer key '{outer_key}' contains characters "
                            f"{sorted(set(bad_chars))} outside the state "
                            f"alphabet {sorted(STATE_KEY_ALPHABET)}.",
                            "error",
                        )
                    )
            elif key_kind == "basis":
                if outer_key not in _BASIS_KEY_ALPHABET:
                    errors.append(
                        ValidationError(
                            outer_path,
                            rules.DEST_BASIS_KEY,
                            f"Outer key '{outer_key}' is not in the basis "
                            f"alphabet {sorted(_BASIS_KEY_ALPHABET)}.",
                            "error",
                        )
                    )

            # Outer-key length check (state-keyed only)
            if key_kind == "state" and isinstance(k, int) and len(outer_key) != k:
                errors.append(
                    ValidationError(
                        outer_path,
                        rules.STATE_KEY_LENGTH,
                        f"Outer key '{outer_key}' has length {len(outer_key)} "
                        f"but code.k = {k}.",
                        "error",
                    )
                )

            if not isinstance(inner, dict):
                continue

            # Delegate the inner {default, variants} container to the flat checker.
            errors.extend(self._check_default_variants_operation(
                data, comp_type, inner, base_path_override=outer_path,
            ))

        return errors

    def _check_default_variants_operation(
        self, data: dict, comp_type: str, comp: dict,
        *, base_path_override: str | None = None,
    ) -> list[ValidationError]:
        """Validate a flat ``{default, variants}`` container.

        ``base_path_override`` lets the keyed-container dispatcher reuse this
        method: when supplied, ValidationError paths read e.g.
        ``operations.state_preparation.0.variants.non_ft`` instead of
        ``operations.state_preparation.variants.non_ft``.
        """
        errors: list[ValidationError] = []
        base_path = base_path_override or f"operations.{comp_type}"

        # COMP_DEFAULT_REF
        default_key = comp.get("default")
        variants = comp.get("variants")
        if isinstance(default_key, str) and isinstance(variants, dict):
            if default_key not in variants:
                errors.append(
                    ValidationError(
                        f"{base_path}.default",
                        rules.COMP_DEFAULT_REF,
                        f"default '{default_key}' does not reference an existing "
                        f"key in variants (available: {list(variants.keys())}).",
                        "error",
                    )
                )

        if not isinstance(variants, dict):
            return errors

        for var_key, variant in variants.items():
            if not isinstance(variant, dict):
                continue
            var_path = f"{base_path}.variants.{var_key}"

            # Register checks
            errors.extend(
                self._check_variant_registers(data, var_path, variant,
                                              is_logical_addressing=False, operands=None)
            )

            # QASM checks
            errors.extend(self._check_variant_qasm(data, var_path, variant))

            # Readout declarations
            errors.extend(
                self._check_readout_declarations(data, var_path, variant, comp_type=comp_type, operands=None)
            )

            # Component-specific checks
            if comp_type == "data_measurement":
                errors.extend(
                    self._check_data_measurement_variant(data, var_path, variant)
                )

            # Data-register binding, shared by the block-wide operations
            if comp_type in _DATA_REGISTER_BOUND_TYPES:
                errors.extend(
                    self._check_data_register_binding(data, var_path, variant)
                )

        return errors

    def _check_logical_addressing_operation(
        self, data: dict, comp_type: str, comp: dict
    ) -> list[ValidationError]:
        """Validate a logical-addressing operation (logical_gates, logical_measurement)."""
        errors: list[ValidationError] = []
        base_path = f"operations.{comp_type}"
        code = data.get("code", {})
        k = code.get("k") if isinstance(code, dict) else None

        for gate_name, groups in comp.items():
            if not isinstance(groups, list):
                continue

            # GATE_ID_ADAPTER_IMPLICIT: the adapter supplies identity itself
            # and never reads a declared "id" gate, so an entry keyed "id"
            # under logical_gates is inert and its implementation discarded.
            if comp_type == "logical_gates" and gate_name == "id":
                errors.append(
                    ValidationError(
                        f"{base_path}.{gate_name}",
                        rules.GATE_ID_ADAPTER_IMPLICIT,
                        "Identity is supplied by the adapter; an 'id' entry "
                        "under logical_gates is not consulted and its "
                        "implementation is discarded.",
                        "warning",
                    )
                )

            # MEAS_OBSERVABLE_FORMAT and MEAS_OBSERVABLE_LENGTH
            # (for logical_measurement only)
            if comp_type == "logical_measurement":
                if not re.match(r"^[IXYZ]+$", gate_name):
                    errors.append(
                        ValidationError(
                            f"{base_path}.{gate_name}",
                            rules.MEAS_OBSERVABLE_FORMAT,
                            f"Observable key '{gate_name}' is not a valid Pauli "
                            f"string (expected ^[IXYZ]+$).",
                            "error",
                        )
                    )

            # GATE_GROUP_SIGNATURE_UNIQUE: two operand groups under the same
            # gate_name / observable must not share the same
            # (block, logical_qubit) tuple list up to renaming of the block
            # labels, as this would make the operand-group lookup ambiguous.
            # The lookup compares only the partition the labels induce, hence
            # the canonicalisation to first-appearance ranks.
            seen_signatures: dict[tuple, int] = {}
            for group_idx, group in enumerate(groups):
                if not isinstance(group, dict):
                    continue
                operands = group.get("operands", [])
                if not isinstance(operands, list):
                    continue
                signature = _canonical_operand_signature(operands)
                if signature is None:
                    continue
                if signature in seen_signatures:
                    prior_idx = seen_signatures[signature]
                    errors.append(
                        ValidationError(
                            f"{base_path}.{gate_name}[{group_idx}]",
                            rules.GATE_GROUP_SIGNATURE_UNIQUE,
                            f"Operand group duplicates the (block, "
                            f"logical_qubit) signature of operand group "
                            f"[{prior_idx}] up to block-label renaming; "
                            f"canonical signature: {list(signature)}. Lookup "
                            f"by operands would be ambiguous.",
                            "error",
                        )
                    )
                else:
                    seen_signatures[signature] = group_idx

            # GATE_GROUP_WILDCARD_TIE: two operand groups a single call can
            # accept with the same specificity leave the wildcard fallback
            # without a most-specific group to select; an error unless a
            # further group of the same shape pins more and may outrank them.
            errors.extend(
                self._check_operand_group_wildcard_ties(
                    groups, path_prefix=f"{base_path}.{gate_name}"
                )
            )

            # GATE_GROUP_WILDCARD_SHADOWED: at one logical qubit a wildcard
            # group and a strictly-more-pinned sibling over the same partition
            # address the one available call, which the sibling always wins,
            # leaving the wildcard group unreachable.
            errors.extend(
                self._check_operand_group_wildcard_shadowing(
                    groups, k, path_prefix=f"{base_path}.{gate_name}"
                )
            )

            for group_idx, group in enumerate(groups):
                if not isinstance(group, dict):
                    continue
                group_path = f"{base_path}.{gate_name}[{group_idx}]"
                operands = group.get("operands", [])

                # MEAS_OBSERVABLE_LENGTH
                if comp_type == "logical_measurement":
                    if (
                        isinstance(operands, list)
                        and re.match(r"^[IXYZ]+$", gate_name)
                        and len(gate_name) != len(operands)
                    ):
                        errors.append(
                            ValidationError(
                                group_path,
                                rules.MEAS_OBSERVABLE_LENGTH,
                                f"Observable key '{gate_name}' has length "
                                f"{len(gate_name)} but operands has "
                                f"{len(operands)} entries.",
                                "error",
                            )
                        )

                # GATE_LOGICAL_QUBIT_RANGE
                if isinstance(operands, list) and isinstance(k, int):
                    for op_idx, op in enumerate(operands):
                        if not isinstance(op, dict):
                            continue
                        lq = op.get("logical_qubit")
                        if lq is not None and _is_plain_int(lq) and lq >= k:
                            errors.append(
                                ValidationError(
                                    f"{group_path}.operands[{op_idx}].logical_qubit",
                                    rules.GATE_LOGICAL_QUBIT_RANGE,
                                    f"logical_qubit {lq} >= code.k = {k}.",
                                    "error",
                                )
                            )

                # OPERAND_WILDCARD_UNSOUND
                errors.extend(
                    self._check_operand_wildcard_soundness(
                        operands, k, path=group_path
                    )
                )

                # COMP_DEFAULT_REF for operand group
                default_key = group.get("default")
                variants = group.get("variants")
                if isinstance(default_key, str) and isinstance(variants, dict):
                    if default_key not in variants:
                        errors.append(
                            ValidationError(
                                f"{group_path}.default",
                                rules.COMP_DEFAULT_REF,
                                f"default '{default_key}' does not reference an "
                                f"existing key in variants "
                                f"(available: {list(variants.keys())}).",
                                "error",
                            )
                        )

                if not isinstance(variants, dict):
                    continue

                for var_key, variant in variants.items():
                    if not isinstance(variant, dict):
                        continue
                    var_path = f"{group_path}.variants.{var_key}"

                    # Register checks
                    errors.extend(
                        self._check_variant_registers(
                            data, var_path, variant,
                            is_logical_addressing=True, operands=operands
                        )
                    )

                    # QASM checks
                    errors.extend(self._check_variant_qasm(data, var_path, variant))

                    # Readout declarations
                    errors.extend(
                        self._check_readout_declarations(
                            data, var_path, variant, comp_type=comp_type, operands=operands
                        )
                    )

                    # logical_measurement: MEAS_RESULT_CREG
                    if comp_type == "logical_measurement":
                        errors.extend(
                            self._check_result_creg_ref(
                                var_path, variant, rules.MEAS_RESULT_CREG
                            )
                        )
                        # RESULT_CREG_PURPOSE: a declared result_creg purpose
                        # must be logical_measurement
                        errors.extend(
                            self._check_result_creg_purpose(
                                var_path, variant, "logical_measurement"
                            )
                        )

        return errors

    def _check_operand_group_wildcard_ties(
        self, groups: list, *, path_prefix: str
    ) -> list[ValidationError]:
        """Check that no two operand groups tie for most specific under the
        wildcard fallback of operand-group lookup.

        The lookup ranks the groups accepting a call by the number of positions
        they pin to a concrete ``logical_qubit``, and rejects the call when the
        highest rank is shared. Two groups can share it when they take the same
        number of operands over the same block partition, pin equally many
        positions, agree at every position both pin, and each leave at least
        one position ``null``. Such a pair is flagged with rule
        ``GATE_GROUP_WILDCARD_TIE`` on the later group.

        Severity splits on whether a third group can outrank the pair. A group
        can only do so when it takes the same block partition, pins strictly
        more positions, and agrees with both members wherever they and it pin,
        since a call the pair ties on carries their pinned qubits and a group
        disagreeing there accepts none of those calls. When no group qualifies,
        nothing the declaration offers can rank above the pair and any call
        reaching them fails the lookup: severity ``error``. When one qualifies,
        the calls the pair would tie on may instead be resolved by it, and the
        pair is reported at severity ``warning``. The warning case is an
        over-approximation in the safe direction: a qualifying group need not
        accept every call the pair ties on, so some genuine ties are reported
        as warnings, but no unreachable tie is reported as an error.

        A pair agreeing at every position with none left ``null`` shares one
        canonical signature, which ``GATE_GROUP_SIGNATURE_UNIQUE`` reports; so
        does a pair agreeing at every position with the same positions
        ``null``. Both are left to that rule.

        A group pinning one ``logical_qubit`` twice on a single block matches no
        call, since a call's operands on one block are distinct logical qubits.
        Such a group is reported with rule ``OPERAND_DUPLICATE_PIN`` and takes
        no further part in the check: it neither ties nor outranks. An operand
        list in which any ``block`` is not a Python ``int`` is not checked
        either.

        A group is otherwise presumed wildcard-sound and within logical-qubit
        range, both enforced at severity ``error`` elsewhere. A pair violating
        either can be reported here as well, on a document already rejected.

        Where a group ties with several earlier ones, every such pair decides
        the severity and one finding is emitted, naming the pair that carries
        it.

        Args:
            groups (list): The operand groups declared under one gate name or
                observable, in declaration order.
            path_prefix (str): JSON path of the operand-group list, used with
                each group's index to build the path of any emitted finding.

        Returns:
            list[ValidationError]: One finding per group tying with an earlier
            one, plus one ``OPERAND_DUPLICATE_PIN`` finding per group pinning a
            logical qubit twice on a single block; empty when neither occurs.
        """
        # (group index, block ranks, logical qubits, pinned count) per group.
        errors: list[ValidationError] = []
        entries: list[tuple[int, tuple[int, ...], tuple[Any, ...], int]] = []
        for group_idx, group in enumerate(groups):
            if not isinstance(group, dict):
                continue
            operands = group.get("operands", [])
            if not isinstance(operands, list):
                continue
            signature = _canonical_operand_signature(operands)
            if signature is None:
                continue
            if _pins_a_logical_qubit_twice_on_one_block(signature):
                # A repeated concrete (block, logical_qubit) pin matches no
                # call; report it and keep it out of tie candidacy.
                errors.append(
                    ValidationError(
                        f"{path_prefix}[{group_idx}]",
                        rules.OPERAND_DUPLICATE_PIN,
                        f"Operand group pins one logical qubit twice on a "
                        f"single block, so no call can select it; canonical "
                        f"signature {list(signature)}.",
                        "error",
                    )
                )
                continue
            blocks = tuple(rank for rank, _ in signature)
            qubits = tuple(logical_qubit for _, logical_qubit in signature)
            pinned = sum(logical_qubit is not None for logical_qubit in qubits)
            entries.append((group_idx, blocks, qubits, pinned))

        for position, (group_idx, blocks, qubits, pinned) in enumerate(entries):
            tying: list[tuple[int, tuple[Any, ...]]] = []
            for prior_idx, prior_blocks, prior_qubits, prior_pinned in entries[:position]:
                # No call reaches both groups unless they take the same operands
                # over the same partition; equal rank sequences imply equal
                # operand counts. Only equal pinned counts can share the top rank.
                if prior_blocks != blocks or prior_pinned != pinned:
                    continue
                # Identical signatures are the duplicate-signature rule's case.
                if prior_qubits == qubits:
                    continue
                # Both groups carry a wildcard: with equal operand and pinned
                # counts, one test settles it for the pair.
                if pinned == len(qubits):
                    continue
                # A position both pin to different indices splits the calls they
                # accept, leaving no call for them to tie on.
                if not _agrees_where_both_pin(prior_qubits, qubits):
                    continue
                tying.append((prior_idx, prior_qubits))
            if not tying:
                continue
            # A group over the same partition pinning more positions ranks above
            # a pair wherever it accepts, so their tie may never decide a
            # lookup. One disagreeing with either member accepts no call that
            # pair ties on and cannot rank above them. Every tying prior is
            # tested: one left unresolved decides the severity for the group,
            # since a lookup reaching that pair fails whatever resolves the rest.
            unresolved_idx: int | None = None
            for prior_idx, prior_qubits in tying:
                if not any(
                    other_blocks == blocks
                    and other_pinned > pinned
                    and _agrees_where_both_pin(other_qubits, qubits)
                    and _agrees_where_both_pin(other_qubits, prior_qubits)
                    for _, other_blocks, other_qubits, other_pinned in entries
                ):
                    unresolved_idx = prior_idx
                    break
            if unresolved_idx is None:
                reported_idx = tying[0][0]
                consequence = (
                    "A further group over the same block partition pins more "
                    "positions and agrees with both, so it may outrank the pair "
                    "and resolve the calls they would tie on; any call it does "
                    "not accept still fails the lookup."
                )
            else:
                reported_idx = unresolved_idx
                consequence = (
                    "Lookup by operands cannot rank these two groups for a call "
                    "both accept."
                )
            errors.append(
                ValidationError(
                    f"{path_prefix}[{group_idx}]",
                    rules.GATE_GROUP_WILDCARD_TIE,
                    f"Operand group is as specific as operand group "
                    f"[{reported_idx}]: same block partition, both pinning "
                    f"{pinned} of {len(qubits)} operands, agreeing wherever "
                    f"both pin, and both carrying a wildcard (null). "
                    f"{consequence}",
                    "warning" if unresolved_idx is None else "error",
                )
            )
        return errors

    def _check_operand_group_wildcard_shadowing(
        self, groups: list, k: int | None, *, path_prefix: str
    ) -> list[ValidationError]:
        """Check that no wildcard operand group is unreachable when the code
        carries a single logical qubit.

        With one logical qubit, every operand group over a block partition
        accepts the one call that names logical qubit 0 on each of its blocks. A
        sibling group over the same partition that pins strictly more of its
        operands, and agrees with the group wherever both pin, always outranks
        it for that call, so the group is selected by no call and its variants
        are unreachable. The outranked group is flagged with rule
        ``GATE_GROUP_WILDCARD_SHADOWED`` at severity ``warning``.

        The check applies only at ``code.k == 1``. With more logical qubits a
        wildcard ranges over calls a strictly-more-pinned sibling does not name,
        so the two address different calls and neither shadows the other. No
        third group can restore an outranked group either: at one logical qubit
        the partition admits a single call, which the more-pinned sibling always
        wins, so the shadowing is unconditional and the severity does not split.

        A group with a malformed operand view, or one pinning a logical qubit
        twice on a single block, takes no part in the check, matching the
        operand-group tie check. A group is otherwise presumed within
        logical-qubit range, enforced at severity ``error`` elsewhere.

        Args:
            groups (list): The operand groups declared under one gate name or
                observable, in declaration order.
            k (int or None): The code's logical-qubit count (``code.k``), or
                ``None`` when it is absent or not an integer.
            path_prefix (str): JSON path of the operand-group list, used with
                each group's index to build the path of any emitted finding.

        Returns:
            list[ValidationError]: One finding per shadowed group; empty when
            the code carries other than one logical qubit or no group is
            shadowed.
        """
        # A wildcard's implicit range collapses onto the concrete pin only when
        # the block holds a single logical qubit, so the shadowing arises at k=1.
        if k != 1:
            return []
        # (group index, block ranks, logical qubits, pinned count) per group.
        entries: list[tuple[int, tuple[int, ...], tuple[Any, ...], int]] = []
        for group_idx, group in enumerate(groups):
            if not isinstance(group, dict):
                continue
            operands = group.get("operands", [])
            if not isinstance(operands, list):
                continue
            signature = _canonical_operand_signature(operands)
            if signature is None:
                continue
            if _pins_a_logical_qubit_twice_on_one_block(signature):
                continue
            blocks = tuple(rank for rank, _ in signature)
            qubits = tuple(logical_qubit for _, logical_qubit in signature)
            pinned = sum(logical_qubit is not None for logical_qubit in qubits)
            entries.append((group_idx, blocks, qubits, pinned))

        errors: list[ValidationError] = []
        for group_idx, blocks, qubits, pinned in entries:
            # A fully pinned group cannot be outpinned, so only a group leaving
            # at least one position wildcard can be shadowed.
            if pinned == len(qubits):
                continue
            if any(
                other_idx != group_idx
                and other_blocks == blocks
                and other_pinned > pinned
                and _agrees_where_both_pin(other_qubits, qubits)
                for other_idx, other_blocks, other_qubits, other_pinned in entries
            ):
                errors.append(
                    ValidationError(
                        f"{path_prefix}[{group_idx}]",
                        rules.GATE_GROUP_WILDCARD_SHADOWED,
                        f"Operand group leaves {len(qubits) - pinned} of "
                        f"{len(qubits)} operands wildcard (null), but the code "
                        f"declares a single logical qubit, so a sibling group "
                        f"over the same block partition pinning more operands "
                        f"always outranks it; no call selects this group.",
                        "warning",
                    )
                )
        return errors

    def _check_operand_wildcard_soundness(
        self, operands: list, k: int | None, *, path: str
    ) -> list[ValidationError]:
        """Check that wildcard (``null``) operands are sound for each code block.

        In a logical-addressing operation an operand's ``logical_qubit`` may be
        ``null``, declaring a wildcard whose within-block logical-qubit identity
        the operand-group matcher discards. Discarding that identity is sound
        only where it cannot change the circuit the operand selects, which holds
        exactly when the operands covering a block form a permutation-invariant
        bijection onto the block's full logical-qubit set.

        For each block touched by *operands*, this requires one of:

        - every operand on that block carries a concrete ``logical_qubit``; or
        - every operand on that block is ``null`` and they number exactly *k*,
          covering the block's full logical-qubit set.

        Any other shape is flagged with rule ``OPERAND_WILDCARD_UNSOUND`` at
        severity ``error``: a block mixing ``null`` with concrete operands, or a
        block whose operands are all ``null`` but do not number exactly *k*.

        An operand list with a malformed entry (a non-dict entry, a ``block``
        that is not a plain integer, or a ``logical_qubit`` that is neither
        ``null`` nor a plain integer) is not checked.

        The validator checks only this structural full-block-coverage condition.
        That the operation is logically invariant under permuting the block's
        operands is a semantic claim the validator cannot verify; it is the
        trusted assertion that using ``null`` carries.

        Args:
            operands (list): The operand-group's operand list. Each entry is
                expected to be a dict with a ``block`` index and a
                ``logical_qubit`` value (an integer or ``null``).
            k (int or None): The code's logical-qubit count (``code.k``), or
                ``None`` when it is absent or not an integer.
            path (str): JSON-path prefix for the operand group, used to build
                the path of any emitted finding.

        Returns:
            list[ValidationError]: One finding per block whose operands are
            neither all-concrete nor a full-block ``null`` coverage; empty when
            all blocks are sound.
        """
        # Without a usable k the full-coverage count test cannot be applied.
        if not isinstance(k, int):
            return []
        if not isinstance(operands, list):
            return []
        # A malformed operand leaves an incomplete per-block view: skip rather
        # than partition over the surviving entries and draw a false finding.
        if not _operands_well_formed(operands):
            return []

        # Partition operand indices by block, counting wildcards per block.
        block_counts: dict[int, int] = {}
        block_wildcards: dict[int, int] = {}
        for op in operands:
            if not isinstance(op, dict):
                continue
            block = op.get("block")
            block_counts[block] = block_counts.get(block, 0) + 1
            if op.get("logical_qubit") is None:
                block_wildcards[block] = block_wildcards.get(block, 0) + 1

        errors: list[ValidationError] = []
        for block, count in block_counts.items():
            wildcards = block_wildcards.get(block, 0)
            if wildcards == 0 or (wildcards == count and count == k):
                continue
            errors.append(
                ValidationError(
                    path,
                    rules.OPERAND_WILDCARD_UNSOUND,
                    f"Block {block} has {wildcards} wildcard (null) of "
                    f"{count} operands: each block must be all-concrete or "
                    f"all-null covering its full logical-qubit set "
                    f"(count == code.k = {k}).",
                    "error",
                )
            )
        return errors

    # Register declaration checks within a variant

    def _check_variant_registers(
        self,
        data: dict,
        var_path: str,
        variant: dict,
        *,
        is_logical_addressing: bool,
        operands: list | None,
    ) -> list[ValidationError]:
        """Check register declarations within a single variant."""
        errors: list[ValidationError] = []
        # Collect block indices from operands to later verify block_index consistency
        operand_blocks: set[int] = set()
        # A malformed operand leaves an incomplete view: a block_index can look
        # unmatched against the partial set left behind, so track completeness
        # and skip the consistency check when the view is incomplete.
        operand_blocks_complete = (
            isinstance(operands, list) and _operands_well_formed(operands)
        )
        if isinstance(operands, list):
            for op in operands:
                if isinstance(op, dict) and _is_plain_int(op.get("block")):
                    operand_blocks.add(op.get("block"))

        all_variant_names: list[tuple[str, str]] = []  # (name, location)

        # The register the variant designates as its result register, exempt
        # from the readout-purpose reservation. Absent for kinds without one.
        result_creg_name = variant.get("result_creg")

        for reg_type in ("qregs", "cregs"):
            regs = variant.get(reg_type)
            if not isinstance(regs, dict):
                continue

            for reg_name, reg_entry in regs.items():
                if not isinstance(reg_entry, dict):
                    continue
                reg_path = f"{var_path}.{reg_type}.{reg_name}"
                scope = reg_entry.get("scope", "")

                # Inherited register (scope global/block): verify it exists in the template
                if scope in ("global", "block"):
                    ref = reg_entry.get("ref")
                    if isinstance(ref, str):
                        template_flavor = self._resolve_template_register_flavor(
                            data, scope, ref
                        )
                        if template_flavor is None:
                            errors.append(
                                ValidationError(
                                    reg_path,
                                    rules.REG_INHERITED_REF,
                                    f"ref '{ref}' not found in register_template "
                                    f"at scope '{scope}'.",
                                    "error",
                                )
                            )
                        else:
                            # REG_INHERITED_REF_FLAVOR: a ref's flavor must match
                            # the declaring variant-body register (qregs ->
                            # quantum, cregs -> classical). Only fired when the
                            # ref exists, so a missing ref is reported once above.
                            decl_flavor = (
                                "quantum" if reg_type == "qregs" else "classical"
                            )
                            if template_flavor != decl_flavor:
                                errors.append(
                                    ValidationError(
                                        reg_path,
                                        rules.REG_INHERITED_REF_FLAVOR,
                                        f"ref '{ref}' resolves to a "
                                        f"{template_flavor} template register but "
                                        f"is declared under '{reg_type}' "
                                        f"({decl_flavor}).",
                                        "error",
                                    )
                                )
                        # Track the name for uniqueness
                        all_variant_names.append((reg_name, reg_path))

                    # REG_INHERITED_PURPOSE_OVERRIDE: inherited registers must
                    # not override the template's purpose annotation.
                    if isinstance(ref, str) and "purpose" in reg_entry:
                        errors.append(
                            ValidationError(
                                reg_path,
                                rules.REG_INHERITED_PURPOSE_OVERRIDE,
                                f"Inherited register (scope '{scope}') must not "
                                f"override the template's purpose annotation.",
                                "error",
                            )
                        )

                    # Logical-addressing variants must explicitly state which block they operate on
                    if scope == "block" and is_logical_addressing:
                        if "block_index" not in reg_entry:
                            errors.append(
                                ValidationError(
                                    reg_path,
                                    rules.REG_BLOCK_INDEX_GATE_MAP,
                                    "scope 'block' register in a logical-addressing "
                                    "operation must have a block_index field.",
                                    "error",
                                )
                            )

                    if scope == "block" and "block_index" in reg_entry:
                        bi = reg_entry["block_index"]
                        if (
                            _is_plain_int(bi)
                            and operand_blocks_complete
                            and operand_blocks
                            and bi not in operand_blocks
                        ):
                            errors.append(
                                ValidationError(
                                    reg_path,
                                    rules.GATE_BLOCK_INDEX_CONSISTENCY,
                                    f"block_index {bi} does not match any "
                                    f"operand block value "
                                    f"(operand blocks: {sorted(operand_blocks)}).",
                                    "error",
                                )
                            )

                    # Single-block operations bind their block from operand qubits,
                    # so a block_index has no addressee and is rejected.
                    if (
                        scope == "block"
                        and not is_logical_addressing
                        and reg_entry.get("block_index") is not None
                    ):
                        errors.append(
                            ValidationError(
                                reg_path,
                                rules.REG_BLOCK_INDEX_NOT_MULTIBLOCK,
                                "scope 'block' register in a single-block operation "
                                "must not carry a block_index; only multi-block "
                                "operations address blocks by index.",
                                "error",
                            )
                        )

                    # A global register is not per-block, so a block_index has no
                    # addressee in any operation kind and is rejected.
                    if scope == "global" and reg_entry.get("block_index") is not None:
                        errors.append(
                            ValidationError(
                                reg_path,
                                rules.REG_BLOCK_INDEX_NOT_MULTIBLOCK,
                                "a global-scoped register is not per-block; "
                                "block_index is only for block-scoped registers of "
                                "multi-block operations.",
                                "error",
                            )
                        )

                elif scope in ("scratch", "output"):
                    # REG_DYNAMIC_SYNDROME_SCOPE: syndrome outcome bits are read
                    # after the operation returns, which only an output register
                    # survives to carry.
                    if (reg_type == "cregs" and scope == "scratch"
                            and reg_entry.get("purpose") == "syndrome"):
                        errors.append(
                            ValidationError(
                                reg_path,
                                rules.REG_DYNAMIC_SYNDROME_SCOPE,
                                f"classical register '{reg_name}' has purpose "
                                f"'syndrome' with scope 'scratch' but must be "
                                f"'output'.",
                                "error",
                            )
                        )
                    # REG_DYNAMIC_TRANSVERSAL_READOUT_SCOPE: the bits of a check
                    # readout are read after the operation returns, as syndrome bits are.
                    if (reg_type == "cregs" and scope == "scratch"
                            and reg_entry.get("purpose") == "transversal_readout"):
                        errors.append(
                            ValidationError(
                                reg_path,
                                rules.REG_DYNAMIC_TRANSVERSAL_READOUT_SCOPE,
                                f"classical register '{reg_name}' has purpose "
                                f"'transversal_readout' with scope 'scratch' but "
                                f"must be 'output'.",
                                "error",
                            )
                        )
                    # REG_READOUT_PURPOSE_RESERVED: the logical-readout purposes
                    # are reserved to the variant's result register; the
                    # exemption is purpose-blind, leaving a mismatched
                    # result-register purpose to RESULT_CREG_PURPOSE.
                    if (reg_entry.get("purpose") in _READOUT_REGISTER_PURPOSES
                            and reg_name != result_creg_name):
                        errors.append(
                            ValidationError(
                                reg_path,
                                rules.REG_READOUT_PURPOSE_RESERVED,
                                f"register '{reg_name}' has purpose "
                                f"'{reg_entry.get('purpose')}', reserved for the "
                                f"register carrying the logical readout.",
                                "error",
                            )
                        )
                    # Dynamic (scratch/output) registers: track for uniqueness
                    all_variant_names.append((reg_name, reg_path))
                else:
                    # Unknown scope: already caught by schema; track for uniqueness
                    all_variant_names.append((reg_name, reg_path))

        # REG_DYNAMIC_NAME_UNIQUE: no duplicate names within a variant
        seen_names: dict[str, str] = {}
        for name, location in all_variant_names:
            if name in seen_names:
                errors.append(
                    ValidationError(
                        location,
                        rules.REG_DYNAMIC_NAME_UNIQUE,
                        f"Register name '{name}' collides with another "
                        f"register at '{seen_names[name]}' within the same variant.",
                        "error",
                    )
                )
            else:
                seen_names[name] = location

        return errors

    def _check_data_register_binding(
        self, data: dict, var_path: str, variant: dict
    ) -> list[ValidationError]:
        """Check that a variant inherits the code block's reserved data register.

        A variant carrying an inherited quantum register whose ``ref`` does
        not resolve is left to ``REG_INHERITED_REF``, which reports that ref.
        """
        qregs = variant.get("qregs")
        entries = qregs.values() if isinstance(qregs, dict) else ()
        for reg_entry in entries:
            if not isinstance(reg_entry, dict):
                continue
            scope = reg_entry.get("scope")
            ref = reg_entry.get("ref")
            if scope not in ("global", "block") or not isinstance(ref, str):
                continue
            if scope == "block" and ref == RESERVED_DATA_QREG_KEY:
                return []
            if self._resolve_template_register_flavor(data, scope, ref) is None:
                return []

        return [
            ValidationError(
                var_path,
                rules.REG_DATA_QREG_BINDING,
                f"Variant declares no quantum register inheriting the code "
                f"block's '{RESERVED_DATA_QREG_KEY}' register.",
                "error",
            )
        ]

    # QASM checks

    def _check_variant_qasm(
        self, data: dict, var_path: str, variant: dict
    ) -> list[ValidationError]:
        """QASM_PARSABILITY, QASM_BOUNDARY_BARRIER, QASM_CONDITION_PROFILE,
        QASM_LOOSE_BIT, QASM_REGISTER_SIZE, QASM_REGISTER_NAME_UNDECLARED,
        QASM_REGISTER_NAME_UNUSED, QASM_HELPER_RESET, and READOUT_BITS_MEASURED
        checks."""
        errors: list[ValidationError] = []
        qasm_value = variant.get("qasm")

        if not isinstance(qasm_value, str):
            return errors

        circuit: QuantumCircuit | None = None
        parse_failure: Exception | None = None
        if _HAS_QASM3:
            try:
                circuit = _qasm3.loads(qasm_value)
            except Exception as e:
                parse_failure = e

        # QASM_BOUNDARY_BARRIER: the parse reads the fragment's ends through control flow;
        # the text scan stands in where no parse is available.
        barrier_hits = ([position.value for position in find_boundary_barriers(circuit)]
                        if circuit is not None else _qasm_boundary_barrier_hits(qasm_value))
        for position in barrier_hits:
            errors.append(
                ValidationError(
                    f"{var_path}.qasm",
                    rules.QASM_BOUNDARY_BARRIER,
                    f"QASM fragment {position} with a `barrier` statement; "
                    "inter-fragment synchronisation is the consumer's "
                    "responsibility.",
                    "error",
                )
            )

        if not _HAS_QASM3:
            # QASM_CONDITION_PROFILE is decided on the parsed circuit, so an
            # absent importer leaves it undecided rather than in profile.
            errors.append(
                ValidationError(
                    f"{var_path}.qasm",
                    rules.QASM_CONDITION_PROFILE,
                    "QASM fragment was not checked against the supported "
                    "conditional control-flow profile: the QASM importer is "
                    "absent.",
                    "warning",
                )
            )
            return errors

        if circuit is None:
            errors.append(
                ValidationError(
                    f"{var_path}.qasm",
                    rules.QASM_PARSABILITY,
                    f"QASM fragment failed to parse: {parse_failure}",
                    "error",
                )
            )
            return errors

        # QASM_CONDITION_PROFILE: one finding per construct outside the supported
        # conditional control flow, wherever it sits in the block nesting.
        for profile_finding in find_condition_profile_violations(circuit):
            errors.append(
                ValidationError(
                    f"{var_path}.qasm",
                    rules.QASM_CONDITION_PROFILE,
                    f"QASM fragment carries {profile_finding.describe()} of the fragment, "
                    "outside the supported conditional control-flow profile.",
                    "error",
                )
            )

        # QASM_LOOSE_BIT: a bit in no register cannot be bound by the
        # register-keyed qregs/cregs map, so a consumer compiling through
        # that map cannot bind it. At most two findings (qubit then clbit);
        # loose bits have no names.
        if any(not circuit.find_bit(q).registers for q in circuit.qubits):
            errors.append(
                ValidationError(
                    f"{var_path}.qasm",
                    rules.QASM_LOOSE_BIT,
                    "QASM fragment declares a loose qubit not in any register; "
                    "declare it in array form, e.g. 'qubit[1] q;', so it binds "
                    "to a variant register.",
                    "error",
                )
            )
        if any(not circuit.find_bit(c).registers for c in circuit.clbits):
            errors.append(
                ValidationError(
                    f"{var_path}.qasm",
                    rules.QASM_LOOSE_BIT,
                    "QASM fragment declares a loose bit not in any register; "
                    "declare it in array form, e.g. 'bit[1] c;', so it binds "
                    "to a variant register.",
                    "error",
                )
            )

        # QASM_REGISTER_SIZE: compare parsed register sizes to declared sizes
        # Build a map of declared register names -> expected sizes
        declared_sizes: dict[str, int] = {}

        for reg_type in ("qregs", "cregs"):
            regs = variant.get(reg_type)
            if not isinstance(regs, dict):
                continue
            for reg_name, reg_entry in regs.items():
                if not isinstance(reg_entry, dict):
                    continue
                size = self._resolve_register_size(data, reg_entry)
                if size is not None:
                    declared_sizes[reg_name] = size

        # Check quantum registers
        for qreg in circuit.qregs:
            name = _strip_qasm_escape(qreg.name)
            if name in declared_sizes:
                if qreg.size != declared_sizes[name]:
                    errors.append(
                        ValidationError(
                            f"{var_path}.qasm",
                            rules.QASM_REGISTER_SIZE,
                            f"QASM declares qubit register '{name}' with size "
                            f"{qreg.size} but variant declares size "
                            f"{declared_sizes[name]}.",
                            "error",
                        )
                    )

        # Check classical registers
        for creg in circuit.cregs:
            name = _strip_qasm_escape(creg.name)
            if name in declared_sizes:
                if creg.size != declared_sizes[name]:
                    errors.append(
                        ValidationError(
                            f"{var_path}.qasm",
                            rules.QASM_REGISTER_SIZE,
                            f"QASM declares classical register '{name}' with "
                            f"size {creg.size} but variant declares size "
                            f"{declared_sizes[name]}.",
                            "error",
                        )
                    )

        # QASM_REGISTER_NAME_UNDECLARED / _UNUSED: variant.qregs ∪ variant.cregs
        # and QASM-declared registers form identical sets. Sorted iteration so
        # emission is deterministic across Python hash-seed values.
        declared_names: set[str] = set()
        for reg_type in ("qregs", "cregs"):
            regs = variant.get(reg_type)
            if isinstance(regs, dict):
                declared_names.update(regs.keys())
        qasm_names = {
            _strip_qasm_escape(r.name)
            for r in (*circuit.qregs, *circuit.cregs)
        }

        for name in sorted(qasm_names - declared_names):
            errors.append(
                ValidationError(
                    f"{var_path}.qasm",
                    rules.QASM_REGISTER_NAME_UNDECLARED,
                    f"QASM declares register '{name}' which is not in the "
                    f"variant's qregs/cregs.",
                    "error",
                )
            )
        for name in sorted(declared_names - qasm_names):
            errors.append(
                ValidationError(
                    f"{var_path}.qasm",
                    rules.QASM_REGISTER_NAME_UNUSED,
                    f"Variant declares register '{name}' which is not "
                    f"referenced in the QASM fragment.",
                    "error",
                )
            )

        errors.extend(self._check_helper_resets(circuit, var_path, variant))
        errors.extend(self._check_readout_bits_measured(circuit, var_path, variant))

        return errors

    def _check_helper_resets(
        self, circuit: QuantumCircuit, var_path: str, variant: dict
    ) -> list[ValidationError]:
        """Validate that the fragment resets the quantum registers the variant creates before using them.

        A quantum register the variant declares with scope ``"scratch"`` or
        ``"output"`` is covered; each of its qubits the fragment touches must
        be first touched, barriers aside, by a reset outside every control-flow
        block. One finding per offending register, at the variant's ``qasm``,
        in the order of the fragment's register declarations.

        Args:
            circuit (QuantumCircuit): The parsed fragment.
            var_path (str): The variant's path, prefixing every finding's path.
            variant (dict): The variant body.

        Returns:
            list[ValidationError]: One ``QASM_HELPER_RESET`` finding per
            offending register.
        """
        qregs = variant.get("qregs")
        if not isinstance(qregs, dict):
            return []
        covered_names = {
            name for name, entry in qregs.items()
            if isinstance(entry, dict) and entry.get("scope") in ("scratch", "output")
        }
        covered = [qreg for qreg in circuit.qregs if _strip_qasm_escape(qreg.name) in covered_names]
        return [
            ValidationError(
                f"{var_path}.qasm",
                rules.QASM_HELPER_RESET,
                f"QASM fragment uses qubits {finding.qubit_indices} of register "
                f"'{_strip_qasm_escape(finding.register.name)}' without resetting them first: "
                "each qubit of a scratch or output quantum register the fragment touches "
                "must be first touched, barriers aside, by a reset outside any if statement.",
                "error",
            )
            for finding in find_unreset_qubits(circuit, covered)
        ]

    def _check_readout_bits_measured(
        self, circuit: QuantumCircuit, var_path: str, variant: dict
    ) -> list[ValidationError]:
        """Validate that a measurement of the fragment writes every bit of each declared readout register.

        Measurements inside ``if`` statements count. Each entry of
        ``syndrome_cregs`` or ``transversal_readout_cregs`` naming a register
        with an unwritten bit is reported at its ``name``, the
        ``syndrome_cregs`` entries first, each field in list order. An entry
        whose name resolves to no classical register of the fragment, and a
        field or entry of the wrong shape, yield none.

        Args:
            circuit (QuantumCircuit): The parsed fragment.
            var_path (str): The variant's path, prefixing every finding's path.
            variant (dict): The variant body.

        Returns:
            list[ValidationError]: One ``READOUT_BITS_MEASURED`` finding per
            offending entry.
        """
        cregs = {_strip_qasm_escape(creg.name): creg for creg in circuit.cregs}
        unmeasured = {
            finding.register.name: finding
            for finding in find_unmeasured_bits(circuit, list(cregs.values()))
        }
        errors: list[ValidationError] = []
        for field in ("syndrome_cregs", "transversal_readout_cregs"):
            entries = variant.get(field)
            for idx, entry in enumerate(entries if isinstance(entries, list) else ()):
                if not isinstance(entry, dict):
                    continue
                name = entry.get("name")
                creg = cregs.get(name) if isinstance(name, str) else None
                if creg is None or creg.name not in unmeasured:
                    continue
                errors.append(
                    ValidationError(
                        f"{var_path}.{field}[{idx}].name",
                        rules.READOUT_BITS_MEASURED,
                        f"No measurement in the QASM fragment writes bits "
                        f"{unmeasured[creg.name].bit_indices} of readout register '{name}'; "
                        "every bit of a declared readout register must be measured.",
                        "error",
                    )
                )
        return errors

    def _resolve_register_size(self, data: dict, reg_entry: dict) -> int | None:
        """Resolve the expected size of a register from its declaration.

        For inherited registers (scope global/block), looks up the template.
        For dynamic registers (scope scratch/output), uses the declared size.
        """
        scope = reg_entry.get("scope", "")
        if scope in ("global", "block"):
            ref = reg_entry.get("ref")
            if isinstance(ref, str):
                return self._resolve_template_register_size(data, scope, ref)
            return None
        elif scope in ("scratch", "output"):
            size = reg_entry.get("size")
            return size if isinstance(size, int) else None
        return None

    # Readout declaration checks

    def _check_readout_declarations(
        self, data: dict, var_path: str, variant: dict, *, comp_type: str, operands: object
    ) -> list[ValidationError]:
        """Validate the entries of a variant's ``syndrome_cregs`` and ``transversal_readout_cregs``.

        Every entry of either field must name an ``"output"``-scoped creg of
        the variant and carry a source valid for the code type. A register is
        named in at most one ``syndrome_cregs`` entry, and in at most one of
        the two fields; several ``transversal_readout_cregs`` entries may name
        one register, provided they declare no check of a source twice (an
        absent ``indices`` naming every row) and agree on ``block_index``
        (compared between two present values) and ``qubits`` (an absent one
        agreeing with ``0`` to the register's size minus one). Each entry
        that conflicts with an earlier one is reported once per rule, at its
        ``name``, the message naming the first earlier entry it conflicts
        with, the ``syndrome_cregs`` entries counting as earlier than the
        ``transversal_readout_cregs`` entries. A register named in
        ``syndrome_cregs`` does not carry the purpose
        ``"transversal_readout"``, and one named in
        ``transversal_readout_cregs`` not ``"syndrome"``. A
        ``data_measurement`` variant's ``result_creg`` is named by no
        ``syndrome_cregs`` entry, and a ``logical_measurement`` variant's by
        no entry of either field. Each entry naming such a register is
        reported at its ``name``. A
        ``syndrome_cregs`` register is sized to its source's row count, or to
        ``len(indices)``, and its indices lie below that row count. A
        ``transversal_readout_cregs`` register is sized to ``len(qubits)``, or
        to ``code.n``; its ``qubits`` are distinct and lie in
        ``0 .. code.n - 1``, its ``indices`` are strictly increasing and lie
        below the source's row count, and the support of every declared row
        lies within the qubits it reads. The checks against a source's rows
        run only for a source valid for the code type whose field the code
        carries in a readable form, and the size checks only for an entry
        naming a declared creg. Every entry of either field
        must carry a ``block_index`` matching one of the operand group's
        ``block`` labels on a ``logical_gates`` or ``logical_measurement``
        variant and none on every other kind, and must carry a ``frame`` on
        a ``reset`` variant. Findings follow the ``syndrome_cregs`` entries,
        then the ``transversal_readout_cregs`` entries, each in list order,
        an entry's purpose and ``result_creg`` findings after its other
        ``name`` findings, and its ``block_index`` and ``frame`` findings
        after its other findings; a field that is absent or not a list
        yields none.

        Args:
            data (dict): The whole document.
            var_path (str): The variant's path, prefixing every finding's path.
            variant (dict): The variant body.
            comp_type (str): The operation kind the variant belongs to.
            operands (object): The raw ``operands`` value of the variant's
                operand group, ``None`` for a kind without operand groups; a
                value that is not a list of well-formed operands, or an
                empty list, skips the ``block_index`` comparison with the
                operand blocks.

        Returns:
            list[ValidationError]: The findings, in the order above.
        """
        errors: list[ValidationError] = []
        code = data.get("code", {})
        code_type = code.get("code_type", "") if isinstance(code, dict) else ""
        valid_sources = SYNDROME_SOURCES_BY_CODE_TYPE.get(code_type, frozenset())
        n = code.get("n") if isinstance(code, dict) else None

        variant_cregs = variant.get("cregs", {})
        if not isinstance(variant_cregs, dict):
            variant_cregs = {}
        result_creg_name = variant.get("result_creg")

        # Register name -> path of the first syndrome_cregs entry naming it.
        syndrome_entry_paths: dict[str, str] = {}
        # Register name -> (path, body) of each transversal_readout_cregs entry naming it so far.
        transversal_entries: dict[str, list[tuple[str, dict]]] = {}

        # A malformed operand leaves an incomplete view of the block labels,
        # against which a block_index can look unmatched, so the comparison is skipped.
        operand_blocks: set[int] = (
            {op["block"] for op in operands}
            if isinstance(operands, list) and _operands_well_formed(operands) else set()
        )

        syn_cregs = variant.get("syndrome_cregs")
        for idx, entry in enumerate(syn_cregs if isinstance(syn_cregs, list) else ()):
            if not isinstance(entry, dict):
                continue
            entry_path = f"{var_path}.syndrome_cregs[{idx}]"
            name = entry.get("name")
            source = entry.get("source")
            indices = entry.get("indices")

            name_message = _readout_name_message("syndrome_cregs", name, variant_cregs)
            if name_message is not None:
                errors.append(ValidationError(f"{entry_path}.name", rules.SYN_CREG_NAME, name_message, "error"))

            if isinstance(name, str):
                if name in syndrome_entry_paths:
                    errors.append(
                        ValidationError(
                            f"{entry_path}.name",
                            rules.SYN_CREG_UNIQUE,
                            f"syndrome_cregs name '{name}' is already declared by the "
                            f"entry at '{syndrome_entry_paths[name]}'; a register is named "
                            "in at most one syndrome_cregs entry.",
                            "error",
                        )
                    )
                else:
                    syndrome_entry_paths[name] = entry_path

            if _readout_creg_purpose(name, variant_cregs) == "transversal_readout":
                errors.append(
                    ValidationError(
                        f"{entry_path}.name",
                        rules.READOUT_PURPOSE_CROSSED,
                        f"syndrome_cregs name '{name}' carries purpose 'transversal_readout'; "
                        "a register in syndrome_cregs does not carry that purpose.",
                        "error",
                    )
                )
            if isinstance(name, str) and name == result_creg_name and comp_type in _RESULT_CREG_PLACEMENT:
                errors.append(
                    ValidationError(
                        f"{entry_path}.name",
                        rules.READOUT_RESULT_CREG,
                        f"syndrome_cregs name '{name}' is the variant's result_creg; "
                        f"{_RESULT_CREG_PLACEMENT[comp_type]}",
                        "error",
                    )
                )

            source_message = _readout_source_message(source, code_type, valid_sources)
            if source_message is not None:
                errors.append(ValidationError(f"{entry_path}.source", rules.SYN_CREG_SOURCE, source_message, "error"))

            if isinstance(source, str) and source in valid_sources:
                # Cross-check register size against the source's operator count,
                # optionally using an index subset
                source_operator_count = _source_operator_count(data, source)
                if source_operator_count is not None and isinstance(name, str):
                    creg_entry = variant_cregs.get(name)
                    creg_size = (
                        creg_entry.get("size")
                        if isinstance(creg_entry, dict) else None
                    )

                    if isinstance(indices, list):
                        # SYN_REG_SIZE with indices
                        if isinstance(creg_size, int) and creg_size != len(indices):
                            errors.append(
                                ValidationError(
                                    f"{entry_path}",
                                    rules.SYN_REG_SIZE,
                                    f"Register '{name}' has size {creg_size} "
                                    f"but indices has {len(indices)} entries.",
                                    "error",
                                )
                            )
                        # SYN_INDICES_RANGE
                        for i, ix in enumerate(indices):
                            if isinstance(ix, int) and ix >= source_operator_count:
                                errors.append(
                                    ValidationError(
                                        f"{entry_path}.indices[{i}]",
                                        rules.SYN_INDICES_RANGE,
                                        f"Index {ix} >= source '{source}' "
                                        f"operator count {source_operator_count}.",
                                        "error",
                                    )
                                )
                    else:
                        # SYN_REG_SIZE without indices
                        if isinstance(creg_size, int) and creg_size != source_operator_count:
                            errors.append(
                                ValidationError(
                                    f"{entry_path}",
                                    rules.SYN_REG_SIZE,
                                    f"Register '{name}' has size {creg_size} "
                                    f"but source '{source}' has "
                                    f"{source_operator_count} operators.",
                                    "error",
                                )
                            )

            errors.extend(_readout_kind_key_findings("syndrome_cregs", entry_path, entry, comp_type, operand_blocks))

        tro_cregs = variant.get("transversal_readout_cregs")
        for idx, entry in enumerate(tro_cregs if isinstance(tro_cregs, list) else ()):
            if not isinstance(entry, dict):
                continue
            entry_path = f"{var_path}.transversal_readout_cregs[{idx}]"
            name = entry.get("name")

            name_message = _readout_name_message("transversal_readout_cregs", name, variant_cregs)
            if name_message is not None:
                errors.append(ValidationError(f"{entry_path}.name", rules.TRO_CREG_NAME, name_message, "error"))

            if isinstance(name, str) and name in syndrome_entry_paths:
                errors.append(
                    ValidationError(
                        f"{entry_path}.name",
                        rules.READOUT_ONE_FIELD,
                        f"transversal_readout_cregs name '{name}' is also declared in "
                        f"syndrome_cregs by the entry at '{syndrome_entry_paths[name]}'; "
                        "a register appears in at most one of the two fields.",
                        "error",
                    )
                )

            creg_entry = variant_cregs.get(name) if isinstance(name, str) else None
            if isinstance(name, str):
                earlier_entries = transversal_entries.setdefault(name, [])
                creg_size = creg_entry.get("size") if isinstance(creg_entry, dict) else None
                repeated_path = next(
                    (path for path, earlier in earlier_entries if _transversal_readouts_repeat_a_check(earlier, entry)),
                    None,
                )
                if repeated_path is not None:
                    errors.append(
                        ValidationError(
                            f"{entry_path}.name",
                            rules.TRO_CHECK_UNIQUE,
                            f"transversal_readout_cregs entry for '{name}' declares a check of "
                            f"source '{entry.get('source')}' that the entry at '{repeated_path}' "
                            "also declares; a register declares each check of a source once.",
                            "error",
                        )
                    )
                disagreeing_path = next(
                    (path for path, earlier in earlier_entries
                     if _transversal_readouts_disagree(earlier, entry, creg_size)),
                    None,
                )
                if disagreeing_path is not None:
                    errors.append(
                        ValidationError(
                            f"{entry_path}.name",
                            rules.TRO_SHARED_REGISTER,
                            f"transversal_readout_cregs entry for '{name}' differs from the entry at "
                            f"'{disagreeing_path}' in block_index or qubits; entries naming one "
                            "register agree on both.",
                            "error",
                        )
                    )
                earlier_entries.append((entry_path, entry))

            if _readout_creg_purpose(name, variant_cregs) == "syndrome":
                errors.append(
                    ValidationError(
                        f"{entry_path}.name",
                        rules.READOUT_PURPOSE_CROSSED,
                        f"transversal_readout_cregs name '{name}' carries purpose 'syndrome'; "
                        "a register in transversal_readout_cregs does not carry that purpose.",
                        "error",
                    )
                )
            if isinstance(name, str) and name == result_creg_name and comp_type == "logical_measurement":
                errors.append(
                    ValidationError(
                        f"{entry_path}.name",
                        rules.READOUT_RESULT_CREG,
                        f"transversal_readout_cregs name '{name}' is the variant's result_creg; "
                        f"{_RESULT_CREG_PLACEMENT[comp_type]}",
                        "error",
                    )
                )

            source = entry.get("source")
            source_message = _readout_source_message(source, code_type, valid_sources)
            if source_message is not None:
                errors.append(ValidationError(f"{entry_path}.source", rules.TRO_CREG_SOURCE, source_message, "error"))

            valid_source = isinstance(source, str) and source in valid_sources
            errors.extend(
                _transversal_readout_shape_findings(
                    entry_path, entry,
                    creg_size=creg_entry.get("size") if isinstance(creg_entry, dict) else None,
                    n=n,
                    row_count=_source_operator_count(data, source) if valid_source else None,
                    supports=_source_row_supports(data, source) if valid_source else None,
                )
            )

            errors.extend(
                _readout_kind_key_findings("transversal_readout_cregs", entry_path, entry, comp_type, operand_blocks)
            )

        return errors

    # Data measurement checks

    def _check_data_measurement_variant(
        self, data: dict, var_path: str, variant: dict
    ) -> list[ValidationError]:
        errors: list[ValidationError] = []
        code = data.get("code", {})
        n = code.get("n") if isinstance(code, dict) else None

        # DEST_RESULT_CREG: result_creg must reference output-scope creg
        errors.extend(
            self._check_result_creg_ref(var_path, variant, rules.DEST_RESULT_CREG)
        )

        # RESULT_CREG_PURPOSE: a declared result_creg purpose must be logical_data
        errors.extend(
            self._check_result_creg_purpose(var_path, variant, "logical_data")
        )

        # DEST_RESULT_SIZE: result_creg size must == code.n
        result_creg_name = variant.get("result_creg")
        if isinstance(result_creg_name, str) and isinstance(n, int):
            variant_cregs = variant.get("cregs", {})
            if isinstance(variant_cregs, dict):
                creg_entry = variant_cregs.get(result_creg_name)
                if isinstance(creg_entry, dict):
                    creg_size = creg_entry.get("size")
                    if isinstance(creg_size, int) and creg_size != n:
                        errors.append(
                            ValidationError(
                                f"{var_path}.result_creg",
                                rules.DEST_RESULT_SIZE,
                                f"result_creg '{result_creg_name}' has size "
                                f"{creg_size} but code.n = {n}.",
                                "error",
                            )
                        )

        return errors

    # result_creg reference and purpose checks (shared by data_meas & logical_meas)

    def _check_result_creg_ref(
        self, var_path: str, variant: dict, rule_id: str
    ) -> list[ValidationError]:
        """Check that result_creg references an output-scope creg in the variant."""
        errors: list[ValidationError] = []
        result_creg_name = variant.get("result_creg")
        if not isinstance(result_creg_name, str):
            return errors

        variant_cregs = variant.get("cregs", {})
        if not isinstance(variant_cregs, dict):
            variant_cregs = {}

        creg_entry = variant_cregs.get(result_creg_name)
        if not isinstance(creg_entry, dict):
            errors.append(
                ValidationError(
                    f"{var_path}.result_creg",
                    rule_id,
                    f"result_creg '{result_creg_name}' not found in variant's cregs.",
                    "error",
                )
            )
        elif creg_entry.get("scope") != "output":
            errors.append(
                ValidationError(
                    f"{var_path}.result_creg",
                    rule_id,
                    f"result_creg '{result_creg_name}' has scope "
                    f"'{creg_entry.get('scope')}' but must be 'output'.",
                    "error",
                )
            )
        return errors

    def _check_result_creg_purpose(
            self, var_path: str, variant: dict,
            expected_purpose: str) -> list[ValidationError]:
        """Check that a declared result_creg purpose matches its role.

        A measurement variant's result_creg may annotate its cregs entry with a
        purpose. When present, that purpose must be the role-correct one for the
        operation. An absent purpose is allowed and defaults to the role later.

        Args:
            var_path (str): JSON path to the variant being checked.
            variant (dict): The variant mapping carrying ``result_creg`` and
                ``cregs``.
            expected_purpose (str): The purpose the result_creg must carry if it
                declares one.

        Returns:
            list[ValidationError]: One ``RESULT_CREG_PURPOSE`` error if the
            declared purpose disagrees with ``expected_purpose``, else empty.
        """
        result_creg_name = variant.get("result_creg")
        if not isinstance(result_creg_name, str):
            return []

        variant_cregs = variant.get("cregs", {})
        if not isinstance(variant_cregs, dict):
            variant_cregs = {}

        # A missing entry is the result_creg-ref check's concern, not this one's.
        creg_entry = variant_cregs.get(result_creg_name)
        if not isinstance(creg_entry, dict):
            return []

        purpose = creg_entry.get("purpose")
        if purpose is None:
            return []
        # Non-string or out-of-enum purposes are schema-type errors; defer.
        if not isinstance(purpose, str) or purpose not in _ALL_REGISTER_PURPOSES:
            return []

        if purpose != expected_purpose:
            return [
                ValidationError(
                    f"{var_path}.cregs.{result_creg_name}.purpose",
                    rules.RESULT_CREG_PURPOSE,
                    f"result_creg '{result_creg_name}' has purpose "
                    f"'{purpose}' but must be '{expected_purpose}'.",
                    "error",
                )
            ]
        return []

    # Qubit layout checks

    def _check_qubit_layout(self, data: dict) -> list[ValidationError]:
        errors: list[ValidationError] = []
        layout = data.get("qubit_layout")
        if not isinstance(layout, dict):
            return errors

        cell_complex = layout.get("cell_complex")
        embedding = layout.get("embedding")
        placement = layout.get("qubit_placement")

        # -- cell_complex checks --
        num_vertices = None
        num_edges = 0
        num_faces = 0
        if isinstance(cell_complex, dict):
            num_vertices = cell_complex.get("num_vertices")
            edges = cell_complex.get("edges", [])
            faces = cell_complex.get("faces", [])
            num_edges = len(edges) if isinstance(edges, list) else 0
            num_faces = len(faces) if isinstance(faces, list) else 0

            if isinstance(num_vertices, int) and isinstance(edges, list):
                for i, edge in enumerate(edges):
                    if isinstance(edge, list):
                        for v in edge:
                            if isinstance(v, int) and v >= num_vertices:
                                errors.append(
                                    ValidationError(
                                        f"qubit_layout.cell_complex.edges[{i}]",
                                        rules.LAYOUT_CC_EDGE_VERTEX_RANGE,
                                        f"Vertex index {v} >= num_vertices "
                                        f"({num_vertices}).",
                                        "error",
                                    )
                                )

            if isinstance(num_vertices, int) and isinstance(faces, list):
                for i, face in enumerate(faces):
                    if not isinstance(face, dict):
                        continue
                    verts = face.get("vertices", [])
                    if isinstance(verts, list):
                        for v in verts:
                            if isinstance(v, int) and v >= num_vertices:
                                errors.append(
                                    ValidationError(
                                        f"qubit_layout.cell_complex.faces[{i}].vertices",
                                        rules.LAYOUT_CC_FACE_VERTEX_RANGE,
                                        f"Vertex index {v} >= num_vertices "
                                        f"({num_vertices}).",
                                        "error",
                                    )
                                )

        # -- embedding checks --
        dimension = None
        if isinstance(embedding, dict):
            # LAYOUT_EMBED_REQUIRES_CC
            if cell_complex is None:
                errors.append(
                    ValidationError(
                        "qubit_layout.embedding",
                        rules.LAYOUT_EMBED_REQUIRES_CC,
                        "embedding is present but cell_complex is absent.",
                        "error",
                    )
                )

            dimension = embedding.get("dimension")
            vertex_coords = embedding.get("vertex_coordinates")
            if isinstance(vertex_coords, list) and isinstance(num_vertices, int):
                # LAYOUT_EMBED_COORD_COUNT
                if len(vertex_coords) != num_vertices:
                    errors.append(
                        ValidationError(
                            "qubit_layout.embedding.vertex_coordinates",
                            rules.LAYOUT_EMBED_COORD_COUNT,
                            f"vertex_coordinates has {len(vertex_coords)} "
                            f"entries but num_vertices = {num_vertices}.",
                            "error",
                        )
                    )
                # LAYOUT_EMBED_TUPLE_LEN
                if isinstance(dimension, int):
                    for i, coord in enumerate(vertex_coords):
                        if isinstance(coord, list) and len(coord) != dimension:
                            errors.append(
                                ValidationError(
                                    f"qubit_layout.embedding.vertex_coordinates[{i}]",
                                    rules.LAYOUT_EMBED_TUPLE_LEN,
                                    f"Tuple has {len(coord)} elements but "
                                    f"dimension = {dimension}.",
                                    "error",
                                )
                            )

        # -- qubit_placement checks --
        # LAYOUT_PLACEMENT_REQUIRED
        # A declared geometry with nothing placed on it results in a warning.
        placement_empty = placement is None or (isinstance(placement, dict) and not placement)
        if cell_complex is not None and placement_empty:
            errors.append(
                ValidationError(
                    "qubit_layout",
                    rules.LAYOUT_PLACEMENT_REQUIRED,
                    "cell_complex is present but qubit_placement is absent or empty; "
                    "no register is placed on the declared geometry.",
                    "warning",
                )
            )

        if isinstance(placement, dict):
            template_names = self._get_all_template_register_names(data)
            for reg_name, entry in placement.items():
                p_path = f"qubit_layout.qubit_placement.{reg_name}"

                # LAYOUT_PLACEMENT_REG_NAME
                if reg_name not in template_names:
                    errors.append(
                        ValidationError(
                            p_path,
                            rules.LAYOUT_PLACEMENT_REG_NAME,
                            f"'{reg_name}' is not a register name in "
                            f"register_template.",
                            "error",
                        )
                    )

                if not isinstance(entry, dict):
                    continue

                cell = entry.get("cell")
                mapping = entry.get("mapping")

                # LAYOUT_PLACEMENT_CELL_REQUIRES_CC
                if cell is not None and cell_complex is None:
                    errors.append(
                        ValidationError(
                            p_path,
                            rules.LAYOUT_PLACEMENT_CELL_REQUIRES_CC,
                            f"'{reg_name}' uses cell placement "
                            f"('{cell}') but cell_complex is absent.",
                            "error",
                        )
                    )

                if cell is not None and isinstance(mapping, list):
                    # LAYOUT_PLACEMENT_MAPPING_LEN
                    expected_size = self._get_register_size_by_name(
                        data, reg_name
                    )
                    if (
                        expected_size is not None
                        and len(mapping) != expected_size
                    ):
                        errors.append(
                            ValidationError(
                                f"{p_path}.mapping",
                                rules.LAYOUT_PLACEMENT_MAPPING_LEN,
                                f"Mapping has {len(mapping)} entries but "
                                f"register '{reg_name}' has size "
                                f"{expected_size}.",
                                "error",
                            )
                        )

                    # Index range checks
                    if cell == "vertex" and isinstance(num_vertices, int):
                        for idx in mapping:
                            if isinstance(idx, int) and idx >= num_vertices:
                                errors.append(
                                    ValidationError(
                                        f"{p_path}.mapping",
                                        rules.LAYOUT_PLACEMENT_VERTEX_RANGE,
                                        f"Vertex index {idx} >= num_vertices "
                                        f"({num_vertices}).",
                                        "error",
                                    )
                                )
                                break
                    elif cell == "edge":
                        # LAYOUT_PLACEMENT_EDGE_REQUIRED
                        if num_edges == 0:
                            errors.append(
                                ValidationError(
                                    f"{p_path}",
                                    rules.LAYOUT_PLACEMENT_EDGE_REQUIRED,
                                    "cell='edge' but cell_complex has no "
                                    "edges.",
                                    "error",
                                )
                            )
                        else:
                            for idx in mapping:
                                if isinstance(idx, int) and idx >= num_edges:
                                    errors.append(
                                        ValidationError(
                                            f"{p_path}.mapping",
                                            rules.LAYOUT_PLACEMENT_EDGE_RANGE,
                                            f"Edge index {idx} >= number of "
                                            f"edges ({num_edges}).",
                                            "error",
                                        )
                                    )
                                    break
                    elif cell == "face":
                        # LAYOUT_PLACEMENT_FACE_REQUIRED
                        if num_faces == 0:
                            errors.append(
                                ValidationError(
                                    f"{p_path}",
                                    rules.LAYOUT_PLACEMENT_FACE_REQUIRED,
                                    "cell='face' but cell_complex has no "
                                    "faces.",
                                    "error",
                                )
                            )
                        else:
                            for idx in mapping:
                                if isinstance(idx, int) and idx >= num_faces:
                                    errors.append(
                                        ValidationError(
                                            f"{p_path}.mapping",
                                            rules.LAYOUT_PLACEMENT_FACE_RANGE,
                                            f"Face index {idx} >= number of "
                                            f"faces ({num_faces}).",
                                            "error",
                                        )
                                    )
                                    break

                # Explicit coordinates checks
                coords = entry.get("coordinates")
                if isinstance(coords, list):
                    # LAYOUT_PLACEMENT_COORD_COUNT
                    expected_size = self._get_register_size_by_name(
                        data, reg_name
                    )
                    if (
                        expected_size is not None
                        and len(coords) != expected_size
                    ):
                        errors.append(
                            ValidationError(
                                f"{p_path}.coordinates",
                                rules.LAYOUT_PLACEMENT_COORD_COUNT,
                                f"coordinates has {len(coords)} tuples but "
                                f"register '{reg_name}' has size "
                                f"{expected_size}.",
                                "error",
                            )
                        )

                # Coordinate tuple dimension check
                if isinstance(coords, list) and len(coords) > 0:
                    if isinstance(dimension, int):
                        # Check against embedding dimension
                        for i, coord in enumerate(coords):
                            if isinstance(coord, list) and len(coord) != dimension:
                                errors.append(
                                    ValidationError(
                                        f"{p_path}.coordinates[{i}]",
                                        rules.LAYOUT_PLACEMENT_COORD_DIM,
                                        f"Tuple has {len(coord)} elements but "
                                        f"embedding dimension = {dimension}.",
                                        "error",
                                    )
                                )
                    else:
                        # No embedding: check internal consistency
                        first_len = None
                        for i, coord in enumerate(coords):
                            if not isinstance(coord, list):
                                continue
                            if first_len is None:
                                first_len = len(coord)
                            elif len(coord) != first_len:
                                errors.append(
                                    ValidationError(
                                        f"{p_path}.coordinates[{i}]",
                                        rules.LAYOUT_PLACEMENT_COORD_DIM,
                                        f"Tuple has {len(coord)} elements but "
                                        f"first tuple has {first_len}.",
                                        "error",
                                    )
                                )

        return errors

    def _check_error_correction_cycle(
        self, data: dict
    ) -> list[ValidationError]:
        """Validate the error_correction_cycle section."""
        errors: list[ValidationError] = []
        ecc = data.get("error_correction_cycle")
        if not isinstance(ecc, dict):
            return errors

        variants = ecc.get("variants", {})
        default = ecc.get("default")

        # ECC_DEFAULT_REF
        if isinstance(default, str) and isinstance(variants, dict):
            if default not in variants:
                errors.append(
                    ValidationError(
                        "error_correction_cycle.default",
                        rules.ECC_DEFAULT_REF,
                        f"default '{default}' is not a key in variants.",
                        "error",
                    )
                )

        # Get valid syndrome measurement variant names
        ops = data.get("operations", {})
        syn_meas = ops.get("syndrome_measurement", {}) if isinstance(ops, dict) else {}
        syn_variants = (
            syn_meas.get("variants", {})
            if isinstance(syn_meas, dict)
            else {}
        )
        syn_variant_names = (
            set(syn_variants.keys())
            if isinstance(syn_variants, dict)
            else set()
        )

        if isinstance(variants, dict):
            for var_name, variant in variants.items():
                if not isinstance(variant, dict):
                    continue
                var_path = f"error_correction_cycle.variants.{var_name}"

                steps = variant.get("steps", [])
                if isinstance(steps, list):
                    for s_idx, step in enumerate(steps):
                        if not isinstance(step, dict):
                            continue
                        meas = step.get("measurement")
                        # ECC_MEASUREMENT_REF
                        if (
                            isinstance(meas, str)
                            and syn_variant_names
                            and meas not in syn_variant_names
                        ):
                            errors.append(
                                ValidationError(
                                    f"{var_path}.steps[{s_idx}].measurement",
                                    rules.ECC_MEASUREMENT_REF,
                                    f"measurement '{meas}' is not a variant "
                                    f"in operations.syndrome_measurement.",
                                    "error",
                                )
                            )

                        # ECC_REF_RESOLVE: validate parametric refs in step
                        step_repeat = step.get("repeat")
                        if isinstance(step_repeat, dict):
                            errors.extend(
                                self._check_parametric_ref(
                                    data,
                                    f"{var_path}.steps[{s_idx}].repeat",
                                    step_repeat,
                                )
                            )

                # ECC_REF_RESOLVE: validate parametric ref at cycle level
                cycle_repeat = variant.get("repeat")
                if isinstance(cycle_repeat, dict):
                    errors.extend(
                        self._check_parametric_ref(
                            data, f"{var_path}.repeat", cycle_repeat
                        )
                    )

        return errors

    def _check_references(self, data: dict) -> list[ValidationError]:
        """Validate citation-key integrity across the file.

        Two rules:
          - REF_KEY_UNIQUE: every entry in ``properties.references`` must
            have a unique ``key``.
          - REF_KEY_RESOLVE: every string in a variant-level ``references``
            list must resolve to one of those keys.
        """
        errors: list[ValidationError] = []
        props = data.get("properties", {})
        if not isinstance(props, dict):
            return errors
        entries = props.get("references", [])
        if not isinstance(entries, list):
            return errors

        defined_keys: set[str] = set()
        for idx, entry in enumerate(entries):
            if not isinstance(entry, dict):
                continue
            key = entry.get("key")
            if not isinstance(key, str):
                continue
            if key in defined_keys:
                errors.append(
                    ValidationError(
                        f"properties.references[{idx}].key",
                        rules.REF_KEY_UNIQUE,
                        f"Duplicate reference key '{key}'.",
                        "error",
                    )
                )
            defined_keys.add(key)

        for var_path, variant in self._iter_all_variants(data):
            errors.extend(
                self._check_variant_references(variant, var_path, defined_keys)
            )

        # _iter_all_variants only yields operation-shaped variants (those
        # with qasm/qregs/cregs); ECC variants have a different shape and
        # are walked separately.
        ecc = data.get("error_correction_cycle")
        if isinstance(ecc, dict):
            ecc_variants = ecc.get("variants", {})
            if isinstance(ecc_variants, dict):
                for var_name, variant in ecc_variants.items():
                    if not isinstance(variant, dict):
                        continue
                    var_path = f"error_correction_cycle.variants.{var_name}"
                    errors.extend(
                        self._check_variant_references(
                            variant, var_path, defined_keys
                        )
                    )

        return errors

    def _check_variant_references(
        self, variant: dict, var_path: str, defined_keys: set[str]
    ) -> list[ValidationError]:
        """Emit REF_KEY_RESOLVE for unresolved citations on one variant."""
        errors: list[ValidationError] = []
        cites = variant.get("references")
        if not isinstance(cites, list):
            return errors
        for c_idx, cite in enumerate(cites):
            if not isinstance(cite, str):
                continue
            if cite not in defined_keys:
                errors.append(
                    ValidationError(
                        f"{var_path}.references[{c_idx}]",
                        rules.REF_KEY_RESOLVE,
                        f"Citation key '{cite}' does not resolve to any "
                        f"entry in properties.references.",
                        "error",
                    )
                )
        return errors

    def _check_parametric_ref(
        self, data: dict, path: str, ref_obj: dict
    ) -> list[ValidationError]:
        """Validate a parametric reference resolves to an integer."""
        errors: list[ValidationError] = []
        ref_path = ref_obj.get("ref")
        if not isinstance(ref_path, str):
            return errors

        # Resolve dot-notation path. A path led by a section outside the
        # anchor set is unresolved, whatever the document holds there.
        parts = ref_path.split(".")
        current: Any = data
        resolved = parts[0] in REF_ANCHOR_SECTIONS
        if resolved:
            for part in parts:
                if isinstance(current, dict) and part in current:
                    current = current[part]
                else:
                    resolved = False
                    break
        if not resolved:
            errors.append(
                ValidationError(
                    path,
                    rules.ECC_REF_RESOLVE,
                    f"ref '{ref_path}' does not resolve to a field "
                    f"in the document.",
                    "error",
                )
            )
            return errors

        # ECC_REF_TYPE: must resolve to integer
        if not isinstance(current, int):
            errors.append(
                ValidationError(
                    path,
                    rules.ECC_REF_TYPE,
                    f"ref '{ref_path}' resolves to {type(current).__name__}, "
                    f"not integer.",
                    "error",
                )
            )

        return errors

    def _get_register_size_by_name(
        self, data: dict, reg_name: str
    ) -> int | None:
        """Look up a register's size by name, searching both scopes."""
        reg_tmpl = data.get("register_template")
        if not isinstance(reg_tmpl, dict):
            return None

        for scope_key in ("per_code_block", "global"):
            scope = reg_tmpl.get(scope_key)
            if not isinstance(scope, dict):
                continue

            # data_qreg
            if scope_key == "per_code_block" and reg_name == RESERVED_DATA_QREG_KEY:
                dq = scope.get(RESERVED_DATA_QREG_KEY)
                if isinstance(dq, dict):
                    return dq.get("size")

            # ancilla_qregs
            aq = scope.get("ancilla_qregs", {})
            if isinstance(aq, dict) and reg_name in aq:
                entry = aq[reg_name]
                if isinstance(entry, dict):
                    return entry.get("size")

            # cregs
            cr = scope.get("cregs", {})
            if isinstance(cr, dict) and reg_name in cr:
                entry = cr[reg_name]
                if isinstance(entry, dict):
                    return entry.get("size")

        return None

    # Traversal helpers (public for use by external tools)

    # Operation types and their container shapes. Kept in one place so the
    # traversal helpers and external callers agree on the layout.
    _FLAT_DV_TYPES: tuple[str, ...] = ("syndrome_measurement",)
    _KEYED_DV_TYPES: tuple[str, ...] = (
        "state_preparation", "data_measurement", "reset",
    )

    def _iter_default_variants(
        self, data: dict
    ) -> Iterator[tuple[str, str | None, str, dict]]:
        """Yield ``(operation_type, outer_key, variant_key, variant_dict)``
        for every variant of a flat or keyed default/variants operation.

        ``outer_key`` is ``None`` for flat containers (currently only
        ``syndrome_measurement``) and the target state / basis string for
        keyed containers.
        """
        operations = data.get("operations")
        if not isinstance(operations, dict):
            return
        for comp_type in self._FLAT_DV_TYPES:
            comp = operations.get(comp_type)
            if not isinstance(comp, dict):
                continue
            variants = comp.get("variants")
            if not isinstance(variants, dict):
                continue
            for var_key, variant in variants.items():
                if isinstance(variant, dict):
                    yield (comp_type, None, var_key, variant)
        for comp_type in self._KEYED_DV_TYPES:
            comp = operations.get(comp_type)
            if not isinstance(comp, dict):
                continue
            for outer_key, inner in comp.items():
                if not isinstance(inner, dict):
                    continue
                variants = inner.get("variants")
                if not isinstance(variants, dict):
                    continue
                for var_key, variant in variants.items():
                    if isinstance(variant, dict):
                        yield (comp_type, outer_key, var_key, variant)

    def _iter_logical_addressing_variants(
        self, data: dict
    ) -> Iterator[tuple[str, str, int, str, dict]]:
        """Yield ``(operation_type, gate_name, group_index, variant_key, variant_dict)``
        for all logical-addressing operations.
        """
        operations = data.get("operations")
        if not isinstance(operations, dict):
            return
        for comp_type in ("logical_gates", "logical_measurement"):
            comp = operations.get(comp_type)
            if not isinstance(comp, dict):
                continue
            for gate_name, groups in comp.items():
                if not isinstance(groups, list):
                    continue
                for group_idx, group in enumerate(groups):
                    if not isinstance(group, dict):
                        continue
                    variants = group.get("variants")
                    if not isinstance(variants, dict):
                        continue
                    for var_key, variant in variants.items():
                        if isinstance(variant, dict):
                            yield (comp_type, gate_name, group_idx, var_key, variant)

    def _iter_all_variants(
        self, data: dict
    ) -> Iterator[tuple[str, dict]]:
        """Yield ``(json_path, variant_dict)`` for every variant in the file.

        For keyed containers the path includes the outer key, e.g.
        ``operations.state_preparation.0.variants.non_ft``.
        """
        operations = data.get("operations")
        if not isinstance(operations, dict):
            return

        # Flat default/variants operations
        for comp_type in self._FLAT_DV_TYPES:
            comp = operations.get(comp_type)
            if not isinstance(comp, dict):
                continue
            variants = comp.get("variants")
            if not isinstance(variants, dict):
                continue
            for var_key, variant in variants.items():
                if isinstance(variant, dict):
                    path = f"operations.{comp_type}.variants.{var_key}"
                    yield (path, variant)

        # Keyed default/variants operations
        for comp_type in self._KEYED_DV_TYPES:
            comp = operations.get(comp_type)
            if not isinstance(comp, dict):
                continue
            for outer_key, inner in comp.items():
                if not isinstance(inner, dict):
                    continue
                variants = inner.get("variants")
                if not isinstance(variants, dict):
                    continue
                for var_key, variant in variants.items():
                    if isinstance(variant, dict):
                        path = (
                            f"operations.{comp_type}.{outer_key}"
                            f".variants.{var_key}"
                        )
                        yield (path, variant)

        # Logical-addressing operations
        for comp_type in ("logical_gates", "logical_measurement"):
            comp = operations.get(comp_type)
            if not isinstance(comp, dict):
                continue
            for gate_name, groups in comp.items():
                if not isinstance(groups, list):
                    continue
                for group_idx, group in enumerate(groups):
                    if not isinstance(group, dict):
                        continue
                    variants = group.get("variants")
                    if not isinstance(variants, dict):
                        continue
                    for var_key, variant in variants.items():
                        if isinstance(variant, dict):
                            path = (
                                f"operations.{comp_type}.{gate_name}"
                                f"[{group_idx}].variants.{var_key}"
                            )
                            yield (path, variant)


# Public API

@beartype
def validate_qecx(data: dict, *, container: Literal["inline", "archive"] = "inline") -> list[ValidationError]:
    """Validate a parsed QECX document dict.

    This is a convenience wrapper around :class:`QECXSemanticValidator`.

    Args:
        data (dict): The parsed JSON document as a Python dict.
        container (Literal["inline", "archive"]): The container form the
            document was read from. ``"inline"`` forbids ``$ref`` objects;
            ``"archive"`` admits them.

    Returns:
        list[ValidationError]: All validation findings.  Empty list means valid.
    """
    validator = QECXSemanticValidator()
    return validator.validate(data, container=container)


@beartype
def validate_qecx_file(path: str | Path) -> list[ValidationError]:
    """Load a QECX file from disk and validate it.

    Format detection is performed from the first four bytes of the file:
    ``PK\\x03\\x04`` indicates a ZIP archive; anything else is treated as
    inline JSON. A leading UTF-8 BOM (``\\xEF\\xBB\\xBF``) is stripped before
    detection, and the filename is never consulted.

    Args:
        path (str | Path): Path to the file.

    Returns:
        list[ValidationError]: All validation findings.
    """
    data, findings, container = _read_and_resolve(path)
    errors: list[ValidationError] = []
    for f in findings:
        rule = rules.ALL_RULES.get(f.kind)
        if rule is None:
            raise QECXValidatorError(
                f"Load pipeline emitted unregistered rule id {f.kind!r}."
            )
        errors.append(
            ValidationError(
                path=f.path, rule_id=rule, message=f.message, severity="error"
            )
        )
    if data is None:
        return errors
    errors.extend(validate_qecx(data, container=container))
    return errors
