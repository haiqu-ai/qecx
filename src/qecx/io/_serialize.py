"""
_serialize.py

Projection of a QECX document's typed model objects onto its document dict.

Each stage takes one section's typed objects and returns the section in
its dict form, inverting the parse stages: stored references write back
as the names and keys the format stores, parametric references write in
their raw reference form, and a variant carrying the text it was loaded
from re-emits that text. The externalization vocabulary lives here too:
the tree of payloads each element kind admits, the archive member each
payload is written to, and the document path every payload sits at.

Contents
--------
- _WHOLE_ELEMENT: Payload name standing for a whole element rather than a part of one.
- _CODE_PAYLOAD_FIELDS: Externalizable code fields, in document order.
- _CODE_MATRIX_PAYLOADS: Code payloads carrying a matrix rather than a Pauli-operator list.
- _QASM_PAYLOAD: Payload name of a variant's circuit text.
- _PayloadNode: One node of an element kind's externalization vocabulary.
- _Payload: One externalizable value of a document dict.
- _payload_names: Return the payload names one element admits.
- _encloses: Return whether one document path holds another.
- _disturbed_payloads: Return the payloads an enclosing payload's hint carries its value onto.
- _member_name: Return one document key as a member-name fragment.
- _state_key_member_name: Return one target-state key as a member-name fragment.
- _payload_sites: Return the payloads one document dict places its externalizable content in.
- _payload_dispositions: Return where each payload of one loaded document dict sat.
- _code_to_dict: Return the code section one code object declares.
- _register_template_to_dict: Return the register-template section one template declares.
- _operations_to_dict: Return the operations section one operation-set mapping declares.
- _variant_paths: Return the document path of each registered variant.
- _ec_cycles_to_dict: Return the error-correction-cycle section one cycle group declares.
- _decoder_config_to_dict: Return the decoder-config section one decoder mapping declares.
- _qubit_layout_to_dict: Return the qubit-layout section one layout declares.
- _properties_to_dict: Return the properties section one metadata object and bibliography declare.
"""
from __future__ import annotations

import copy
import re
from collections.abc import Container, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ._parse import (
    _BIBLIOGRAPHY_KEY,
    _DECODER_OVERRIDE_KEY,
    _DECODER_PARAMETERS_KEY,
    _PROPERTIES_FIELDS,
    _REFERENCE_FIELDS,
)
from .._vocabulary import RESERVED_DATA_QREG_KEY
from ..model import (
    AsymmetricDistance,
    CellComplex,
    CellPlacement,
    CodeData,
    CoordinatePlacement,
    DecoderEntry,
    DecoderTag,
    ECCycleVariant,
    Embedding,
    GlobalTemplate,
    OperationSet,
    OperationVariant,
    ParametricRef,
    PauliProductOperator,
    PerCodeBlockTemplate,
    Properties,
    QubitLayout,
    Reference,
    RegisterTemplate,
    RegisterTemplateEntry,
    ResetSet,
    StatePreparationSet,
    VariantGroup,
)
from ..model.operations import _KeyedOperationSet, _LogicalAddressingSet, _serialized_key

# Payload name reserved for a whole element. Payload names are otherwise the
# wire keys reaching a payload, dot-separated, and wire keys are Python
# identifiers, so the two never collide.
_WHOLE_ELEMENT: str = "."

# Code fields the serialized form admits as separate payloads, in the order the
# code section carries them, and those of them holding a matrix.
_CODE_PAYLOAD_FIELDS: tuple[str, ...] = (
    "H_X", "H_Z", "gauge_X", "gauge_Z", "stabilizer_generators", "gauge_generators")
_CODE_MATRIX_PAYLOADS: frozenset[str] = frozenset({"H_X", "H_Z", "gauge_X", "gauge_Z"})

# The code field holding the logical-operator lists, and the variant field
# carrying a circuit's text.
_LOGICAL_OPERATORS: str = "logical_operators"
_QASM_PAYLOAD: str = "qasm"

# Archive directories, one per document section carrying externalized data.
_CODE_DIRECTORY = "code"
_CIRCUIT_DIRECTORY = "circuits"
_LAYOUT_DIRECTORY = "layout"
_CYCLE_DIRECTORY = "cycles"
_DECODER_DIRECTORY = "decoders"
_REFERENCE_DIRECTORY = "references"

# Characters a generated member name keeps; every other run becomes one
# underscore.
_MEMBER_NAME_PATTERN = re.compile(r"[^A-Za-z0-9_-]+")

# Operations whose variant containers sit under a target-state key, and the
# member-name fragment each target-state character is written as. The
# fragments are prefix-free, so distinct keys give distinct fragments.
_STATE_KEYED_OPERATIONS: frozenset[str] = frozenset(
    {StatePreparationSet.operations_key, ResetSet.operations_key})
_STATE_CHARACTER_FRAGMENTS: Mapping[str, str] = MappingProxyType({
    "0": "0", "1": "1", "+": "plus", "-": "minus", "i": "i", "j": "j"})

# Indentation per nesting level of the JSON a wire value is written in. The
# forms a value admits are compared at this member indentation, a fixed
# proxy independent of the depth the payload finally lands at, so the choice
# stays a pure function of the content.
_EMISSION_INDENT: int = 2


@dataclass(frozen=True, slots=True)
class _PayloadNode:
    """One node of an element kind's externalization vocabulary.

    Attributes:
        name (str): The payload's name: the wire keys reaching it from
            its element, dot-separated, and :data:`_WHOLE_ELEMENT` for
            the element itself.
        member (str): The archive member the payload is written to,
            with ``{stem}`` standing for the key the element sits under
            in its collection.
        children (tuple[_PayloadNode, ...]): The payloads nested inside
            this one, in document order; empty for a leaf.
    """
    name: str
    member: str
    children: tuple[_PayloadNode, ...] = ()


@dataclass(frozen=True, slots=True)
class _Payload:
    """One externalizable value of a document dict.

    Attributes:
        path (str): Document path of the value.
        owner (dict[str, Any] | list[Any]): The container holding the
            value.
        key (str | int): Key or index the value sits under in
            ``owner``.
        member (str): Archive member the value is written to when no
            disposition names another one.
        value (Any): The value itself.
    """
    path: str
    owner: dict[str, Any] | list[Any]
    key: str | int
    member: str

    @property
    def value(self) -> Any:
        """The value the payload holds.

        Returns:
            Any: The value, read from its owner.
        """
        return self.owner[self.key]


# The payload tree of each element kind: the leaves holding unbounded
# collection content, the interior nodes a document may place in one member of
# their own, and the element itself under _WHOLE_ELEMENT. A kind with no such
# leaf is its own single payload.
_CODE_PAYLOADS = _PayloadNode(_WHOLE_ELEMENT, f"{_CODE_DIRECTORY}/code.json", (
    *(
        _PayloadNode(
            name,
            f"{_CODE_DIRECTORY}/{name}.{'json' if name in _CODE_MATRIX_PAYLOADS else 'txt'}")
        for name in _CODE_PAYLOAD_FIELDS
    ),
    _PayloadNode(_LOGICAL_OPERATORS, f"{_CODE_DIRECTORY}/{_LOGICAL_OPERATORS}.json", (
        _PayloadNode(
            f"{_LOGICAL_OPERATORS}.X", f"{_CODE_DIRECTORY}/{_LOGICAL_OPERATORS}_X.txt"),
        _PayloadNode(
            f"{_LOGICAL_OPERATORS}.Z", f"{_CODE_DIRECTORY}/{_LOGICAL_OPERATORS}_Z.txt"),
    )),
))
_LAYOUT_PAYLOADS = _PayloadNode(_WHOLE_ELEMENT, f"{_LAYOUT_DIRECTORY}/qubit_layout.json", (
    _PayloadNode("cell_complex", f"{_LAYOUT_DIRECTORY}/cell_complex.json", (
        _PayloadNode("cell_complex.edges", f"{_LAYOUT_DIRECTORY}/edges.json"),
        _PayloadNode("cell_complex.faces", f"{_LAYOUT_DIRECTORY}/faces.json"),
    )),
    _PayloadNode("embedding", f"{_LAYOUT_DIRECTORY}/embedding.json", (
        _PayloadNode(
            "embedding.vertex_coordinates", f"{_LAYOUT_DIRECTORY}/vertex_coordinates.json"),
    )),
    _PayloadNode("qubit_placement", f"{_LAYOUT_DIRECTORY}/qubit_placement.json"),
))
_VARIANT_PAYLOADS = _PayloadNode(_WHOLE_ELEMENT, f"{_CIRCUIT_DIRECTORY}/{{stem}}.json", (
    _PayloadNode(_QASM_PAYLOAD, f"{_CIRCUIT_DIRECTORY}/{{stem}}.qasm"),
))
_CYCLE_PAYLOADS = _PayloadNode(_WHOLE_ELEMENT, f"{_CYCLE_DIRECTORY}/{{stem}}.json")
_DECODER_PAYLOADS = _PayloadNode(_WHOLE_ELEMENT, f"{_DECODER_DIRECTORY}/{{stem}}.json")
_PROPERTIES_PAYLOADS = _PayloadNode(_WHOLE_ELEMENT, "properties.json", (
    _PayloadNode(_BIBLIOGRAPHY_KEY, f"{_BIBLIOGRAPHY_KEY}.json"),
))
_REFERENCE_PAYLOADS = _PayloadNode(_WHOLE_ELEMENT, f"{_REFERENCE_DIRECTORY}/{{stem}}.json")


def _code_vocabulary(code_class: type[CodeData]) -> _PayloadNode:
    """Return the payload tree one code class admits.

    Args:
        code_class (type[CodeData]): The code type's class.

    Returns:
        _PayloadNode: The code tree holding the algebraic fields the
        code type carries.
    """
    carried = {source.value for source in code_class.syndrome_sources}
    carried |= set(code_class.declared_seed_fields)
    carried.add(_LOGICAL_OPERATORS)
    return replace(_CODE_PAYLOADS, children=tuple(
        child for child in _CODE_PAYLOADS.children if child.name in carried))


def _element_vocabulary(element: object) -> _PayloadNode | None:
    """Return the payload tree one element admits.

    Args:
        element (object): The element whose vocabulary to return.

    Returns:
        _PayloadNode | None: The element's tree, or ``None`` for an
        element the format externalizes nothing of.
    """
    if isinstance(element, OperationVariant):
        return _VARIANT_PAYLOADS
    if isinstance(element, CodeData):
        return _code_vocabulary(type(element))
    if isinstance(element, QubitLayout):
        return _LAYOUT_PAYLOADS
    if isinstance(element, ECCycleVariant):
        return _CYCLE_PAYLOADS
    if isinstance(element, DecoderEntry):
        return _DECODER_PAYLOADS
    if isinstance(element, Properties):
        return _PROPERTIES_PAYLOADS
    if isinstance(element, Reference):
        return _REFERENCE_PAYLOADS
    return None


def _nested_names(node: _PayloadNode) -> Iterator[str]:
    """Iterate over the payload names nested inside one node, in document order.

    Args:
        node (_PayloadNode): The node to descend.

    Yields:
        str: Each nested payload's name, an enclosing one before the
        payloads it holds.
    """
    for child in node.children:
        yield child.name
        yield from _nested_names(child)


def _payload_names(element: object) -> tuple[str, ...]:
    """Return the payload names one element admits, in document order.

    A payload is one independently externalizable piece of an element:
    a field holding unbounded collection content, a node enclosing such
    fields, or the element as a whole under :data:`_WHOLE_ELEMENT`.

    Args:
        element (object): The element whose vocabulary to return.

    Returns:
        tuple[str, ...]: The payload names, the whole element last and
        empty for an element that carries none.
    """
    node = _element_vocabulary(element)
    if node is None:
        return ()
    return (*_nested_names(node), node.name)


def _encloses(path: str, other: str) -> bool:
    """Return whether one document path holds another.

    Args:
        path (str): The enclosing path.
        other (str): The enclosed path.

    Returns:
        bool: ``True`` when ``other`` sits inside ``path``.
    """
    return other.startswith(f"{path}.") or other.startswith(f"{path}[")


def _disturbed_payloads(
        paths: Sequence[str], enclosing: str, payload: str) -> tuple[str, ...]:
    """Return the payloads an enclosing payload's hint carries its value onto.

    Hinting ``payload`` dissolves the hint standing on ``enclosing``,
    which stops covering the rest of the document it holds. The
    payloads taking the dissolved value over are the widest ones the
    descent from ``enclosing`` to ``payload`` steps past; content
    ``enclosing`` holds that is no payload of its own takes no value
    over.

    Args:
        paths (Sequence[str]): Document path of every payload the
            document admits, in document order.
        enclosing (str): Document path of the payload whose hint
            dissolves.
        payload (str): Document path of the payload being hinted.

    Returns:
        tuple[str, ...]: The paths, in document order.
    """
    stepped = [
        path for path in paths
        if _encloses(enclosing, path) and path != payload and not _encloses(path, payload)]
    return tuple(
        path for path in stepped if not any(_encloses(other, path) for other in stepped))


def _member_name(token: str) -> str:
    """Return one document key as a member-name fragment.

    Args:
        token (str): The key to convert.

    Returns:
        str: The fragment, empty when the key holds no character a
        member name keeps.
    """
    return _MEMBER_NAME_PATTERN.sub("_", token).strip("_")


def _state_key_member_name(state: str) -> str:
    """Return one target-state key as a member-name fragment.

    Each character of the key is written out, ``+`` as ``plus`` and
    ``-`` as ``minus``, the others as themselves, without separators:
    ``"0+"`` becomes ``0plus``. Distinct keys give distinct fragments.

    Args:
        state (str): The target-state key, over the target-state
            alphabet.

    Returns:
        str: The fragment.
    """
    return "".join(_STATE_CHARACTER_FRAGMENTS[character] for character in state)


def _container_fragments(tokens: tuple[str, ...]) -> list[str]:
    """Return the member-name fragments of the keys reaching one variant container.

    Args:
        tokens (tuple[str, ...]): Keys walked from the operations
            section to the container.

    Returns:
        list[str]: One fragment per key, in walk order.
    """
    if len(tokens) == 2 and tokens[0] in _STATE_KEYED_OPERATIONS:
        operation, state = tokens
        return [_member_name(operation), _state_key_member_name(state)]
    else:
        # Every other container sits under keys the general conversion covers:
        # an operation, a basis, a gate or observable name, an operand-group index.
        return [_member_name(token) for token in tokens]


def _variant_containers(
        node: Any, path: str, tokens: tuple[str, ...],
) -> Iterator[tuple[dict[str, Any], str, tuple[str, ...]]]:
    """Iterate over the variant containers one operations sub-tree holds.

    Args:
        node (Any): The sub-tree to walk.
        path (str): Document path of ``node``.
        tokens (tuple[str, ...]): Keys walked to reach ``node``.

    Yields:
        tuple[dict[str, Any], str, tuple[str, ...]]: Each container
        holding a ``variants`` map, its document path, and the keys
        walked to reach it.
    """
    if isinstance(node, dict):
        if isinstance(node.get("variants"), dict):
            yield node, path, tokens
            return
        for key, value in node.items():
            yield from _variant_containers(value, f"{path}.{key}", (*tokens, key))
    elif isinstance(node, list):
        for index, item in enumerate(node):
            yield from _variant_containers(item, f"{path}[{index}]", (*tokens, str(index)))


def _sub_dict(node: Any, key: str) -> Any:
    """Return the value one key holds in a document node.

    Args:
        node (Any): The node to read.
        key (str): The key to read.

    Returns:
        Any: The value, or ``None`` when the node is no mapping.
    """
    return node.get(key) if isinstance(node, dict) else None


def _vocabulary_roots(
        content: dict[str, Any],
) -> Iterator[tuple[_PayloadNode, str, dict[str, Any] | list[Any], str | int, str]]:
    """Iterate over the externalizable elements one document dict carries, in document order.

    The elements follow the order of the written top-level sections,
    each section's elements in the order the section lists them; the
    bibliography entries follow the ``properties`` section that holds
    them.

    Args:
        content (dict[str, Any]): The document dict.

    Yields:
        tuple[_PayloadNode, str, dict[str, Any] | list[Any], str | int, str]:
        Each element's payload tree, its document path, the container
        holding it, the key it sits under, and the fragment its
        generated member names are built from.
    """
    if isinstance(content.get("code"), dict):
        yield _CODE_PAYLOADS, "code", content, "code", ""
    operations = content.get("operations")
    if isinstance(operations, dict):
        for container, path, tokens in _variant_containers(operations, "operations", ()):
            container_fragments = _container_fragments(tokens)
            for name in container["variants"]:
                fragments = [*container_fragments, _member_name(name)]
                yield (
                    _VARIANT_PAYLOADS, f"{path}.variants.{name}", container["variants"], name,
                    "_".join(fragment for fragment in fragments if fragment))
    cycles = _sub_dict(content.get("error_correction_cycle"), "variants")
    if isinstance(cycles, dict):
        for name in cycles:
            yield (
                _CYCLE_PAYLOADS, f"error_correction_cycle.variants.{name}", cycles, name,
                _member_name(name))
    decoders = content.get("decoder_config")
    if isinstance(decoders, dict):
        for slug in decoders:
            yield _DECODER_PAYLOADS, f"decoder_config.{slug}", decoders, slug, _member_name(slug)
    for section, tree in (("qubit_layout", _LAYOUT_PAYLOADS), ("properties", _PROPERTIES_PAYLOADS)):
        if isinstance(content.get(section), dict):
            yield tree, section, content, section, ""
    references = _sub_dict(content.get("properties"), _BIBLIOGRAPHY_KEY)
    if isinstance(references, list):
        for index, entry in enumerate(references):
            key = entry.get("key", index) if isinstance(entry, dict) else index
            yield (
                _REFERENCE_PAYLOADS, f"properties.{_BIBLIOGRAPHY_KEY}[{index}]", references,
                index, _member_name(str(key)))


def _collect_payloads(
        node: _PayloadNode, path: str, owner: dict[str, Any] | list[Any], key: str | int,
        stem: str, decided: Container[str], collected: list[_Payload]) -> None:
    """Collect the payloads one sub-tree of a document dict places its content in.

    Args:
        node (_PayloadNode): Vocabulary node the value sits at.
        path (str): Document path of the value.
        owner (dict[str, Any] | list[Any]): The container holding the
            value.
        key (str | int): Key or index the value sits under in
            ``owner``.
        stem (str): Fragment the generated member names are built from.
        decided (Container[str]): Document paths the descent stops at.
        collected (list[_Payload]): The payloads found so far, extended
            in document order.
    """
    value = owner[key]
    if value is None:
        return
    if path in decided or not node.children:
        collected.append(
            _Payload(path=path, owner=owner, key=key, member=node.member.format(stem=stem)))
        return
    if not isinstance(value, dict):
        return
    for child in node.children:
        child_key = child.name.rpartition(".")[2]
        if value.get(child_key) is not None:
            _collect_payloads(
                child, f"{path}.{child_key}", value, child_key, stem, decided, collected)


def _payload_sites(content: dict[str, Any], decided: Container[str]) -> list[_Payload]:
    """Return the payloads one document dict places its externalizable content in.

    A decided payload stands for everything below it: the walk stops
    there, and a payload the document holds inside one is left out.
    Undecided content falls to the leaves of the vocabulary, and to the
    element itself for an element the vocabulary gives no leaf; an
    undecided payload holding a decided one yields to it.

    Args:
        content (dict[str, Any]): The document dict.
        decided (Container[str]): Document paths the walk stops at.

    Returns:
        list[_Payload]: The payloads, in document order.
    """
    collected: list[_Payload] = []
    for node, path, owner, key, stem in _vocabulary_roots(content):
        _collect_payloads(node, path, owner, key, stem, decided, collected)
    settled = [payload.path for payload in collected if payload.path in decided]
    kept: list[_Payload] = []
    for payload in collected:
        covered = any(_encloses(path, payload.path) for path in settled)
        splits = payload.path not in decided and any(
            _encloses(payload.path, path) for path in settled)
        if not covered and not splits:
            kept.append(payload)
    return kept


def _payload_dispositions(
        content: dict[str, Any], externalized: Mapping[str, str]) -> dict[str, str | bool]:
    """Return where each payload of one loaded document dict sat, by document path.

    A payload read from an archive member records that member's path,
    one the document carried inline records ``False``. A reference
    finer than any payload resolves like every other one and leaves no
    disposition behind.

    Args:
        content (dict[str, Any]): The resolved document dict.
        externalized (Mapping[str, str]): The archive member each
            resolved reference was read from, by document path.

    Returns:
        dict[str, str | bool]: The disposition of each payload, by
        document path.
    """
    return {
        payload.path: externalized.get(payload.path, False)
        for payload in _payload_sites(content, externalized)
    }


# Code section

def _one_line_emitted_size(items: int, content: int) -> int:
    """Return the length one JSON list of scalars is emitted at.

    Args:
        items (int): The number of items the list holds.
        content (int): The combined length of the items' own text.

    Returns:
        int: The character count of the list's one-line emission.
    """
    # The items sit between the brackets, neighbours separated by a comma and
    # a space; an empty list is the bracket pair.
    if items == 0:
        return 2
    return content + 2 * (items - 1) + 2


def _container_emitted_size(entries: int, content: int, depth: int) -> int:
    """Return the length one JSON object, or one JSON list holding a container, is emitted at.

    Args:
        entries (int): The number of entries the container holds.
        content (int): The combined length of the entries' own text,
            their indentation aside.
        depth (int): Nesting depth of the container, zero at the top of
            the emitted value.

    Returns:
        int: The character count of the container's emission.
    """
    # An empty container stays on one line as its bracket pair. A filled one
    # breaks after its opening bracket, indents every entry one level deeper
    # than itself, separates neighbours by a comma and a newline, and closes
    # on a line of its own: two brackets and two newlines around the entries.
    if entries == 0:
        return 2
    indentation = entries * (depth + 1) * _EMISSION_INDENT
    return indentation + content + 2 * (entries - 1) + depth * _EMISSION_INDENT + 4


def _column_digit_total(matrix: NDArray[np.uint8]) -> int:
    """Return the combined decimal length of the column indices one matrix sets.

    Args:
        matrix (NDArray[np.uint8]): The matrix to measure.

    Returns:
        int: The digit count summed over the matrix's set entries.
    """
    # A column index spends one digit and gains one more at each power of ten
    # it reaches, so counting the set entries from each power on adds the
    # digits up without spelling a single index out.
    per_column = np.count_nonzero(matrix, axis=0)
    total = int(per_column.sum())
    power = 10
    while power < per_column.size:
        total += int(per_column[power:].sum())
        power *= 10
    return total


def _dense_emitted_size(matrix: NDArray[np.uint8]) -> int:
    """Return the length one matrix's dense wire form is emitted at.

    Args:
        matrix (NDArray[np.uint8]): The matrix to measure.

    Returns:
        int: The character count of the emission.
    """
    # A binary entry is one character, so a row's content is its column count
    # and the matrix's content is the rows' emitted lengths.
    rows, columns = int(matrix.shape[0]), int(matrix.shape[1])
    row = _one_line_emitted_size(columns, columns)
    return _container_emitted_size(rows, rows * row, 0)


def _sparse_emitted_size(matrix: NDArray[np.uint8]) -> int:
    """Return the length one matrix's sparse wire form is emitted at.

    Args:
        matrix (NDArray[np.uint8]): The matrix to measure.

    Returns:
        int: The character count of the emission.
    """
    rows, columns = int(matrix.shape[0]), int(matrix.shape[1])
    per_row = np.count_nonzero(matrix, axis=1)
    set_entries = int(per_row.sum())
    filled_rows = int(np.count_nonzero(per_row))
    # The one-line row lists totalled term by term: a set entry brings its
    # index's digits and a separator, a row holding any brings its brackets
    # less the separator it saves, and a row holding none is the empty list.
    rows_content = (
        _column_digit_total(matrix) + 2 * set_entries + 2 * (rows - filled_rows))
    shape = _one_line_emitted_size(2, len(str(rows)) + len(str(columns)))
    body = _container_emitted_size(rows, rows_content, 1) + shape
    # Both keys sit in the object quoted and followed by a colon and a space.
    keys = len('"rows"') + len('"shape"') + 2 * len(": ")
    return _container_emitted_size(2, keys + body, 0)


def _matrix_to_sparse(matrix: NDArray[np.uint8]) -> dict[str, Any]:
    """Return one binary code matrix in the sparse wire form.

    Args:
        matrix (NDArray[np.uint8]): The matrix to serialize.

    Returns:
        dict[str, Any]: The set columns of each row, paired with the
        matrix shape.
    """
    return {
        "rows": [[int(column) for column in np.flatnonzero(row)] for row in matrix],
        "shape": [int(matrix.shape[0]), int(matrix.shape[1])],
    }


def _matrix_to_wire(matrix: NDArray[np.uint8]) -> list[list[int]] | dict[str, Any]:
    """Return one binary code matrix in the smaller of the two wire forms.

    The dense form lists every entry row by row, the sparse form pairs
    the matrix shape with the set columns of each row, and a reader
    reconstructs the same matrix from either. The smaller emission
    wins, the dense form on a tie, so the form a matrix is written in
    follows its content and the same content is written as the same
    bytes.

    Args:
        matrix (NDArray[np.uint8]): The matrix to serialize.

    Returns:
        list[list[int]] | dict[str, Any]: The matrix entries row by
        row, or its ``rows``/``shape`` pair.
    """
    if _sparse_emitted_size(matrix) < _dense_emitted_size(matrix):
        return _matrix_to_sparse(matrix)
    dense: list[list[int]] = matrix.tolist()
    return dense


def _operators_to_list(operators: Sequence[PauliProductOperator]) -> list[str]:
    """Return one operator list as big-endian Pauli strings.

    Args:
        operators (Sequence[PauliProductOperator]): The operators to
            serialize.

    Returns:
        list[str]: One big-endian string per operator.
    """
    return [operator.big_endian for operator in operators]


def _distance_to_value(distance: int | AsymmetricDistance) -> int | dict[str, int]:
    """Return one code distance in its wire form.

    Args:
        distance (int | AsymmetricDistance): The distance to serialize.

    Returns:
        int | dict[str, int]: The integer distance, or the X/Z pair.
    """
    if isinstance(distance, AsymmetricDistance):
        return {"X": distance.X, "Z": distance.Z}
    return distance


def _code_payload_values(code: CodeData) -> dict[str, Any]:
    """Return the algebraic payload fields one code object carries.

    Args:
        code (CodeData): The code object to serialize.

    Returns:
        dict[str, Any]: The carried payload fields in document order;
        an authored seed the code leaves unset is absent.
    """
    code_class = type(code)
    sources = {source.value for source in code_class.syndrome_sources}
    values: dict[str, Any] = {}
    for name in _CODE_PAYLOAD_FIELDS:
        if name in sources:
            value = getattr(code, name)
        elif name in code_class.declared_seed_fields:
            # A seed sits on the object under its declared_ name; the wire key is the field itself.
            value = getattr(code, f"declared_{name}")
        else:
            continue
        if value is None:
            continue
        values[name] = (
            _matrix_to_wire(value) if name in _CODE_MATRIX_PAYLOADS
            else _operators_to_list(value))
    return values


def _code_to_dict(code: CodeData, name: str | None) -> dict[str, Any]:
    """Return the code section one code object and code name declare.

    Args:
        code (CodeData): The code object to serialize.
        name (str | None): The document's code name.

    Returns:
        dict[str, Any]: The code section.
    """
    section: dict[str, Any] = {}
    if name is not None:
        section["name"] = name
    section["code_type"] = type(code).code_type
    section["n"] = code.n
    section["k"] = code.k
    section["d"] = _distance_to_value(code.d)
    section.update(_code_payload_values(code))
    section["logical_operators"] = {
        "X": _operators_to_list(code.logical_operators_X),
        "Z": _operators_to_list(code.logical_operators_Z),
    }
    return section


# Register template

def _template_entry_to_dict(entry: RegisterTemplateEntry) -> dict[str, Any]:
    """Return one template entry as its serialized register entry.

    Args:
        entry (RegisterTemplateEntry): The entry to serialize.

    Returns:
        dict[str, Any]: The register entry; the name is the key it
        sits under, so the body carries the size and the purpose
        metadata.
    """
    body: dict[str, Any] = {"size": entry.size}
    if entry.purpose is not None:
        body["purpose"] = entry.purpose.value
    if entry.purpose_description is not None:
        body["purpose_description"] = entry.purpose_description
    return body


def _template_entries_to_dict(
        entries: Mapping[str, RegisterTemplateEntry]) -> dict[str, Any]:
    """Return one name-keyed register map as its serialized entries.

    Args:
        entries (Mapping[str, RegisterTemplateEntry]): The entries to
            serialize, by name.

    Returns:
        dict[str, Any]: The register entries, by name.
    """
    return {name: _template_entry_to_dict(entry) for name, entry in entries.items()}


def _template_tier_to_dict(tier: PerCodeBlockTemplate | GlobalTemplate) -> dict[str, Any]:
    """Return the register maps one template tier declares.

    Args:
        tier (PerCodeBlockTemplate | GlobalTemplate): The tier to
            serialize.

    Returns:
        dict[str, Any]: The tier's ancilla and classical register maps,
        each present when the tier declares one.
    """
    body: dict[str, Any] = {}
    if tier.ancilla_qregs:
        body["ancilla_qregs"] = _template_entries_to_dict(tier.ancilla_qregs)
    if tier.cregs:
        body["cregs"] = _template_entries_to_dict(tier.cregs)
    return body


def _register_template_to_dict(template: RegisterTemplate) -> dict[str, Any]:
    """Return the register-template section one template declares.

    Args:
        template (RegisterTemplate): The template to serialize.

    Returns:
        dict[str, Any]: The register-template section; the global tier
        is present when it declares a register.
    """
    per_code_block: dict[str, Any] = {
        RESERVED_DATA_QREG_KEY: _template_entry_to_dict(template.per_code_block.data_qreg),
        **_template_tier_to_dict(template.per_code_block),
    }
    section: dict[str, Any] = {"per_code_block": per_code_block}
    tier_globals = _template_tier_to_dict(template.globals)
    if tier_globals:
        section["global"] = tier_globals
    return section


# Operations

def _operations_to_dict(operations: Mapping[str, OperationSet]) -> dict[str, Any]:
    """Return the operations section one operation-set mapping declares.

    Args:
        operations (Mapping[str, OperationSet]): The document's
            operation sets, by operations key.

    Returns:
        dict[str, Any]: The operations section, carrying one container
        per set holding a variant.
    """
    return {
        key: operation_set.to_dict()
        for key, operation_set in operations.items() if operation_set
    }


def _variant_paths(operations: Mapping[str, OperationSet]) -> dict[int, str]:
    """Return the document path of each registered variant, keyed by variant identity.

    Args:
        operations (Mapping[str, OperationSet]): The document's
            operation sets, by operations key.

    Returns:
        dict[int, str]: The path the serialized form carries each
        registered variant at, by ``id`` of the variant.

    Raises:
        TypeError: If an operation set matches no archetype.
    """
    paths: dict[int, str] = {}

    def record(group: VariantGroup, path: str) -> None:
        for name, variant in group.variants.items():
            paths[id(variant)] = f"{path}.variants.{name}"

    for key, operation_set in operations.items():
        base = f"operations.{key}"
        if isinstance(operation_set, VariantGroup):
            record(operation_set, base)
        elif isinstance(operation_set, _KeyedOperationSet):
            for group_key, group in operation_set.entries.items():
                record(group, f"{base}.{_serialized_key(group_key)}")
        elif isinstance(operation_set, _LogicalAddressingSet):
            for address, by_signature in operation_set.entries.items():
                for index, group in enumerate(by_signature.values()):
                    record(group, f"{base}.{_serialized_key(address)}[{index}]")
        else:
            raise TypeError(f"operation set {type(operation_set).__name__} matches no archetype")
    return paths


# Error-correction cycles

def _ref_to_dict(value: object) -> Any:
    """Return one field value with a parametric reference in its raw wire form.

    Args:
        value (object): The stored value, a reference or a literal.

    Returns:
        Any: The reference node, or the literal unchanged.
    """
    return {"ref": value.path} if isinstance(value, ParametricRef) else value


def _ec_cycle_to_dict(variant: ECCycleVariant) -> dict[str, Any]:
    """Return one cycle variant as its serialized body.

    Args:
        variant (ECCycleVariant): The variant to serialize.

    Returns:
        dict[str, Any]: The cycle body, ready to sit under the
        variant's name in the section's ``variants`` map.
    """
    body: dict[str, Any] = {}
    if variant.description is not None:
        body["description"] = variant.description
    if variant.fault_tolerant is not None:
        body["fault_tolerant"] = variant.fault_tolerant
    if variant.references:
        body["references"] = [reference.key for reference in variant.references]
    steps: list[dict[str, Any]] = []
    for step in variant.steps:
        entry: dict[str, Any] = {"measurement": step.measurement.name}
        if step.repeat != 1:
            entry["repeat"] = _ref_to_dict(step.repeat)
        steps.append(entry)
    body["steps"] = steps
    if variant.repeat != 1:
        body["repeat"] = _ref_to_dict(variant.repeat)
    return body


def _ec_cycles_to_dict(cycles: VariantGroup[ECCycleVariant]) -> dict[str, Any]:
    """Return the error-correction-cycle section one cycle group declares.

    Args:
        cycles (VariantGroup[ECCycleVariant]): The document's cycle
            variants.

    Returns:
        dict[str, Any]: The section's default/variants container, empty
        while the group holds no variant.
    """
    if not cycles.variants:
        return {}
    return {
        "default": cycles.default.name,
        "variants": {
            name: _ec_cycle_to_dict(variant) for name, variant in cycles.variants.items()
        },
    }


# Decoders

def _tag_value_to_dict(value: object) -> Any:
    """Return one decoder-tag value in its wire form.

    Args:
        value (object): The stored value: an entry list, whose entries
            may be references, or a whole-value reference.

    Returns:
        Any: The reference node, or the entry list with each
        referencing entry in its raw wire form.
    """
    if isinstance(value, ParametricRef):
        return _ref_to_dict(value)
    return [_ref_to_dict(entry) for entry in value]


def _decoder_tag_to_dict(tag: DecoderTag) -> dict[str, Any]:
    """Return one decoder tag as its serialized anchor map.

    Args:
        tag (DecoderTag): The tag to serialize.

    Returns:
        dict[str, Any]: The anchor map: the source-anchored values and,
        when the tag carries them, the per-variant overrides.
    """
    anchors: dict[str, Any] = {
        source.value: _tag_value_to_dict(value) for source, value in tag.by_source.items()
    }
    if tag.overrides:
        anchors[_DECODER_OVERRIDE_KEY] = {
            variant.name: {
                register.name: _tag_value_to_dict(value)
                for register, value in by_register.items()
            }
            for variant, by_register in tag.overrides.items()
        }
    return anchors


def _decoder_entry_to_dict(entry: DecoderEntry) -> dict[str, Any]:
    """Return one decoder declaration as its serialized config body.

    Args:
        entry (DecoderEntry): The declaration to serialize.

    Returns:
        dict[str, Any]: The config body; an entry declaring neither
        parameters nor tags serializes as an empty body.
    """
    body: dict[str, Any] = {}
    if entry.parameters:
        body[_DECODER_PARAMETERS_KEY] = copy.deepcopy(dict(entry.parameters))
    for tag in entry.tags:
        body[tag.name] = _decoder_tag_to_dict(tag)
    return body


def _decoder_config_to_dict(entries: Mapping[str, DecoderEntry]) -> dict[str, Any]:
    """Return the decoder-config section one decoder mapping declares.

    Args:
        entries (Mapping[str, DecoderEntry]): The document's decoder
            declarations, by slug.

    Returns:
        dict[str, Any]: The decoder-config section.
    """
    return {slug: _decoder_entry_to_dict(entry) for slug, entry in entries.items()}


# Qubit layout

def _cell_complex_to_dict(complex_: CellComplex) -> dict[str, Any]:
    """Return one cell complex as its serialized section.

    Args:
        complex_ (CellComplex): The complex to serialize.

    Returns:
        dict[str, Any]: The cell-complex section; the faces are present
        when the complex declares them.
    """
    section: dict[str, Any] = {
        "num_vertices": complex_.num_vertices,
        "edges": [list(edge) for edge in complex_.edges],
    }
    if complex_.faces:
        faces: list[dict[str, Any]] = []
        for face in complex_.faces:
            body: dict[str, Any] = {"vertices": list(face.vertices)}
            if face.color is not None:
                body["color"] = face.color
            faces.append(body)
        section["faces"] = faces
    return section


def _embedding_to_dict(embedding: Embedding) -> dict[str, Any]:
    """Return one embedding as its serialized section.

    Args:
        embedding (Embedding): The embedding to serialize.

    Returns:
        dict[str, Any]: The embedding section.
    """
    return {
        "dimension": embedding.dimension,
        "coordinate_type": embedding.coordinate_type,
        "vertex_coordinates": [
            list(coordinate) for coordinate in embedding.vertex_coordinates
        ],
    }


def _placement_to_dict(placement: CellPlacement | CoordinatePlacement) -> dict[str, Any]:
    """Return one register placement as its serialized entry.

    Args:
        placement (CellPlacement | CoordinatePlacement): The placement
            to serialize.

    Returns:
        dict[str, Any]: The placement entry.
    """
    if isinstance(placement, CellPlacement):
        return {"cell": placement.cell.value, "mapping": list(placement.mapping)}
    return {"coordinates": [list(coordinate) for coordinate in placement.coordinates]}


def _qubit_layout_to_dict(layout: QubitLayout) -> dict[str, Any]:
    """Return the qubit-layout section one layout declares.

    Args:
        layout (QubitLayout): The layout to serialize.

    Returns:
        dict[str, Any]: The qubit-layout section, carrying the fields
        the layout sets.
    """
    section: dict[str, Any] = {}
    if layout.tiling_type is not None:
        section["tiling_type"] = layout.tiling_type
    if layout.topology is not None:
        section["topology"] = layout.topology
    if layout.cell_complex is not None:
        section["cell_complex"] = _cell_complex_to_dict(layout.cell_complex)
    if layout.embedding is not None:
        section["embedding"] = _embedding_to_dict(layout.embedding)
    if layout.qubit_placement:
        section["qubit_placement"] = {
            entry.name: _placement_to_dict(placement)
            for entry, placement in layout.qubit_placement.items()
        }
    return section


# Bibliography and provenance

def _reference_to_dict(reference: Reference) -> dict[str, Any]:
    """Return one bibliography entry as its serialized entry.

    Args:
        reference (Reference): The entry to serialize.

    Returns:
        dict[str, Any]: The bibliography entry, carrying the fields it
        sets.
    """
    return {
        name: getattr(reference, name) for name in _REFERENCE_FIELDS
        if getattr(reference, name) is not None
    }


def _properties_to_dict(
        properties: Properties | None, references: Sequence[Reference]) -> dict[str, Any]:
    """Return the properties section one metadata object and bibliography declare.

    Args:
        properties (Properties | None): The document's provenance
            metadata.
        references (Sequence[Reference]): The document's bibliography,
            in registration order.

    Returns:
        dict[str, Any]: The properties section, empty when neither the
        metadata nor the bibliography carries content.
    """
    section: dict[str, Any] = {}
    if properties is not None:
        for name in _PROPERTIES_FIELDS:
            value = getattr(properties, name)
            if value is None:
                continue
            section[name] = list(value) if isinstance(value, tuple) else value
        section.update(copy.deepcopy(dict(properties.extra)))
    if references:
        section[_BIBLIOGRAPHY_KEY] = [
            _reference_to_dict(reference) for reference in references
        ]
    return section
