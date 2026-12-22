"""Load, save, gate, stamp, and copy contracts for QECXDocument persistence."""
from __future__ import annotations

import copy
import dataclasses
import io
import json
import zipfile
from collections.abc import Callable, Iterator
from importlib import metadata
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from qiskit import QuantumCircuit

from qecx import (
    QECXDocument,
    QECXLoadError,
    QECXValidationFailedError,
    dump_qecx,
    qecx_creator,
)
from qecx.io._parse import _binary_matrix
from qecx.io._serialize import (
    _CODE_MATRIX_PAYLOADS,
    _EMISSION_INDENT,
    _dense_emitted_size,
    _matrix_to_wire,
    _payload_dispositions,
    _sparse_emitted_size,
)
from qecx.io._write_pipeline import _json_text
from qecx.model import (
    CheckFrame,
    DecoderEntry,
    OperationVariant,
    PauliProductOperator,
    ResetVariant,
    StatePreparationVariant,
    SyndromeCregDecl,
    SyndromeSource,
    TransversalReadoutCregDecl,
)

from .conftest import (
    BROKEN_DIR,
    FIXTURES_DIR,
    STEANE_ARCHIVE,
    TRIVIAL_DIR,
    VALID_DIR,
    VALID_FIXTURE_FILES,
    SampleFormatFeatures,
    ancilla_register_entry,
    build_document,
    feature_version,
    listing_required_features,
    load_schema,
    make_state_preparation_variant,
    readouts_variant,
)

# The payload name addressing a whole element, the name addressing the
# properties section's bibliography, and the member every archive carries its
# document in.
_WHOLE_ELEMENT = "."
_BIBLIOGRAPHY_PAYLOAD = "references"
_MANIFEST_MEMBER = "manifest.json"

# The variant name the dangling-default mutations write into a group's default.
_DANGLING_DEFAULT = "no_such_variant"

# Feature names no feature table holds, neither a part of the other.
_UNKNOWN_FEATURE = "unknown_feature"
_SECOND_UNKNOWN_FEATURE = "feature_of_a_later_version"

# The steane fixture in both envelopes: the same document written fully inline
# and as an archive placing every circuit in its own member.
_TEXT_SOURCE = VALID_DIR / "steane_7_1_3.qecx"
_ARCHIVE_SOURCE = STEANE_ARCHIVE

# Members the writer's grammar generates for the steane fixture's payloads:
# one per code field, one per circuit, one per element the vocabulary gives no
# leaf of its own (the cycle variants), and one for the bibliography.
_GENERATED_CODE_MEMBERS = frozenset({
    "code/H_X.json",
    "code/H_Z.json",
    "code/logical_operators_X.txt",
    "code/logical_operators_Z.txt",
})
_GENERATED_QASM_MEMBERS = frozenset({
    "circuits/state_preparation_0_non_ft.qasm",
    "circuits/reset_0_non_ft.qasm",
    "circuits/data_measurement_Z_direct.qasm",
    "circuits/logical_gates_h_0_transversal.qasm",
    "circuits/logical_gates_s_0_transversal.qasm",
    "circuits/logical_gates_cx_0_transversal.qasm",
    "circuits/syndrome_measurement_non_ft.qasm",
})
_BIBLIOGRAPHY_MEMBER = "references.json"
_STEANE_EXTERNAL_MEMBERS = _GENERATED_CODE_MEMBERS | frozenset({
    "cycles/non_ft.json", "cycles/repeated_non_ft.json", _BIBLIOGRAPHY_MEMBER})

# The member a properties section stands in as a whole, the coarse form no
# layout mode places.
_PROPERTIES_MEMBER = "properties.json"

# The one steane payload above the default threshold, its largest circuit,
# under the name the grammar generates and the name the archive fixture stores
# it as; the fixture's bibliography stays below the threshold.
_LARGE_QASM_GENERATED = "circuits/syndrome_measurement_non_ft.qasm"
_LARGE_QASM_RECORDED = "circuits/syndrome_non_ft.qasm"
_LARGE_GENERATED_MEMBERS = frozenset({_LARGE_QASM_GENERATED})
_LARGE_RECORDED_MEMBERS = frozenset({_LARGE_QASM_RECORDED})

# The member an added state-preparation variant is externalized to.
_ADDED_QASM_MEMBER = "circuits/state_preparation_0_added.qasm"

# A decoder parameter block above the default threshold, and the member the
# decoder declaring it is externalized to.
_OVERSIZED_PARAMETERS = {"edge_weights": [0.125] * 200}
_ADDED_DECODER_MEMBER = "decoders/pymatching.json"

# A text fixture carrying a qubit layout and decoders, which the steane
# fixtures do not, and a bibliography above the default threshold; the member
# each of its layout payloads is externalized to, a threshold every one of
# them crosses, and the member its first bibliography entry is externalized to.
_LAYOUT_SOURCE = VALID_DIR / "color_488_d5.qecx"
_LAYOUT_LEAF_MEMBERS = {
    "cell_complex.edges": "layout/edges.json",
    "cell_complex.faces": "layout/faces.json",
    "embedding.vertex_coordinates": "layout/vertex_coordinates.json",
    "qubit_placement": "layout/qubit_placement.json",
}
_LAYOUT_THRESHOLD_BYTES = 128
_FIRST_REFERENCE_MEMBER = "references/bombin_martin_delgado_2006.json"

# A member holding the X logical operators as JSON, the payload whose member
# the grammar names with the ".txt" suffix.
_JSON_OPERATOR_MEMBER = "code/logical_operators_X.json"

# The operations keyed by target state, and the member-name token of each
# target-state character spelled out rather than kept.
_STATE_KEYED_OPERATIONS = ("state_preparation", "reset")
_SPELLED_STATE_CHARACTERS = {"+": "plus", "-": "minus"}

# The members "external" writes every layout-fixture payload outside the
# circuits directory to: the code's fields, the layout's leaves, the
# bibliography, and one per element the vocabulary gives no leaf of its own.
_LAYOUT_EXTERNAL_MEMBERS = _GENERATED_CODE_MEMBERS | frozenset({
    *_LAYOUT_LEAF_MEMBERS.values(),
    "cycles/single_sequential.json",
    "cycles/repeated_sequential.json",
    "cycles/single_parallel.json",
    "cycles/repeated_parallel.json",
    "cycles/steane.json",
    "cycles/knill.json",
    "decoders/chromobius.json",
    "decoders/tesseract.json",
    _BIBLIOGRAPHY_MEMBER,
})

# A shipped fixture storing its parity-check matrices in the sparse wire form,
# and the members it holds them in.
_SPARSE_MATRIX_SOURCE = VALID_DIR / "color_488_d7.qecx"
_SPARSE_MATRIX_MEMBERS = ("code/H_X.json", "code/H_Z.json")

# Shape of the matrices the wire-form sweep runs over, wide enough for the two
# forms to cross while a row's set entries grow from none to a full row.
_SWEEP_SHAPE = (8, 16)

# Every shipped fixture: the real-code valid set and the trivial
# surface-coverage set.
_SHIPPED_FIXTURES = sorted(
    [*VALID_FIXTURE_FILES, *TRIVIAL_DIR.glob("*.qecx")])


def _members(target: Path) -> frozenset[str] | None:
    """The written document's members without the manifest, or None for one written as text."""
    if not zipfile.is_zipfile(target):
        return None
    with zipfile.ZipFile(target) as archive:
        return frozenset(archive.namelist()) - {_MANIFEST_MEMBER}


def _string_characters(value: object) -> set[str]:
    """The characters of every string a parsed JSON value holds, keys included."""
    if isinstance(value, str):
        return set(value)
    if isinstance(value, dict):
        return set().union(*(_string_characters(key) | _string_characters(item) for key, item in value.items()))
    if isinstance(value, list):
        return set().union(*(_string_characters(item) for item in value))
    return set()


def _written_texts(target: Path) -> list[bytes]:
    """The bytes of every text a written document holds: the file itself, or each archive member."""
    if not zipfile.is_zipfile(target):
        return [target.read_bytes()]
    with zipfile.ZipFile(target) as archive:
        return [archive.read(name) for name in archive.namelist()]


def _manifest(target: Path) -> dict:
    """The document a written archive carries, its externalized values still standing as references."""
    with zipfile.ZipFile(target) as archive:
        return json.loads(archive.read(_MANIFEST_MEMBER))


def _references_in(node: object, path: str = "") -> Iterator[tuple[str, str]]:
    """Every reference one manifest holds, as the document path it stands at and the member it names."""
    if isinstance(node, dict):
        if "$ref" in node:
            yield path, node["$ref"]
            return
        for key, value in node.items():
            yield from _references_in(value, f"{path}.{key}" if path else key)
    elif isinstance(node, list):
        for index, item in enumerate(node):
            yield from _references_in(item, f"{path}[{index}]")


def _member_text(value: object, member: str) -> str:
    """One externalized value as its member content, emitted as the member name calls for."""
    if member.endswith(".txt"):
        return "".join(f"{line}\n" for line in value)
    return json.dumps(value, indent=2) + "\n"


def _archive_placing(tmp_path: Path, node: tuple[str | int, ...], member: str) -> Path:
    """An archive of the layout fixture holding the value at ``node`` in ``member``."""
    content = json.loads(_LAYOUT_SOURCE.read_text(encoding="utf-8"))
    owner: object = content
    for key in node[:-1]:
        owner = owner[key]
    value = owner[node[-1]]
    owner[node[-1]] = {"$ref": member}
    target = tmp_path / "built.qecx"
    with zipfile.ZipFile(target, "w") as archive:
        archive.writestr(_MANIFEST_MEMBER, json.dumps(content, indent=2) + "\n")
        archive.writestr(member, _member_text(value, member))
    return target


_ARCHIVE_MEMBERS = _members(_ARCHIVE_SOURCE)


def _assert_code_identity(doc: QECXDocument, steane: dict) -> None:
    """Assert the document exposes the steane fixture's code name, type, and physical-qubit count."""
    code = steane["code"]
    assert (doc.code_name, doc.code_type, doc.code_data.n) == (code["name"], code["code_type"], code["n"])


def _orthogonality_broken(steane: dict) -> dict:
    """A deep copy of the steane dict whose only violation is CSS non-orthogonality."""
    data = copy.deepcopy(steane)
    data["code"]["H_X"][0][4] ^= 1
    return data


def _cycle_default_dangling(steane: dict) -> dict:
    """A deep copy of the steane dict whose cycle-section default names no variant."""
    data = copy.deepcopy(steane)
    data["error_correction_cycle"]["default"] = _DANGLING_DEFAULT
    return data


def _preparation_default_dangling(steane: dict) -> dict:
    """A deep copy of the steane dict whose |0> preparation group's default names no variant."""
    data = copy.deepcopy(steane)
    data["operations"]["state_preparation"]["0"]["default"] = _DANGLING_DEFAULT
    return data


def _gate_group_default_dangling(steane: dict) -> dict:
    """A deep copy of the steane dict whose s-gate operand group's default names no variant."""
    data = copy.deepcopy(steane)
    data["operations"]["logical_gates"]["s"][0]["default"] = _DANGLING_DEFAULT
    return data


# The two group kinds carrying a default: the mutation writing a dangling one,
# the document path of the default, and the rule the engine reports it under.
_DANGLING_DEFAULT_GROUPS = [
    pytest.param(
        _cycle_default_dangling, "error_correction_cycle.default", "ECC_DEFAULT_REF",
        id="error_correction_cycle"),
    pytest.param(
        _preparation_default_dangling, "operations.state_preparation.0.default",
        "COMP_DEFAULT_REF", id="state_preparation"),
    pytest.param(
        _gate_group_default_dangling, "operations.logical_gates.s[0].default",
        "COMP_DEFAULT_REF", id="logical_gates_indexed"),
]


def _swept_matrix(weight: int) -> NDArray[np.uint8]:
    """A matrix of ``_SWEEP_SHAPE`` whose rows each set ``weight`` entries, every row one column on."""
    rows, columns = _SWEEP_SHAPE
    matrix = np.zeros(_SWEEP_SHAPE, dtype=np.uint8)
    for row in range(rows):
        matrix[row, [(row + index) % columns for index in range(weight)]] = 1
    return matrix


def _sparse_form(matrix: NDArray[np.uint8]) -> dict[str, object]:
    """One matrix in the format's sparse wire form: the set columns of each row, and the shape."""
    return {
        "rows": [[int(column) for column in np.nonzero(row)[0]] for row in matrix],
        "shape": list(matrix.shape),
    }


def _emitted_length(value: object) -> int:
    """The length of the JSON text one wire value is written as, its closing newline aside."""
    return len(_json_text(value)) - 1


def _fixture_matrices() -> list[NDArray[np.uint8]]:
    """Every binary matrix the shipped fixtures' code sections carry, densely reconstructed."""
    matrices: list[NDArray[np.uint8]] = []
    for path in _SHIPPED_FIXTURES:
        section = QECXDocument.load(path).to_dict()["code"]
        matrices.extend(
            _binary_matrix(section[field], section["n"])
            for field in sorted(_CODE_MATRIX_PAYLOADS) if field in section)
    return matrices


def _crossing_weight() -> int:
    """The lowest row weight the sweep's matrices are emitted densely at."""
    dense = [
        weight for weight in range(_SWEEP_SHAPE[1] + 1)
        if not isinstance(_matrix_to_wire(_swept_matrix(weight)), dict)
    ]
    return min(dense)


# ---------------------------------------------------------------------------
# Loading family
# ---------------------------------------------------------------------------


def test_load_archive_exposes_code_identity(steane_qecx_dict: dict) -> None:
    """Loading the archive exposes the code's name, type, and physical-qubit count."""
    _assert_code_identity(QECXDocument.load(_ARCHIVE_SOURCE), steane_qecx_dict)


def test_load_detects_container_regardless_of_file_name(
        steane_qecx_dict: dict, tmp_path: Path) -> None:
    """The loader detects the container from content, not the name: archive bytes load under any suffix."""
    misleading = tmp_path / "document.json"
    misleading.write_bytes(_ARCHIVE_SOURCE.read_bytes())
    _assert_code_identity(QECXDocument.load(misleading), steane_qecx_dict)
    _assert_code_identity(QECXDocument.load(_TEXT_SOURCE), steane_qecx_dict)


@pytest.mark.parametrize("source", [_TEXT_SOURCE, _ARCHIVE_SOURCE], ids=["inline", "archive"])
def test_load_reads_an_in_memory_stream(steane_qecx_dict: dict, source: Path) -> None:
    """load reads a document from an io.BytesIO, in either container."""
    _assert_code_identity(QECXDocument.load(io.BytesIO(source.read_bytes())), steane_qecx_dict)


def test_loads_reconstructs_from_inline_text(steane_qecx_dict: dict) -> None:
    """loads reconstructs a document exposing the code identity from inline JSON text."""
    _assert_code_identity(QECXDocument.loads(json.dumps(steane_qecx_dict)), steane_qecx_dict)


def test_from_dict_reconstructs_from_dict(steane_qecx_dict: dict) -> None:
    """from_dict reconstructs a document exposing the code identity from a parsed dict."""
    _assert_code_identity(QECXDocument.from_dict(steane_qecx_dict), steane_qecx_dict)


def test_load_family_entry_points_converge(steane_qecx_dict: dict) -> None:
    """load, loads, and from_dict converge on an equal document for the same code."""
    by_path = QECXDocument.load(VALID_DIR / "steane_7_1_3.qecx")
    by_dict = QECXDocument.from_dict(steane_qecx_dict)
    by_text = QECXDocument.loads(json.dumps(steane_qecx_dict))
    assert by_dict == by_path
    assert by_text == by_path


def test_from_dict_leaves_input_unmodified(steane_qecx_dict: dict) -> None:
    """from_dict does not mutate the dict handed to it."""
    before = copy.deepcopy(steane_qecx_dict)
    QECXDocument.from_dict(steane_qecx_dict)
    assert steane_qecx_dict == before


def test_inline_and_archive_forms_compare_equal() -> None:
    """The same code loaded inline and as an archive compares equal."""
    inline = QECXDocument.load(_TEXT_SOURCE)
    archive = QECXDocument.load(_ARCHIVE_SOURCE)
    assert inline == archive


@pytest.mark.parametrize(
    ("source", "circuit_members"),
    [(_TEXT_SOURCE, frozenset()), (_ARCHIVE_SOURCE, _ARCHIVE_MEMBERS)],
    ids=lambda value: value.name if isinstance(value, Path) else None)
def test_load_records_a_disposition_for_every_payload(
        source: Path, circuit_members: frozenset[str]) -> None:
    """Loading records where every payload sat: its member path when externalized, False when inline."""
    doc = QECXDocument.load(source)
    circuits = [
        payloads for element, payloads in doc.externalized.items()
        if isinstance(element, OperationVariant)
    ]
    assert len(circuits) == len(_GENERATED_QASM_MEMBERS)
    assert all(set(payloads) == {"qasm"} for payloads in circuits)
    assert {payloads["qasm"] for payloads in circuits} - {False} == circuit_members
    assert doc.externalized[doc.code_data] == {
        "H_X": False, "H_Z": False, "logical_operators.X": False, "logical_operators.Z": False}
    assert doc.externalized[doc.properties] == {_BIBLIOGRAPHY_PAYLOAD: False}


def test_inline_load_records_the_elements_holding_no_payload_of_their_own() -> None:
    """A text document records every cycle, decoder, and bibliography entry as a whole, inline."""
    doc = QECXDocument.load(_LAYOUT_SOURCE)
    whole = [
        *doc.error_correction_cycles.values(), *doc.decoder_config.values(), *doc.references]
    assert all(doc.externalized[element] == {_WHOLE_ELEMENT: False} for element in whole)


# One node of every kind a document may stand a reference at: a leaf, a node
# enclosing leaves, an element the vocabulary gives no leaf of its own, and the
# coarse form of an element that has one.
_RECORDED_NODES: list[tuple[tuple[str | int, ...], str, Callable[[QECXDocument], object], str]] = [
    (("code", "logical_operators", "X"), "code/logical_operators_X.txt",
     lambda doc: doc.code_data, "logical_operators.X"),
    (("code", "logical_operators"), "code/logical_operators.json",
     lambda doc: doc.code_data, "logical_operators"),
    (("qubit_layout", "qubit_placement"), "layout/qubit_placement.json",
     lambda doc: doc.qubit_layout, "qubit_placement"),
    (("qubit_layout", "cell_complex"), "layout/cell_complex.json",
     lambda doc: doc.qubit_layout, "cell_complex"),
    (("qubit_layout", "embedding"), "layout/embedding.json",
     lambda doc: doc.qubit_layout, "embedding"),
    (("error_correction_cycle", "variants", "single_sequential"), "cycles/single_sequential.json",
     lambda doc: doc.error_correction_cycles["single_sequential"], _WHOLE_ELEMENT),
    (("decoder_config", "chromobius"), "decoders/chromobius.json",
     lambda doc: doc.decoder_config["chromobius"], _WHOLE_ELEMENT),
    (("properties", "references", 0), _FIRST_REFERENCE_MEMBER,
     lambda doc: doc.references[0], _WHOLE_ELEMENT),
    (("properties", "references"), _BIBLIOGRAPHY_MEMBER,
     lambda doc: doc.properties, _BIBLIOGRAPHY_PAYLOAD),
    (("properties",), _PROPERTIES_MEMBER, lambda doc: doc.properties, _WHOLE_ELEMENT),
]


@pytest.mark.parametrize(
    ("node", "member", "element", "payload"), _RECORDED_NODES,
    ids=[member for _, member, _, _ in _RECORDED_NODES])
def test_load_records_the_node_a_reference_stands_at(
        tmp_path, node: tuple[str | int, ...], member: str,
        element: Callable[[QECXDocument], object], payload: str) -> None:
    """A reference records the payload it stands at, whatever its granularity, and preserve writes it back there."""
    doc = QECXDocument.load(_archive_placing(tmp_path, node, member))
    assert doc.externalized[element(doc)][payload] == member
    target = tmp_path / "resaved.qecx"
    doc.save(target)
    assert member in _members(target)
    assert QECXDocument.load(target) == doc


def test_a_recorded_member_is_re_saved_in_the_encoding_its_own_name_calls_for(tmp_path) -> None:
    """A payload stored under a suffix other than its generated one is re-saved in that member's encoding."""
    source = _archive_placing(tmp_path, ("code", "logical_operators", "X"), _JSON_OPERATOR_MEMBER)
    doc = QECXDocument.load(source)
    target = tmp_path / "resaved.qecx"
    doc.save(target)
    assert _members(target) == frozenset({_JSON_OPERATOR_MEMBER})
    assert QECXDocument.load(target) == doc


def test_every_shipped_reference_stands_at_a_payload() -> None:
    """Every reference of every shipped archive stands at a payload of the vocabulary, naming the ones that do not."""
    unaddressed: dict[str, str] = {}
    for archive in sorted(FIXTURES_DIR.rglob("*.qecx")):
        # QECX_BAD_ARCHIVE holds no ZIP to open.
        if not zipfile.is_zipfile(archive):
            continue
        with zipfile.ZipFile(archive) as opened:
            # QECX_MANIFEST_MISSING holds no document to walk.
            if _MANIFEST_MEMBER not in opened.namelist():
                continue
            manifest = json.loads(opened.read(_MANIFEST_MEMBER))
        references = dict(_references_in(manifest))
        dispositions = _payload_dispositions(manifest, references)
        unaddressed.update({
            f"{archive.name}:{path}": member for path, member in references.items()
            if path not in dispositions})
    assert unaddressed == {}


# ---------------------------------------------------------------------------
# Validation gate
# ---------------------------------------------------------------------------


def test_load_raises_on_error_severity_findings() -> None:
    """A document with error findings raises QECXValidationFailedError carrying them."""
    with pytest.raises(QECXValidationFailedError) as exc:
        QECXDocument.load(BROKEN_DIR / "MULTIPLE_VIOLATIONS.qecx")
    assert exc.value.findings
    assert any(finding.severity == "error" for finding in exc.value.findings)


def test_from_dict_validate_true_raises_on_semantic_violation(steane_qecx_dict: dict) -> None:
    """validate=True raises QECXValidationFailedError for a semantic-only violation."""
    with pytest.raises(QECXValidationFailedError) as exc:
        QECXDocument.from_dict(_orthogonality_broken(steane_qecx_dict))
    assert any(finding.rule_id == "CSS_ORTHOGONALITY" for finding in exc.value.findings)


def test_from_dict_validate_false_skips_semantic_gate(steane_qecx_dict: dict) -> None:
    """validate=False loads a document that the rule engine rejects, skipping only the document-level gate."""
    data = copy.deepcopy(steane_qecx_dict)
    prep_groups = data["operations"]["state_preparation"]
    prep_groups["00"] = prep_groups.pop("0")
    with pytest.raises(QECXValidationFailedError):
        QECXDocument.from_dict(data)
    doc = QECXDocument.from_dict(data, validate=False)
    _assert_code_identity(doc, steane_qecx_dict)


@pytest.mark.parametrize(("break_default", "path", "rule_id"), _DANGLING_DEFAULT_GROUPS)
def test_dangling_group_default_fails_every_load(
        steane_qecx_dict: dict, break_default: Callable[[dict], dict], path: str,
        rule_id: str) -> None:
    """A group default naming no variant is an error finding, and under validate=False a QECXLoadError naming it."""
    data = break_default(steane_qecx_dict)
    with pytest.raises(QECXValidationFailedError) as validated:
        QECXDocument.from_dict(data)
    assert (rule_id, path, "error") in [
        (finding.rule_id, finding.path, finding.severity)
        for finding in validated.value.findings]
    with pytest.raises(QECXLoadError) as loaded:
        QECXDocument.from_dict(data, validate=False)
    assert path in str(loaded.value)
    assert _DANGLING_DEFAULT in str(loaded.value)


def test_a_group_omitting_its_default_fails_every_load(steane_qecx_dict: dict) -> None:
    """A group with no default key is a schema error, and under validate=False a QECXLoadError naming the group."""
    data = copy.deepcopy(steane_qecx_dict)
    del data["error_correction_cycle"]["default"]
    with pytest.raises(QECXValidationFailedError) as validated:
        QECXDocument.from_dict(data)
    assert any(finding.severity == "error" for finding in validated.value.findings)
    with pytest.raises(QECXLoadError) as loaded:
        QECXDocument.from_dict(data, validate=False)
    assert "error_correction_cycle declares no default variant" in str(loaded.value)


def _load_from_file(data: dict, directory: Path, validate: bool) -> QECXDocument:
    """Load ``data`` through QECXDocument.load from an inline JSON file in ``directory``."""
    source = directory / "document.qecx"
    source.write_text(json.dumps(data), encoding="utf-8")
    return QECXDocument.load(source, validate=validate)


def _load_from_text(data: dict, directory: Path, validate: bool) -> QECXDocument:
    """Load ``data`` through QECXDocument.loads from its inline JSON text."""
    return QECXDocument.loads(json.dumps(data), validate=validate)


def _load_from_dict(data: dict, directory: Path, validate: bool) -> QECXDocument:
    """Load ``data`` through QECXDocument.from_dict."""
    return QECXDocument.from_dict(data, validate=validate)


# The typed entry points of the loading family.
_TYPED_LOADERS = [
    pytest.param(_load_from_file, id="load"),
    pytest.param(_load_from_text, id="loads"),
    pytest.param(_load_from_dict, id="from_dict"),
]


@pytest.mark.parametrize("load", _TYPED_LOADERS)
def test_unknown_required_feature_fails_a_validating_load(
        steane_qecx_dict: dict, tmp_path: Path, load: Callable[[dict, Path, bool], QECXDocument]) -> None:
    """A validating typed load of a document requiring an unknown feature raises QECXValidationFailedError naming the entry."""
    data = copy.deepcopy(steane_qecx_dict)
    data["required_features"] = [_UNKNOWN_FEATURE]
    with pytest.raises(QECXValidationFailedError) as validated:
        load(data, tmp_path, True)
    assert ("REQUIRED_FEATURES_KNOWN", "required_features[0]", "error") in [
        (finding.rule_id, finding.path, finding.severity) for finding in validated.value.findings]


@pytest.mark.parametrize("load", _TYPED_LOADERS)
def test_unknown_required_feature_fails_a_load_without_validation(
        steane_qecx_dict: dict, tmp_path: Path, load: Callable[[dict, Path, bool], QECXDocument]) -> None:
    """A typed load with validate=False of a document requiring unknown features raises QECXLoadError naming each of them."""
    data = copy.deepcopy(steane_qecx_dict)
    data["required_features"] = [_UNKNOWN_FEATURE, _SECOND_UNKNOWN_FEATURE]
    with pytest.raises(QECXLoadError) as loaded:
        load(data, tmp_path, False)
    # The reader needs the names to know which features it lacks; the wording is not locked.
    assert _UNKNOWN_FEATURE in str(loaded.value)
    assert _SECOND_UNKNOWN_FEATURE in str(loaded.value)


# Documents listing one known sample feature: (document fixture, listed feature). The color code uses
# the must-understand feature, so its complete list names it; the other two lists name known features
# but are not the document's complete list.
_KNOWN_REQUIRED_FEATURE_CASES = [
    pytest.param("color_code_qecx_dict", "must_understand", id="complete"),
    pytest.param("color_code_qecx_dict", "optional", id="used_optional_feature"),
    pytest.param("steane_qecx_dict", "must_understand", id="unused_feature"),
]


@pytest.mark.parametrize(("base", "listed"), _KNOWN_REQUIRED_FEATURE_CASES)
@pytest.mark.parametrize("load", _TYPED_LOADERS)
def test_known_required_feature_loads_without_validation(
        sample_format_features: SampleFormatFeatures, request: pytest.FixtureRequest, tmp_path: Path,
        load: Callable[[dict, Path, bool], QECXDocument], base: str, listed: str) -> None:
    """A typed load with validate=False reads a document whose ``required_features`` names only known features.

    The list need not be the document's complete list: the load equals that
    of the same document without the list.
    """
    source = request.getfixturevalue(base)
    feature = sample_format_features._asdict()[listed]
    data = copy.deepcopy(source)
    data["qec_version"] = feature_version(feature)
    data["required_features"] = [feature.name]
    assert load(data, tmp_path, False) == QECXDocument.from_dict(source, validate=False)


def test_unknown_required_feature_fails_a_validating_load_of_an_archive(tmp_path: Path) -> None:
    """A validating QECXDocument.load of an archive requiring an unknown feature raises QECXValidationFailedError."""
    source = listing_required_features(_ARCHIVE_SOURCE, tmp_path, [_UNKNOWN_FEATURE])
    with pytest.raises(QECXValidationFailedError) as validated:
        QECXDocument.load(source)
    assert ("REQUIRED_FEATURES_KNOWN", "required_features[0]", "error") in [
        (finding.rule_id, finding.path, finding.severity) for finding in validated.value.findings]


def test_unknown_required_feature_fails_a_load_of_an_archive_without_validation(tmp_path: Path) -> None:
    """QECXDocument.load with validate=False of an archive requiring an unknown feature raises QECXLoadError."""
    source = listing_required_features(_ARCHIVE_SOURCE, tmp_path, [_UNKNOWN_FEATURE])
    with pytest.raises(QECXLoadError):
        QECXDocument.load(source, validate=False)


# Present required_features values that are not lists of strings. The token "must_understand", bare or
# in a list, stands for the name of the sample must-understand feature, which the color code uses, so a
# parse that wraps a string into a list or reads a falsy value as an empty list would load the document.
_MISTYPED_REQUIRED_FEATURES = [
    pytest.param("must_understand", id="string"),
    pytest.param({}, id="object"),
    pytest.param(None, id="null"),
    pytest.param(["must_understand", 5], id="non_string_entry"),
]


def _listing_mistyped(source: dict, sample: SampleFormatFeatures, required: object) -> dict:
    """A copy of ``source`` declaring the sample features' version and listing ``required`` as its ``required_features``."""
    name = sample.must_understand.name
    data = copy.deepcopy(source)
    data["qec_version"] = feature_version(sample.must_understand)
    if isinstance(required, list):
        required = [name if entry == "must_understand" else entry for entry in required]
    elif required == "must_understand":
        required = name
    data["required_features"] = required
    return data


@pytest.mark.parametrize("required", _MISTYPED_REQUIRED_FEATURES)
@pytest.mark.parametrize("load", _TYPED_LOADERS)
def test_mistyped_required_features_fails_a_load_without_validation(
        sample_format_features: SampleFormatFeatures, color_code_qecx_dict: dict, tmp_path: Path,
        load: Callable[[dict, Path, bool], QECXDocument], required: object) -> None:
    """A typed load with validate=False raises QECXLoadError for a ``required_features`` that is not a list of strings."""
    data = _listing_mistyped(color_code_qecx_dict, sample_format_features, required)
    with pytest.raises(QECXLoadError):
        load(data, tmp_path, False)


@pytest.mark.parametrize("required", _MISTYPED_REQUIRED_FEATURES)
@pytest.mark.parametrize("load", _TYPED_LOADERS)
def test_mistyped_required_features_fails_a_validating_load(
        sample_format_features: SampleFormatFeatures, color_code_qecx_dict: dict, tmp_path: Path,
        load: Callable[[dict, Path, bool], QECXDocument], required: object) -> None:
    """A validating typed load reports a JSON_SCHEMA error at a ``required_features`` that is not a list of strings."""
    data = _listing_mistyped(color_code_qecx_dict, sample_format_features, required)
    with pytest.raises(QECXValidationFailedError) as validated:
        load(data, tmp_path, True)
    assert any(
        finding.rule_id == "JSON_SCHEMA" and finding.severity == "error"
        and (finding.path == "required_features" or finding.path.startswith("required_features."))
        for finding in validated.value.findings)


def test_from_dict_warns_for_warning_severity_finding(steane_qecx_dict: dict) -> None:
    """A warning-severity finding is emitted as a Python warning while the load succeeds."""
    data = copy.deepcopy(steane_qecx_dict)
    data["qec_version"] = "0.9"
    with pytest.warns(Warning):
        QECXDocument.from_dict(data)


@pytest.mark.parametrize("name", ["QECX_BAD_ARCHIVE.qecx", "QECX_MANIFEST_MISSING.qecx"])
def test_load_unresolvable_archive_raises_load_error(name: str) -> None:
    """An unparseable archive or a manifest-less archive raises QECXLoadError."""
    with pytest.raises(QECXLoadError):
        QECXDocument.load(BROKEN_DIR / name)


def test_load_missing_path_raises_file_not_found(tmp_path) -> None:
    """A path that names no file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        QECXDocument.load(tmp_path / "absent.qecx")


# ---------------------------------------------------------------------------
# Save, round-trip, and externalization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "layout", "force_archive", "expected"),
    [
        (_TEXT_SOURCE, "preserve", False, None),
        (_TEXT_SOURCE, "inline", False, None),
        (_TEXT_SOURCE, "inline", True, frozenset()),
        (_TEXT_SOURCE, "auto", False, _LARGE_GENERATED_MEMBERS),
        (_TEXT_SOURCE, "external", False, _GENERATED_QASM_MEMBERS | _STEANE_EXTERNAL_MEMBERS),
        (_ARCHIVE_SOURCE, "preserve", False, _ARCHIVE_MEMBERS),
        (_ARCHIVE_SOURCE, "inline", False, None),
        (_ARCHIVE_SOURCE, "auto", False, _LARGE_RECORDED_MEMBERS),
        (_ARCHIVE_SOURCE, "external", False, _ARCHIVE_MEMBERS | _STEANE_EXTERNAL_MEMBERS),
    ],
    ids=lambda value: value.name if isinstance(value, Path) else None)
def test_save_layout_modes_place_the_prescribed_members(
        tmp_path, source: Path, layout: str, force_archive: bool,
        expected: frozenset[str] | None) -> None:
    """Each mode reloads equal and places exactly its members; ``None`` expects the text envelope."""
    doc = QECXDocument.load(source)
    target = tmp_path / "saved"
    doc.save(target, layout=layout, force_archive=force_archive)
    assert QECXDocument.load(target) == doc
    assert _members(target) == expected


def test_layout_payloads_record_inline_and_externalize_under_auto(tmp_path) -> None:
    """A layout's leaves record inline in a text document and each becomes its own member above the threshold."""
    doc = QECXDocument.load(_LAYOUT_SOURCE)
    assert doc.externalized[doc.qubit_layout] == dict.fromkeys(_LAYOUT_LEAF_MEMBERS, False)
    target = tmp_path / "saved"
    doc.save(target, layout="auto", auto_threshold_bytes=_LAYOUT_THRESHOLD_BYTES)
    reloaded = QECXDocument.load(target)
    assert reloaded.externalized[reloaded.qubit_layout] == _LAYOUT_LEAF_MEMBERS
    assert reloaded == doc


def test_auto_externalizes_the_bibliography_and_keeps_the_metadata_in_the_manifest(tmp_path) -> None:
    """A bibliography above the threshold becomes its own member; the metadata around it stays in the manifest."""
    doc = QECXDocument.load(_LAYOUT_SOURCE)
    target = tmp_path / "saved"
    doc.save(target, layout="auto")
    members = _members(target)
    assert _BIBLIOGRAPHY_MEMBER in members
    assert _PROPERTIES_MEMBER not in members
    inline = json.loads(doc.dumps())["properties"]
    assert _manifest(target)["properties"] == {
        **inline, _BIBLIOGRAPHY_PAYLOAD: {"$ref": _BIBLIOGRAPHY_MEMBER}}
    reloaded = QECXDocument.load(target)
    assert reloaded.externalized[reloaded.properties] == {
        _BIBLIOGRAPHY_PAYLOAD: _BIBLIOGRAPHY_MEMBER}
    assert reloaded == doc


def test_hinting_a_bibliography_entry_places_it_beside_the_inline_properties(tmp_path) -> None:
    """An entry hinted inside a properties section recorded inline as a whole is written to its own member."""
    doc = QECXDocument.load(_LAYOUT_SOURCE)
    doc.set_externalization(doc.references[0], _WHOLE_ELEMENT, True)
    target = tmp_path / "saved"
    doc.save(target)
    assert _members(target) == frozenset({_FIRST_REFERENCE_MEMBER})
    reloaded = QECXDocument.load(target)
    assert reloaded.externalized[reloaded.references[0]] == {_WHOLE_ELEMENT: _FIRST_REFERENCE_MEMBER}
    assert reloaded == doc


@pytest.mark.parametrize(
    ("source", "expected"),
    [(_TEXT_SOURCE, None), (_ARCHIVE_SOURCE, _ARCHIVE_MEMBERS | {_ADDED_QASM_MEMBER})],
    ids=lambda value: value.name if isinstance(value, Path) else None)
def test_default_save_places_an_addition_in_the_prevailing_style(
        tmp_path, source: Path, expected: frozenset[str] | None) -> None:
    """An added payload stays inline in a document loaded inline and is externalized in one loaded as an archive."""
    doc = QECXDocument.load(source)
    doc.add_operation(make_state_preparation_variant(doc, name="added", state="0"))
    target = tmp_path / "saved"
    # Every payload counts as large, so only the prevailing style decides the addition.
    doc.save(target, auto_threshold_bytes=1)
    assert _members(target) == expected


def test_all_inline_archive_presents_as_a_text_document(tmp_path) -> None:
    """An archive holding no member records inline dispositions only, so the document it loads re-saves as text."""
    forced = tmp_path / "forced.qecx"
    original = QECXDocument.load(_ARCHIVE_SOURCE)
    original.save(forced, layout="inline", force_archive=True)
    reloaded = QECXDocument.load(forced)
    dispositions = [
        hint for payloads in reloaded.externalized.values() for hint in payloads.values()]
    assert len(dispositions) == sum(len(payloads) for payloads in original.externalized.values())
    assert set(dispositions) == {False}
    resaved = tmp_path / "resaved"
    reloaded.save(resaved)
    assert _members(resaved) is None


def test_auto_places_an_oversized_whole_element_in_its_own_member(tmp_path) -> None:
    """An element holding no payload of its own is thresholded whole: an oversized decoder becomes a member."""
    doc = QECXDocument.load(_TEXT_SOURCE)
    doc.add_decoder(DecoderEntry(slug="pymatching", parameters=_OVERSIZED_PARAMETERS))
    target = tmp_path / "saved"
    doc.save(target, layout="auto")
    reloaded = QECXDocument.load(target)
    assert _ADDED_DECODER_MEMBER in _members(target)
    assert (reloaded.externalized[reloaded.decoder_config["pymatching"]]
            == {_WHOLE_ELEMENT: _ADDED_DECODER_MEMBER})
    assert reloaded == doc


def test_external_places_a_member_per_payload_outside_the_circuits(tmp_path) -> None:
    """Under "external" every code field, layout leaf, and whole element of the layout fixture becomes a member."""
    doc = QECXDocument.load(_LAYOUT_SOURCE)
    target = tmp_path / "saved"
    doc.save(target, layout="external")
    placed = {name for name in _members(target) if not name.startswith("circuits/")}
    assert placed == _LAYOUT_EXTERNAL_MEMBERS
    assert QECXDocument.load(target) == doc


def _phase_flipped_preparation(
        doc: QECXDocument, source: str, target: str) -> StatePreparationVariant:
    """The default preparation of ``source`` followed by the logical Z of each logical qubit whose +/- character flips."""
    prepared = doc.state_preparations.default_for(source)
    circuit = prepared.circuit.copy()
    for logical_qubit, (before, after) in enumerate(zip(source, target)):
        if before != after:
            logical_z = doc.code_data.logical_operators_Z[logical_qubit].big_endian
            for qubit, pauli in enumerate(logical_z):
                if pauli == "Z":
                    circuit.z(qubit)
    return StatePreparationVariant(
        name="phase_flipped", circuit=circuit, registers=dict(prepared.registers),
        fault_tolerant=False, state=target)


@pytest.mark.parametrize(("source", "prepared_state", "added_state"), [
    pytest.param(VALID_DIR / "color_488_d5.qecx", "+", "-", id="single_logical_qubit"),
    pytest.param(TRIVIAL_DIR / "css.qecx", "+-", "-+", id="two_logical_qubits"),
])
def test_external_member_names_spell_out_the_state_keys(
        tmp_path: Path, source: Path, prepared_state: str, added_state: str) -> None:
    """Each state-keyed circuit member names its state key with + and - spelled out."""
    doc = QECXDocument.load(source)
    doc.add_operation(_phase_flipped_preparation(doc, prepared_state, added_state))
    target = tmp_path / "saved"
    doc.save(target, layout="external")
    with zipfile.ZipFile(target) as archive:
        operations = json.loads(archive.read(_MANIFEST_MEMBER))["operations"]
    members = [
        (operation, state, variant["qasm"]["$ref"])
        for operation in _STATE_KEYED_OPERATIONS
        for state, group in operations.get(operation, {}).items()
        for variant in group["variants"].values()]
    assert {"+", "-"} <= {character for _, state, _ in members for character in state}
    for operation, state, member in members:
        token = "".join(_SPELLED_STATE_CHARACTERS.get(character, character) for character in state)
        assert f"{operation}_{token}_" in member
    assert QECXDocument.load(target) == doc


@pytest.mark.parametrize("layout", ["inline", "external"])
def test_dump_qecx_round_trip_preserves_equality(tmp_path, layout: str) -> None:
    """The module-level dump_qecx writer mirrors save's layout kwarg and writes a document that reloads equal."""
    doc = QECXDocument.load(_TEXT_SOURCE)
    target = tmp_path / "dumped"
    dump_qecx(doc, target, layout=layout)
    assert QECXDocument.load(target) == doc
    assert (_members(target) is None) == (layout == "inline")


@pytest.mark.parametrize("layout", ["inline", "external"])
@pytest.mark.parametrize("writer", ["save", "dump_qecx"])
def test_writers_accept_an_in_memory_stream(writer: str, layout: str) -> None:
    """save and dump_qecx write to an io.BytesIO, in the envelope the layout calls for, and the bytes reload equal."""
    doc = QECXDocument.load(_TEXT_SOURCE)
    stream = io.BytesIO()
    if writer == "save":
        doc.save(stream, layout=layout)
    else:
        dump_qecx(doc, stream, layout=layout)
    assert zipfile.is_zipfile(stream) == (layout == "external")
    assert QECXDocument.load(io.BytesIO(stream.getvalue())) == doc


def test_preserve_externalization_keeps_untouched_members_byte_identical(tmp_path) -> None:
    """Preserve-mode saving reloads equal and re-emits untouched archive members byte for byte."""
    source = TRIVIAL_DIR / "archive_refs.qecx"
    doc = QECXDocument.load(source)
    target = tmp_path / "resaved.qecx"
    doc.save(target)
    assert QECXDocument.load(target) == doc
    with zipfile.ZipFile(source) as original, zipfile.ZipFile(target) as resaved:
        untouched = (set(original.namelist()) & set(resaved.namelist())) - {"manifest.json"}
        assert untouched
        assert all(original.read(name) == resaved.read(name) for name in untouched)


def _loaded_reset(doc: QECXDocument) -> ResetVariant:
    """The default ``|0>`` reset of the steane fixture, whose stored text differs from its circuit's export."""
    return doc.resets.default_for("0")


def _saved_reset_text(doc: QECXDocument) -> str:
    """The circuit text the inline save of ``doc`` writes for its default ``|0>`` reset."""
    return json.loads(doc.dumps())["operations"]["reset"]["0"]["variants"]["non_ft"]["qasm"]


def _apply_logical_z(doc: QECXDocument, circuit: QuantumCircuit) -> None:
    """Append the code's logical Z to ``circuit``; it leaves the logical ``|0>`` the reset prepares unchanged."""
    for qubit, pauli in enumerate(doc.code_data.logical_operators_Z[0].big_endian):
        if pauli == "Z":
            circuit.z(qubit)


def test_a_replaced_circuit_of_a_loaded_variant_is_saved() -> None:
    """A loaded variant copied with a different circuit saves that circuit, not the loaded text."""
    doc = QECXDocument.load(_TEXT_SOURCE)
    loaded = _loaded_reset(doc)
    circuit = loaded.circuit.copy()
    _apply_logical_z(doc, circuit)
    doc.replace_operation(loaded, dataclasses.replace(loaded, circuit=circuit))
    assert _saved_reset_text(doc) != loaded.source_qasm
    assert QECXDocument.loads(doc.dumps()) == doc


def test_a_copy_of_a_loaded_variant_saves_its_circuit() -> None:
    """A loaded variant copied with only a new description retains no loaded text and saves its exported circuit.

    The fixture's stored text spells the circuit differently from its export,
    so a writer re-emitting the loaded text for the copy writes that text.
    """
    doc = QECXDocument.load(_TEXT_SOURCE)
    loaded = _loaded_reset(doc)
    edited = dataclasses.replace(loaded, description="Reset of every data qubit followed by the |0> encoder")
    assert edited.source_qasm is None
    doc.replace_operation(loaded, edited)
    assert _saved_reset_text(doc) != loaded.source_qasm
    assert QECXDocument.loads(doc.dumps()) == doc


def test_save_gate_incompleteness_raises_with_missing_findings(tmp_path) -> None:
    """Saving an incomplete document raises QECXValidationFailedError carrying missing()'s findings."""
    doc = build_document()
    unmet = doc.missing()
    with pytest.raises(QECXValidationFailedError) as exc:
        doc.save(tmp_path / "incomplete.qecx")

    def projection(findings):
        return sorted((f.rule_id, f.path, f.severity) for f in findings)

    assert projection(exc.value.findings) == projection(unmet)


# ---------------------------------------------------------------------------
# Save-time stamps
# ---------------------------------------------------------------------------


def test_save_stamps_the_minimum_format_version(tmp_path, steane_qecx_dict: dict) -> None:
    """A document using no format feature is saved as format 0.1, without required_features."""
    doc = QECXDocument.from_dict(steane_qecx_dict)
    target = tmp_path / "stamped.qecx"
    doc.save(target, layout="inline")
    written = json.loads(target.read_text(encoding="utf-8"))
    assert written["qec_version"] == "0.1"
    assert "required_features" not in written


def test_save_stamps_creator_when_unset(tmp_path, steane_qecx_dict: dict) -> None:
    """The written document stamps a creator from qecx_creator() when properties set none."""
    data = copy.deepcopy(steane_qecx_dict)
    data["properties"].pop("creator", None)
    doc = QECXDocument.from_dict(data)
    target = tmp_path / "stamped.qecx"
    doc.save(target, layout="inline")
    assert json.loads(target.read_text(encoding="utf-8"))["properties"]["creator"] == qecx_creator()


def _written_by_save(doc: QECXDocument, directory: Path) -> dict:
    """The top-level dict QECXDocument.save writes as inline JSON."""
    target = directory / "written.qecx"
    doc.save(target, layout="inline")
    return json.loads(target.read_text(encoding="utf-8"))


def _written_by_dump_qecx(doc: QECXDocument, directory: Path) -> dict:
    """The top-level dict dump_qecx writes as inline JSON."""
    target = directory / "written.qecx"
    dump_qecx(doc, target, layout="inline")
    return json.loads(target.read_text(encoding="utf-8"))


def _written_by_dumps(doc: QECXDocument, directory: Path) -> dict:
    """The top-level dict of the inline JSON text QECXDocument.dumps returns."""
    return json.loads(doc.dumps())


# The writers of a complete document.
_WRITERS = [
    pytest.param(_written_by_save, id="save"),
    pytest.param(_written_by_dump_qecx, id="dump_qecx"),
    pytest.param(_written_by_dumps, id="dumps"),
]


@pytest.mark.parametrize("write", _WRITERS)
def test_writers_stamp_the_version_and_required_features_of_the_used_features(
        sample_format_features: SampleFormatFeatures, color_code_qecx_dict: dict, tmp_path: Path,
        write: Callable[[QECXDocument, Path], dict]) -> None:
    """A written document using a must-understand feature declares that feature's version first and lists it as required."""
    # The source declares the version it was written with, which the test-only features outdate.
    written = write(QECXDocument.from_dict(color_code_qecx_dict, validate=False), tmp_path)
    assert next(iter(written)) == "qec_version"
    assert written["qec_version"] == feature_version(sample_format_features.must_understand)
    assert written["required_features"] == [sample_format_features.must_understand.name]


@pytest.mark.parametrize("write", _WRITERS)
def test_writers_omit_required_features_without_a_used_must_understand_feature(
        sample_format_features: SampleFormatFeatures, subsystem_css_qecx_dict: dict, tmp_path: Path,
        write: Callable[[QECXDocument, Path], dict]) -> None:
    """A written document using only a feature readers need not understand declares its version, without ``required_features``."""
    written = write(QECXDocument.from_dict(subsystem_css_qecx_dict, validate=False), tmp_path)
    assert written["qec_version"] == feature_version(sample_format_features.optional)
    assert "required_features" not in written


def test_creator_stamp_names_the_distribution_and_its_version() -> None:
    """The creator stamp names the python-qecx distribution and its installed version."""
    assert qecx_creator() == f"python-qecx {metadata.version('python-qecx')}"


@pytest.mark.parametrize("source", [_TEXT_SOURCE, _SPARSE_MATRIX_SOURCE], ids=lambda path: path.name)
def test_saving_identical_content_twice_is_byte_identical(tmp_path, source: Path) -> None:
    """Saving identical content twice yields identical bytes; uuid and created_date are not auto-generated."""
    doc = QECXDocument.load(source)
    first = tmp_path / "first.qecx"
    second = tmp_path / "second.qecx"
    doc.save(first, layout="inline")
    doc.save(second, layout="inline")
    assert first.read_bytes() == second.read_bytes()


# ---------------------------------------------------------------------------
# JSON emission
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param([0, 1, 1, 0], "[0, 1, 1, 0]", id="integers"),
        pytest.param(["XXXIIII", "ZZZIIII"], '["XXXIIII", "ZZZIIII"]', id="strings"),
        pytest.param([1, 0.5, "S†", True, None], '[1, 0.5, "S†", true, null]', id="mixed-scalars"),
        pytest.param(["\ud800"], '["\\ud800"]', id="surrogate-escaped"),
        pytest.param([[0, 1], [1, 0]], "[\n  [0, 1],\n  [1, 0]\n]", id="list-of-lists"),
        pytest.param(
            {"rows": [[2], []], "shape": [2, 3]},
            '{\n  "rows": [\n    [2],\n    []\n  ],\n  "shape": [2, 3]\n}', id="lists-in-object"),
    ])
def test_json_emission_writes_each_scalar_list_on_one_line(value: object, expected: str) -> None:
    """A non-empty list of JSON scalars is written on one line wherever it sits, non-ASCII characters unescaped.

    Exercised on the private emitter: through the public path a value sits
    inside a whole document at a depth-dependent indentation, so its own
    layout cannot be compared on its own.
    """
    assert _json_text(value) == f"{expected}\n"


@pytest.mark.parametrize(
    "value",
    [[], {}, [[], {}], [1, []], [{"a": {}}]],
    ids=["empty-list", "empty-object", "empty-containers", "scalar-and-empty-list", "object-in-list"])
def test_json_emission_lays_out_values_without_scalar_lists_as_indented_json(value: object) -> None:
    """A value holding no non-empty list of JSON scalars is written exactly as indented JSON lays it out.

    Exercised on the private emitter for the same reason as the one-line
    layouts above.
    """
    assert _json_text(value) == json.dumps(value, indent=_EMISSION_INDENT) + "\n"


@pytest.mark.parametrize("layout", ["inline", "external"])
def test_save_writes_non_ascii_characters_as_utf8(tmp_path: Path, layout: str) -> None:
    """Every written text holds non-ASCII characters as UTF-8 rather than escapes, and the document reads back equal."""
    doc = QECXDocument.load(_LAYOUT_SOURCE)
    # An entry whose author name carries a non-ASCII character, so the written
    # texts hold one whatever the fixture's own content.
    doc.add_reference(
        key="bombin_2010_twist",
        title="Topological Order with a Twist: Ising Anyons from an Abelian Model",
        authors="H. Bombín",
        year=2010,
        doi="10.1103/PhysRevLett.105.030403")
    target = tmp_path / "saved"
    doc.save(target, layout=layout)
    texts = _written_texts(target)
    assert not all(text.isascii() for text in texts)
    for text in texts:
        decoded = text.decode("utf-8")
        if decoded.lstrip().startswith(("{", "[")):
            for character in _string_characters(json.loads(decoded)):
                if not character.isascii():
                    assert character in decoded
    assert QECXDocument.load(target) == doc


# ---------------------------------------------------------------------------
# Binary-matrix wire forms
# ---------------------------------------------------------------------------


def test_the_closed_form_emission_sizes_match_the_emitted_json() -> None:
    """Each wire form's closed-form size equals the length of the JSON that form is written as.

    Swept over the crossover matrices, the degenerate shapes and every
    matrix the shipped fixtures carry.
    """
    swept = [_swept_matrix(weight) for weight in range(_SWEEP_SHAPE[1] + 1)]
    degenerate = [
        np.zeros((0, 0), dtype=np.uint8),
        np.zeros((0, 5), dtype=np.uint8),
        np.zeros((5, 0), dtype=np.uint8),
        np.array([[1, 0, 1, 1]], dtype=np.uint8),
    ]
    shipped = _fixture_matrices()
    # The fixture leg is only worth anything while the fixtures carry matrices.
    assert shipped
    for matrix in [*swept, *degenerate, *shipped]:
        assert _dense_emitted_size(matrix) == _emitted_length(matrix.tolist()), matrix.shape
        assert _sparse_emitted_size(matrix) == _emitted_length(_sparse_form(matrix)), matrix.shape


def test_matrix_wire_form_crosses_once_as_the_rows_fill_up() -> None:
    """The emitted wire form turns from sparse to dense once as the swept matrices fill up.

    Exercised on the private helper: the public path would need a distinct
    orthogonality-satisfying code per swept weight.
    """
    sparse_emissions = [
        isinstance(_matrix_to_wire(_swept_matrix(weight)), dict)
        for weight in range(_SWEEP_SHAPE[1] + 1)
    ]
    assert sparse_emissions[0]
    assert not sparse_emissions[-1]
    # Under a single crossing every sparse emission precedes every dense one,
    # which is what sorting the emissions leaves them as.
    assert sparse_emissions == sorted(sparse_emissions, reverse=True)


def test_the_matrices_straddling_the_crossing_take_the_smaller_form_and_read_back() -> None:
    """Below the crossing the sparse form is emitted and above it the dense one, each the smaller and each read back.

    Exercised on the private helpers for the same reason as the sweep above.
    """
    crossing = _crossing_weight()
    below, above = _swept_matrix(crossing - 1), _swept_matrix(crossing)
    sparse, dense = _matrix_to_wire(below), _matrix_to_wire(above)
    assert isinstance(sparse, dict)
    assert isinstance(dense, list)
    assert _emitted_length(sparse) < _emitted_length(below.tolist())
    assert _emitted_length(dense) <= _emitted_length(_sparse_form(above))
    columns = _SWEEP_SHAPE[1]
    assert np.array_equal(_binary_matrix(sparse, columns), below)
    assert np.array_equal(_binary_matrix(dense, columns), above)


def test_the_steane_parity_checks_are_emitted_dense(steane_qecx_dict: dict) -> None:
    """The steane fixture's parity-check matrices project to the dense rows the fixture stores them as."""
    section = QECXDocument.from_dict(steane_qecx_dict).to_dict()["code"]
    assert section["H_X"] == steane_qecx_dict["code"]["H_X"]
    assert section["H_Z"] == steane_qecx_dict["code"]["H_Z"]


def test_auto_keeps_the_sparse_matrices_inline(tmp_path: Path) -> None:
    """Under auto the d7 matrices stay inline: their sparse emission sits below the threshold."""
    document = QECXDocument.load(VALID_DIR / "color_488_d7.qecx")
    target = tmp_path / "saved"
    document.save(target, layout="auto")
    members = _members(target) or frozenset()
    assert not {member for member in members if member.startswith("code/")}
    assert QECXDocument.load(target) == document


def test_resaving_a_sparse_fixture_keeps_its_matrices_sparse(tmp_path) -> None:
    """Re-saving the fixture stored with sparse matrices re-emits them sparse, as the bytes it stores them as."""
    doc = QECXDocument.load(_SPARSE_MATRIX_SOURCE)
    target = tmp_path / "resaved.qecx"
    doc.save(target)
    with zipfile.ZipFile(_SPARSE_MATRIX_SOURCE) as source, zipfile.ZipFile(target) as resaved:
        for member in _SPARSE_MATRIX_MEMBERS:
            emitted = resaved.read(member)
            assert set(json.loads(emitted)) == {"rows", "shape"}
            # The source stores each matrix in the sparse form, laid out as the writer emits it.
            assert emitted == source.read(member)
    assert QECXDocument.load(target) == doc


# ---------------------------------------------------------------------------
# Dict and text projections
# ---------------------------------------------------------------------------


def test_to_dict_carries_the_minimum_format_version(steane_qecx_dict: dict) -> None:
    """to_dict of a document using no format feature carries format version 0.1."""
    assert QECXDocument.from_dict(steane_qecx_dict).to_dict()["qec_version"] == "0.1"


def test_to_dict_stamps_the_version_and_required_features_of_the_used_features(
        sample_format_features: SampleFormatFeatures, color_code_qecx_dict: dict) -> None:
    """to_dict of a document using a must-understand feature carries that feature's version first and lists it as required."""
    # The source declares the version it was written with, which the test-only features outdate.
    content = QECXDocument.from_dict(color_code_qecx_dict, validate=False).to_dict()
    assert next(iter(content)) == "qec_version"
    assert content["qec_version"] == feature_version(sample_format_features.must_understand)
    assert content["required_features"] == [sample_format_features.must_understand.name]


def test_to_dict_omits_required_features_without_a_used_must_understand_feature(
        sample_format_features: SampleFormatFeatures, subsystem_css_qecx_dict: dict) -> None:
    """to_dict of a document using only a feature readers need not understand carries its version and no ``required_features``."""
    content = QECXDocument.from_dict(subsystem_css_qecx_dict, validate=False).to_dict()
    assert content["qec_version"] == feature_version(sample_format_features.optional)
    assert "required_features" not in content


def test_to_dict_omits_required_features_for_a_document_using_no_feature(
        sample_format_features: SampleFormatFeatures, steane_qecx_dict: dict) -> None:
    """to_dict of a document that uses no format feature has no ``required_features``."""
    assert "required_features" not in QECXDocument.from_dict(steane_qecx_dict).to_dict()


def test_to_dict_round_trips_through_from_dict(steane_qecx_dict: dict) -> None:
    """to_dict returns a dict that from_dict, validating, reconstructs into an equal document."""
    doc = QECXDocument.from_dict(steane_qecx_dict)
    assert QECXDocument.from_dict(doc.to_dict()) == doc


def test_dumps_round_trips_through_loads(steane_qecx_dict: dict) -> None:
    """dumps emits inline JSON text that loads back to an equal document."""
    doc = QECXDocument.from_dict(steane_qecx_dict)
    assert QECXDocument.loads(doc.dumps()) == doc


def _dumped_sections(doc: QECXDocument, tmp_path: Path) -> dict:
    """The top-level dict of the document's inline JSON text."""
    return json.loads(doc.dumps())


def _manifest_sections(doc: QECXDocument, tmp_path: Path) -> dict:
    """The top-level dict of the manifest of the document saved with every payload in a member of its own."""
    target = tmp_path / "saved.qecx"
    doc.save(target, layout="external")
    return _manifest(target)


@pytest.mark.parametrize(
    "written", [_dumped_sections, _manifest_sections], ids=["dumps", "archive_manifest"])
def test_written_top_level_sections_follow_the_schema_order(
        written: Callable[[QECXDocument, Path], dict], tmp_path: Path) -> None:
    """A written document lists its top-level sections in the order the schema lists them."""
    schema = load_schema()
    sections = written(QECXDocument.load(_LAYOUT_SOURCE), tmp_path)
    assert list(sections) == [key for key in schema["properties"] if key in sections]


def _saved_external(tmp_path: Path) -> Path:
    """The layout fixture saved with every payload in a member of its own."""
    target = tmp_path / "external.qecx"
    QECXDocument.load(_LAYOUT_SOURCE).save(target, layout="external")
    return target


def _resaved_with_addition(tmp_path: Path) -> Path:
    """The external save reloaded, given one added externalized variant, and saved under its recorded layout."""
    doc = QECXDocument.load(_saved_external(tmp_path))
    doc.add_operation(
        make_state_preparation_variant(doc, name="added", state="0"), externalize=True)
    target = tmp_path / "preserved.qecx"
    doc.save(target, layout="preserve")
    return target


@pytest.mark.parametrize(
    "write", [_saved_external, _resaved_with_addition], ids=["external", "preserve_with_addition"])
def test_archive_members_follow_the_document_order(
        write: Callable[[Path], Path], tmp_path: Path) -> None:
    """An archive lists its members in the order the manifest references them."""
    target = write(tmp_path)
    referenced = dict.fromkeys(member for _, member in _references_in(_manifest(target)))
    with zipfile.ZipFile(target) as archive:
        members = [name for name in archive.namelist() if name != _MANIFEST_MEMBER]
    assert members == list(referenced)


# ---------------------------------------------------------------------------
# copy structural sharing and independence
# ---------------------------------------------------------------------------


def test_copy_shares_frozen_model_objects() -> None:
    """A copy shares the original's frozen model objects by identity."""
    doc = build_document()
    doc.add_ancilla_register_template(ancilla_register_entry(name="synd"))
    other = doc.copy()
    assert other.template_entry("synd") is doc.template_entry("synd")
    assert other.data_qreg is doc.data_qreg


def test_copy_registrations_do_not_leak_between_documents() -> None:
    """Registrations on a copy never appear on the original, and the reverse holds too."""
    doc = build_document()
    other = doc.copy()
    other.add_ancilla_register_template(ancilla_register_entry(name="only_on_copy"))
    with pytest.raises(KeyError):
        doc.template_entry("only_on_copy")
    doc.add_ancilla_register_template(ancilla_register_entry(name="only_on_original"))
    with pytest.raises(KeyError):
        other.template_entry("only_on_original")


# ---------------------------------------------------------------------------
# Readout declarations
# ---------------------------------------------------------------------------


# One-key changes to valid/color_code_666_d3_check_readouts.qecx whose key
# leaves the declaration's meaning unchanged: an ``indices`` listing every row
# in order, an identity ``qubits``, a ``frame`` equal to the kind's default.
# Each case names the variant (kind, key, name), the field, the key and its value.
_MEANING_PRESERVING_KEYS = [
    pytest.param(("logical_gates", "s", "teleported"), "transversal_readout_cregs", "indices", [0, 1, 2],
                 id="transversal_indices_every_row"),
    pytest.param(("logical_gates", "s", "teleported"), "transversal_readout_cregs", "qubits", list(range(7)),
                 id="transversal_identity_qubits"),
    pytest.param(("logical_gates", "s", "teleported"), "transversal_readout_cregs", "frame", "entry",
                 id="transversal_default_frame"),
    pytest.param(("state_preparation", "0", "reset_and_project"), "syndrome_cregs", "indices", [0, 1, 2],
                 id="syndrome_indices_every_row"),
    pytest.param(("state_preparation", "0", "reset_and_project"), "syndrome_cregs", "frame", "exit",
                 id="syndrome_default_frame"),
]

# The wire strings of the declaration fields that read as enum members.
_READOUT_ENUM_KEYS = {"source": SyndromeSource, "frame": CheckFrame}


def _with_entry_key(document: dict, locator: tuple, field_name: str, key: str, value: object) -> dict:
    """A copy of ``document`` whose located variant's ``field_name`` entries all carry ``key``: ``value``."""
    changed = copy.deepcopy(document)
    for entry in readouts_variant(changed, *locator)[field_name]:
        entry[key] = copy.deepcopy(value)
    return changed


def _typed_variant(document: QECXDocument, kind: str, key: str, name: str) -> OperationVariant:
    """The typed variant ``name`` of ``kind`` under ``key`` (the first group for a gate or an observable)."""
    if kind == "logical_gates":
        return next(iter(document.logical_gates[key].values()))[name]
    if kind == "logical_measurement":
        observable = PauliProductOperator.from_big_endian(key)
        return next(iter(document.logical_measurements[observable].values()))[name]
    operation_sets = {"state_preparation": document.state_preparations, "reset": document.resets}
    return operation_sets[kind][key][name]


def test_readout_document_re_saves_unchanged(readouts_qecx_dict: dict) -> None:
    """``valid/color_code_666_d3_check_readouts.qecx`` loads and re-saves unchanged.

    The document declares check readouts on variants of every operation kind,
    through either field, with ``block_index`` (on transversal and syndrome
    entries) and ``frame`` where the gadgets carry them, and an explicit ``[]`` on one data measurement; its
    other variants declare neither field. A correct round trip writes every
    entry key as read, keeps an absent field absent and an empty one as
    ``[]``. A writer dropping an empty field, writing a default ``frame``, or
    filling in the implied readout on a variant declaring neither field yields
    a different document.
    """
    saved = QECXDocument.from_dict(readouts_qecx_dict).to_dict()
    assert saved == readouts_qecx_dict


@pytest.mark.parametrize(("locator", "field_name", "key", "value"), _MEANING_PRESERVING_KEYS)
def test_readout_meaning_preserving_keys_re_save_unchanged(
        readouts_qecx_dict: dict, locator: tuple, field_name: str, key: str, value: object) -> None:
    """A readout entry key that leaves the declaration's meaning unchanged re-saves as written.

    The case adds one such key to a variant of
    ``valid/color_code_666_d3_check_readouts.qecx``. A reader or writer
    normalizing it away (an ``indices`` naming every row read as absent, an
    identity ``qubits`` dropped, a default ``frame`` omitted) yields a
    document without the key.
    """
    document = _with_entry_key(readouts_qecx_dict, locator, field_name, key, value)
    saved = QECXDocument.from_dict(document).to_dict()
    assert saved == document


@pytest.mark.parametrize(
    ("locator", "field_name", "edit"),
    [
        pytest.param(("logical_gates", "s", "teleported"), "transversal_readout_cregs", None,
                     id="transversal_readout_cregs"),
        pytest.param(("reset", "0", "reset_and_project"), "syndrome_cregs", None, id="syndrome_cregs"),
        pytest.param(("logical_measurement", "Z", "bare_ancilla_with_z_checks"), "syndrome_cregs", None,
                     id="syndrome_cregs_block_index"),
        pytest.param(("logical_gates", "s", "teleported"), "transversal_readout_cregs", ("indices", [0, 1, 2]),
                     id="transversal_indices"),
        pytest.param(("logical_gates", "s", "teleported"), "transversal_readout_cregs", ("qubits", list(range(7))),
                     id="transversal_qubits"),
        pytest.param(("logical_gates", "s", "teleported"), "transversal_readout_cregs",
                     ("qubits", [0, 1, 2, 3, 4, 6, 5]), id="transversal_qubits_permuted"),
        pytest.param(("logical_gates", "s", "teleported"), "transversal_readout_cregs", ("indices", [0, 2]),
                     id="transversal_indices_subset"),
        pytest.param(("reset", "0", "reset_and_project"), "syndrome_cregs", ("indices", [0, 1, 2]),
                     id="syndrome_indices"),
    ],
)
def test_from_dict_reads_readout_entries_as_declarations(
        readouts_qecx_dict: dict, locator: tuple, field_name: str, edit: tuple | None) -> None:
    """Each key of a readout entry reads into the declaration field of the same name.

    ``source`` and ``frame`` read as enum members and an absent key as
    ``None``. The variants of ``valid/color_code_666_d3_check_readouts.qecx``
    carry ``block_index`` (the teleported ``s`` and the bare-ancilla logical
    measurement's syndrome entry) and ``frame`` (the projection reset);
    ``indices`` and ``qubits`` are added by one-key changes. The
    variant's other field, absent from the document, reads as ``None``.

    A permuted ``qubits`` and an ``indices`` naming a proper subset of the
    rows read as stored; a parser sorting ``qubits``, or dropping either key,
    yields a declaration differing from the entry.
    """
    document = readouts_qecx_dict if edit is None else _with_entry_key(readouts_qecx_dict, locator, field_name, *edit)
    entries = readouts_variant(document, *locator)[field_name]
    variant = _typed_variant(QECXDocument.from_dict(document), *locator)
    decl_class = (TransversalReadoutCregDecl if field_name == "transversal_readout_cregs"
                  else SyndromeCregDecl)
    expected = tuple(
        decl_class(**{key: _READOUT_ENUM_KEYS.get(key, lambda value: value)(value)
                      for key, value in entry.items()})
        for entry in entries
    )
    other = "syndrome_cregs" if field_name == "transversal_readout_cregs" else "transversal_readout_cregs"
    assert (getattr(variant, field_name), getattr(variant, other)) == (expected, None)
