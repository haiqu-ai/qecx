"""Registration, editing, accessor, completeness-preview, and viewer-access contracts for QECXDocument."""
from __future__ import annotations

import dataclasses
from collections.abc import Callable
from copy import deepcopy

import numpy as np
import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from qecx import (
    DEFAULT_VIEWER_CONFIG,
    QECXAuthoringError,
    QECXDocument,
    ValidationError,
    ViewerConfig,
)
from qecx.model import (
    CSSCodeData,
    DataMeasurementSet,
    DataMeasurementVariant,
    DecoderEntry,
    DecoderTag,
    DynamicRegisterDecl,
    ECCycleStep,
    ECCycleVariant,
    InheritedRegisterDecl,
    LogicalGateSet,
    LogicalGateVariant,
    LogicalMeasurementSet,
    LogicalMeasurementVariant,
    MeasurementBasis,
    Operand,
    OperationVariant,
    PauliProductOperator,
    Reference,
    RegisterPurpose,
    RegisterScope,
    RegisterTemplateEntry,
    ResetSet,
    ScalarRef,
    StatePreparationSet,
    StatePreparationVariant,
    SyndromeCregDecl,
    SyndromeMeasurementSet,
    SyndromeMeasurementVariant,
    SyndromeSource,
    TransversalReadoutCregDecl,
)

from .conftest import (
    ancilla_register_entry,
    assert_engine_flags,
    build_chain_document_with_ancilla,
    build_document,
    build_referrer_chain,
    data_register_decl,
    make_chain_syndrome_variant,
    make_logical_h_variant,
    make_state_preparation_variant,
    make_syndrome_measurement_variant,
    readouts_variant,
)

# Engine rule ids shared with the dict-engine agreement assertions.
_REG_NAME_UNIQUENESS = "REG_NAME_UNIQUENESS"
_REG_TEMPLATE_PURPOSE = "REG_TEMPLATE_PURPOSE"
_REG_INHERITED_REF = "REG_INHERITED_REF"
_ECC_MEASUREMENT_REF = "ECC_MEASUREMENT_REF"
_REF_KEY_UNIQUE = "REF_KEY_UNIQUE"
_GATE_GROUP_SIGNATURE_UNIQUE = "GATE_GROUP_SIGNATURE_UNIQUE"
_STATE_KEY_LENGTH = "STATE_KEY_LENGTH"
_REG_DATA_QREG_BINDING = "REG_DATA_QREG_BINDING"
_GATE_LOGICAL_QUBIT_RANGE = "GATE_LOGICAL_QUBIT_RANGE"
_OPERAND_WILDCARD_UNSOUND = "OPERAND_WILDCARD_UNSOUND"
_DEST_RESULT_SIZE = "DEST_RESULT_SIZE"
_SYN_CREG_SOURCE = "SYN_CREG_SOURCE"
_TRO_CREG_SOURCE = "TRO_CREG_SOURCE"
_SYN_REG_SIZE = "SYN_REG_SIZE"
_SYN_INDICES_RANGE = "SYN_INDICES_RANGE"
_TRO_REG_SIZE = "TRO_REG_SIZE"
_TRO_QUBITS_RANGE = "TRO_QUBITS_RANGE"
_TRO_INDICES_RANGE = "TRO_INDICES_RANGE"
_TRO_COVERAGE = "TRO_COVERAGE"
_DECODER_TAG_ANCHOR = "DECODER_TAG_ANCHOR"
_DECODER_SOURCE_LENGTH = "DECODER_SOURCE_LENGTH"
_DECODER_SYNDROME_CREG_LENGTH = "DECODER_SYNDROME_CREG_LENGTH"
_DECODER_SYNDROME_VARIANT = "DECODER_SYNDROME_VARIANT"
_DECODER_SYNDROME_CREG = "DECODER_SYNDROME_CREG"
_DECODER_SYNDROME_CREG_DECLARED = "DECODER_SYNDROME_CREG_DECLARED"
_ECC_REF_RESOLVE = "ECC_REF_RESOLVE"


def _prep_variant_with_unregistered_target() -> tuple[StatePreparationVariant, RegisterTemplateEntry]:
    """A state-preparation variant and the ghost template entry it inherits but the document never registers."""
    qreg = QuantumRegister(2, "q_ghost")
    circuit = QuantumCircuit(qreg)
    circuit.reset(0)
    circuit.reset(1)
    ghost = RegisterTemplateEntry("q_ghost", 2, RegisterPurpose.LOGICAL_DATA)
    decl = InheritedRegisterDecl(
        scope=RegisterScope.BLOCK, target=ghost)
    variant = StatePreparationVariant(
        name="prep", circuit=circuit, registers={qreg: decl},
        fault_tolerant=False, state="00")
    return variant, ghost


def _steane_reference(*, title: str | None = None) -> Reference:
    """The Steane-code bibliography entry (cites Steane 1996, doi 10.1103/PhysRevA.54.4741)."""
    return Reference(key="steane1996", doi="10.1103/PhysRevA.54.4741", title=title)


def _decoder_tag() -> DecoderTag:
    """A per-detector tag anchored on the X-stabilizer source of the trivial code."""
    return DecoderTag(name="color", by_source={SyndromeSource.H_X: []})


def _append_colliding_h_group(d: dict) -> None:
    """Append an h-gate operand group whose block-9 signature renames onto the block-0 group."""
    d["operations"]["logical_gates"]["h"].append({
        "operands": [{"block": 9, "logical_qubit": 0}],
        "default": "plain",
        "variants": {"plain": {
            "fault_tolerant": False,
            "qregs": {"q_data": {"scope": "block", "block_index": 9, "ref": "data_qreg"}},
            "qasm": 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q_data;\nh q_data[0];',
        }},
    })


def _oversize_z_syndrome_creg(d: dict) -> None:
    """Widen the Z-syndrome creg past its source's operator count, matching its qasm declaration."""
    variant = d["operations"]["syndrome_measurement"]["variants"]["non_ft"]
    variant["cregs"]["c_z_syndrome"]["size"] = 4
    variant["qasm"] = variant["qasm"].replace("bit[3] c_z_syndrome", "bit[4] c_z_syndrome")


def _data_register(doc: QECXDocument) -> QuantumRegister:
    """A quantum register matching the document's auto-seeded data register's name and width."""
    return QuantumRegister(doc.data_qreg.size, doc.data_qreg.name)


def _syndrome_variant(
        doc: QECXDocument, ancilla: RegisterTemplateEntry, *, name: str,
        source: SyndromeSource, creg_size: int
) -> tuple[SyndromeMeasurementVariant, SyndromeCregDecl]:
    """A one-ancilla parity-extraction variant with a configurable syndrome source and register width.

    Circuit shape cites the bare-ancilla X check of Linke 2017 Fig. 2; ``source`` and
    ``creg_size`` are varied to construct the document-inconsistent cases, the
    ancilla's outcome written to every bit of the register. Returns the variant
    together with its ``SyndromeCregDecl`` (the pinned offender).
    """
    qreg = _data_register(doc)
    a_syndrome = QuantumRegister(ancilla.size, ancilla.name)
    creg = ClassicalRegister(creg_size, "c_x_syndrome")
    circuit = QuantumCircuit(qreg, a_syndrome, creg)
    circuit.reset(a_syndrome[0])
    circuit.h(a_syndrome[0])
    for i in range(qreg.size):
        circuit.cx(a_syndrome[0], qreg[i])
    circuit.h(a_syndrome[0])
    for bit in creg:
        circuit.measure(a_syndrome[0], bit)
    decl = SyndromeCregDecl(name=creg.name, source=source)
    registers = {
        qreg: InheritedRegisterDecl(
            scope=RegisterScope.BLOCK, target=doc.data_qreg),
        a_syndrome: InheritedRegisterDecl(
            scope=RegisterScope.BLOCK, target=ancilla),
        creg: DynamicRegisterDecl(scope=RegisterScope.OUTPUT, size=creg_size),
    }
    variant = SyndromeMeasurementVariant(
        name=name, circuit=circuit, registers=registers, fault_tolerant=False,
        syndrome_cregs=(decl,))
    return variant, decl


# ---------------------------------------------------------------------------
# Construction and the data register
# ---------------------------------------------------------------------------


def test_document_data_qreg_tracks_code_physical_qubit_count() -> None:
    """The auto-seeded data register is a template entry sized to the code's physical-qubit count."""
    doc = build_document()
    assert isinstance(doc.data_qreg, RegisterTemplateEntry)
    assert doc.data_qreg.size == doc.code_data.n


def test_document_template_entry_returns_the_data_register() -> None:
    """template_entry resolves the data register's name to the auto-seeded entry itself."""
    doc = build_document()
    assert doc.template_entry(doc.data_qreg.name) is doc.data_qreg


def test_document_template_entry_missing_name_raises_key_error() -> None:
    """template_entry raises KeyError for a name no entry carries."""
    doc = build_document()
    with pytest.raises(KeyError):
        doc.template_entry("absent")


def test_document_code_name_echoes_constructor_argument() -> None:
    """The document echoes the code name supplied at construction."""
    doc = build_document(code_name="trivial_2_2_1")
    assert doc.code_name == "trivial_2_2_1"


def test_emit_data_register_builds_from_data_qreg() -> None:
    """emit_data_register returns a QuantumRegister sized and named from the data-register entry."""
    doc = build_document()
    reg = doc.emit_data_register()
    assert isinstance(reg, QuantumRegister)
    assert reg.size == doc.data_qreg.size
    assert reg.name == doc.data_qreg.name


def test_emit_ancilla_register_builds_from_registered_entry() -> None:
    """emit_ancilla_register returns a QuantumRegister sized and named from the registered ancilla entry."""
    doc = build_document()
    entry = ancilla_register_entry(name="synd")
    doc.add_ancilla_register_template(entry)
    reg = doc.emit_ancilla_register(entry.name)
    assert isinstance(reg, QuantumRegister)
    assert reg.size == entry.size
    assert reg.name == entry.name


def test_emit_classical_register_builds_from_registered_entry() -> None:
    """emit_classical_register returns a ClassicalRegister sized and named from the registered classical entry."""
    doc = build_document()
    entry = RegisterTemplateEntry("flagc", 1, RegisterPurpose.FLAG)
    doc.add_classical_register_template(entry)
    reg = doc.emit_classical_register(entry.name)
    assert isinstance(reg, ClassicalRegister)
    assert reg.size == entry.size
    assert reg.name == entry.name


def test_emit_ancilla_register_unknown_name_raises_key_error() -> None:
    """emit_ancilla_register raises KeyError for a name no ancilla entry carries."""
    doc = build_document()
    with pytest.raises(KeyError):
        doc.emit_ancilla_register("absent")


def test_emit_classical_register_unknown_name_raises_key_error() -> None:
    """emit_classical_register raises KeyError for a name no classical entry carries."""
    doc = build_document()
    with pytest.raises(KeyError):
        doc.emit_classical_register("absent")


def test_emit_ancilla_register_on_classical_name_raises_key_error() -> None:
    """emit_ancilla_register raises KeyError for a name that belongs to a classical register."""
    doc = build_document()
    entry = RegisterTemplateEntry("flagc", 1, RegisterPurpose.FLAG)
    doc.add_classical_register_template(entry)
    with pytest.raises(KeyError):
        doc.emit_ancilla_register(entry.name)


def test_emit_classical_register_on_ancilla_name_raises_key_error() -> None:
    """emit_classical_register raises KeyError for a name that belongs to an ancilla register."""
    doc = build_document()
    entry = ancilla_register_entry(name="synd")
    doc.add_ancilla_register_template(entry)
    with pytest.raises(KeyError):
        doc.emit_classical_register(entry.name)


def test_emit_ancilla_register_name_and_entry_forms_agree() -> None:
    """emit_ancilla_register builds an equal register whether passed the name or the registered entry."""
    doc = build_document()
    doc.add_ancilla_register_template(ancilla_register_entry(name="synd"))
    registered = doc.template_entry("synd")
    by_name = doc.emit_ancilla_register(registered.name)
    by_entry = doc.emit_ancilla_register(registered)
    assert by_name == by_entry
    assert by_entry.size == registered.size
    assert by_entry.name == registered.name


def test_emit_classical_register_name_and_entry_forms_agree() -> None:
    """emit_classical_register builds an equal register whether passed the name or the registered entry."""
    doc = build_document()
    doc.add_classical_register_template(RegisterTemplateEntry("flagc", 1, RegisterPurpose.FLAG))
    registered = doc.template_entry("flagc")
    by_name = doc.emit_classical_register(registered.name)
    by_entry = doc.emit_classical_register(registered)
    assert by_name == by_entry
    assert by_entry.size == registered.size
    assert by_entry.name == registered.name


def test_emit_ancilla_register_on_classical_entry_raises_key_error() -> None:
    """emit_ancilla_register raises KeyError when handed a registered classical entry."""
    doc = build_document()
    doc.add_classical_register_template(RegisterTemplateEntry("flagc", 1, RegisterPurpose.FLAG))
    classical_entry = doc.template_entry("flagc")
    with pytest.raises(KeyError):
        doc.emit_ancilla_register(classical_entry)


def test_emit_classical_register_on_ancilla_entry_raises_key_error() -> None:
    """emit_classical_register raises KeyError when handed a registered ancilla entry."""
    doc = build_document()
    doc.add_ancilla_register_template(ancilla_register_entry(name="synd"))
    ancilla_entry = doc.template_entry("synd")
    with pytest.raises(KeyError):
        doc.emit_classical_register(ancilla_entry)


def test_emit_ancilla_register_resolves_global_tier_entry() -> None:
    """emit_ancilla_register resolves an ancilla entry registered in the global tier, not only the block tier."""
    doc = build_document()
    entry = ancilla_register_entry(name="gsynd")
    doc.add_ancilla_register_template(entry, scope="global")
    reg = doc.emit_ancilla_register(entry.name)
    assert isinstance(reg, QuantumRegister)
    assert reg.size == entry.size
    assert reg.name == entry.name


def test_emit_classical_register_resolves_global_tier_entry() -> None:
    """emit_classical_register resolves a classical entry registered in the global tier, not only the block tier."""
    doc = build_document()
    entry = RegisterTemplateEntry("gflagc", 1, RegisterPurpose.FLAG)
    doc.add_classical_register_template(entry, scope="global")
    reg = doc.emit_classical_register(entry.name)
    assert isinstance(reg, ClassicalRegister)
    assert reg.size == entry.size
    assert reg.name == entry.name


def test_emit_ancilla_register_mismatched_entry_raises_value_error() -> None:
    """emit_ancilla_register raises ValueError for an entry whose name is registered but which differs."""
    doc = build_document()
    doc.add_ancilla_register_template(ancilla_register_entry(name="ancilla", size=1))
    mismatched = RegisterTemplateEntry("ancilla", 2, RegisterPurpose.SYNDROME)
    with pytest.raises(ValueError):
        doc.emit_ancilla_register(mismatched)


def test_emit_classical_register_mismatched_entry_raises_value_error() -> None:
    """emit_classical_register raises ValueError for an entry whose name is registered but which differs."""
    doc = build_document()
    doc.add_classical_register_template(RegisterTemplateEntry("flagc", 1, RegisterPurpose.FLAG))
    mismatched = RegisterTemplateEntry("flagc", 2, RegisterPurpose.FLAG)
    with pytest.raises(ValueError):
        doc.emit_classical_register(mismatched)


# ---------------------------------------------------------------------------
# Register-template registration
# ---------------------------------------------------------------------------


def test_add_ancilla_register_template_registers_entry() -> None:
    """A registered ancilla entry is retrievable by name via template_entry."""
    doc = build_document()
    entry = ancilla_register_entry(name="synd")
    doc.add_ancilla_register_template(entry)
    assert doc.template_entry("synd") is entry


def test_add_ancilla_register_template_rejects_duplicate_name(css_qecx_dict: dict) -> None:
    """A second ancilla entry under an existing name is rejected, agreeing with REG_NAME_UNIQUENESS."""
    assert_engine_flags(
        css_qecx_dict,
        lambda d: d["register_template"]["global"]["cregs"].__setitem__(
            "flagc", {"size": 1, "purpose": "flag"}),
        _REG_NAME_UNIQUENESS)
    doc = build_document()
    first = ancilla_register_entry(name="synd")
    doc.add_ancilla_register_template(first)
    duplicate = ancilla_register_entry(name="synd")
    with pytest.raises(QECXAuthoringError) as exc:
        doc.add_ancilla_register_template(duplicate)
    assert exc.value.rule == _REG_NAME_UNIQUENESS
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is first


def test_add_ancilla_register_template_rejects_invalid_purpose(css_qecx_dict: dict) -> None:
    """An ancilla entry whose purpose is invalid for an ancilla is rejected, agreeing with REG_TEMPLATE_PURPOSE."""
    assert_engine_flags(
        css_qecx_dict,
        lambda d: d["register_template"]["per_code_block"]["ancilla_qregs"]["synd"].__setitem__(
            "purpose", "logical_data"),
        _REG_TEMPLATE_PURPOSE)
    doc = build_document()
    entry = ancilla_register_entry(name="bad", purpose=RegisterPurpose.LOGICAL_DATA)
    with pytest.raises(QECXAuthoringError) as exc:
        doc.add_ancilla_register_template(entry)
    assert exc.value.rule == _REG_TEMPLATE_PURPOSE
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is entry


def test_add_classical_register_template_rejects_duplicate_name(css_qecx_dict: dict) -> None:
    """A second classical entry under an existing name is rejected, agreeing with REG_NAME_UNIQUENESS."""
    assert_engine_flags(
        css_qecx_dict,
        lambda d: d["register_template"]["global"]["cregs"].__setitem__(
            "flagc", {"size": 1, "purpose": "flag"}),
        _REG_NAME_UNIQUENESS)
    doc = build_document()
    first = RegisterTemplateEntry("flagc", 1, RegisterPurpose.FLAG)
    doc.add_classical_register_template(first)
    duplicate = RegisterTemplateEntry("flagc", 1, RegisterPurpose.FLAG)
    with pytest.raises(QECXAuthoringError) as exc:
        doc.add_classical_register_template(duplicate)
    assert exc.value.rule == _REG_NAME_UNIQUENESS
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is first


def test_add_ancilla_register_template_keyword_form_matches_object_form() -> None:
    """The keyword form registers the same ancilla entry and returns it, matching the object form."""
    obj = ancilla_register_entry(name="synd")
    doc_obj = build_document()
    doc_obj.add_ancilla_register_template(obj)
    doc_kw = build_document()
    returned = doc_kw.add_ancilla_register_template(
        name=obj.name, size=obj.size, purpose=obj.purpose)
    assert doc_kw.template_entry(obj.name) == doc_obj.template_entry(obj.name)
    assert returned is doc_kw.template_entry(obj.name)


def test_add_ancilla_register_template_rejects_object_and_field_keyword() -> None:
    """Passing both an entry object and a field keyword raises ValueError."""
    entry = ancilla_register_entry(name="synd")
    doc = build_document()
    with pytest.raises(ValueError):
        doc.add_ancilla_register_template(entry, size=entry.size)


def test_add_ancilla_register_template_object_form_allows_scope_keyword() -> None:
    """scope is a verb keyword, not a field, so the object form with scope registers and returns the entry."""
    entry = ancilla_register_entry(name="synd")
    doc = build_document()
    returned = doc.add_ancilla_register_template(entry, scope="global")
    assert returned is doc.template_entry(entry.name)


def test_add_ancilla_register_template_keyword_form_missing_size_surfaces_dataclass_error() -> None:
    """Omitting the required size in the keyword form surfaces RegisterTemplateEntry's own missing-argument error."""
    doc = build_document()
    with pytest.raises(TypeError, match=r"'size'"):
        doc.add_ancilla_register_template(name="synd")


def test_add_classical_register_template_keyword_form_matches_object_form() -> None:
    """The keyword form registers the same classical entry and returns it, matching the object form."""
    obj = RegisterTemplateEntry("flagc", 1, RegisterPurpose.FLAG)
    doc_obj = build_document()
    doc_obj.add_classical_register_template(obj)
    doc_kw = build_document()
    returned = doc_kw.add_classical_register_template(
        name=obj.name, size=obj.size, purpose=obj.purpose)
    assert doc_kw.template_entry(obj.name) == doc_obj.template_entry(obj.name)
    assert returned is doc_kw.template_entry(obj.name)


def test_add_classical_register_template_rejects_object_and_field_keyword() -> None:
    """Passing both an entry object and a field keyword raises ValueError."""
    entry = RegisterTemplateEntry("flagc", 1, RegisterPurpose.FLAG)
    doc = build_document()
    with pytest.raises(ValueError):
        doc.add_classical_register_template(entry, size=entry.size)


def test_add_classical_register_template_object_form_allows_scope_keyword() -> None:
    """scope is a verb keyword, not a field, so the object form with scope registers and returns the entry."""
    entry = RegisterTemplateEntry("flagc", 1, RegisterPurpose.FLAG)
    doc = build_document()
    returned = doc.add_classical_register_template(entry, scope="global")
    assert returned is doc.template_entry(entry.name)


def test_add_classical_register_template_keyword_form_missing_size_surfaces_dataclass_error() -> None:
    """Omitting the required size in the keyword form surfaces RegisterTemplateEntry's own missing-argument error."""
    doc = build_document()
    with pytest.raises(TypeError, match=r"'size'"):
        doc.add_classical_register_template(name="flagc")


# ---------------------------------------------------------------------------
# add_operation: group derivation and defaults
# ---------------------------------------------------------------------------


def test_add_operation_registers_first_variant_as_group_default() -> None:
    """The first variant added to a group lands under its state key as that group's default."""
    doc = build_document()
    prep = make_state_preparation_variant(doc, name="prep", state="00")
    doc.add_operation(prep)
    assert doc.state_preparations["00"].default is prep


def test_add_operation_second_variant_keeps_existing_default() -> None:
    """A second variant added without make_default leaves the group default unchanged."""
    doc = build_document()
    first = make_state_preparation_variant(doc, name="first", state="00")
    second = make_state_preparation_variant(doc, name="second", state="00")
    doc.add_operation(first)
    doc.add_operation(second)
    assert doc.state_preparations["00"].default is first


def test_add_operation_make_default_promotes_new_variant() -> None:
    """A variant added with make_default becomes the group default."""
    doc = build_document()
    first = make_state_preparation_variant(doc, name="first", state="00")
    second = make_state_preparation_variant(doc, name="second", state="00")
    doc.add_operation(first)
    doc.add_operation(second, make_default=True)
    assert doc.state_preparations["00"].default is second


def test_add_operation_returns_the_registered_variant() -> None:
    """add_operation returns the variant its group now holds under the variant's name, not the group default."""
    doc = build_document()
    doc.add_operation(make_state_preparation_variant(doc, name="first", state="00"))
    second = make_state_preparation_variant(doc, name="second", state="00")
    returned = doc.add_operation(second)
    assert returned is doc.state_preparations["00"].variants["second"]


def test_add_operation_rejects_duplicate_variant_name_in_group() -> None:
    """A second variant reusing a name already in its group is rejected with QECXAuthoringError."""
    # A serialized variants map is keyed by unique names, so a duplicate has no engine-rule mirror.
    doc = build_document()
    first = make_state_preparation_variant(doc, name="prep", state="00")
    doc.add_operation(first)
    duplicate = make_state_preparation_variant(doc, name="prep", state="00")
    with pytest.raises(QECXAuthoringError) as exc:
        doc.add_operation(duplicate)
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is first


def test_add_operation_rejects_unregistered_inherited_target(css_qecx_dict: dict) -> None:
    """A variant inheriting a template entry the document never registered is rejected, agreeing with REG_INHERITED_REF."""
    assert_engine_flags(
        css_qecx_dict,
        lambda d: d["operations"]["state_preparation"]["00"]["variants"]["prep"][
            "qregs"]["q_data"].__setitem__("ref", "ghost"),
        _REG_INHERITED_REF)
    doc = build_document()
    variant, ghost = _prep_variant_with_unregistered_target()
    with pytest.raises(QECXAuthoringError) as exc:
        doc.add_operation(variant)
    assert exc.value.rule == _REG_INHERITED_REF
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is ghost


def test_add_operation_rejects_signature_collision(css_qecx_dict: dict) -> None:
    """A logical gate canonically matching a distinct registered group is rejected, agreeing with GATE_GROUP_SIGNATURE_UNIQUE."""
    assert_engine_flags(css_qecx_dict, _append_colliding_h_group, _GATE_GROUP_SIGNATURE_UNIQUE)
    doc = build_document()
    h_a = make_logical_h_variant(doc, name="h_a", block=0)
    doc.add_operation(h_a)
    colliding = make_logical_h_variant(doc, name="h_b", block=9)
    with pytest.raises(QECXAuthoringError) as exc:
        doc.add_operation(colliding)
    assert exc.value.rule == _GATE_GROUP_SIGNATURE_UNIQUE
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is h_a


# ---------------------------------------------------------------------------
# add_operation: input-against-document context checks
# ---------------------------------------------------------------------------


def test_add_operation_rejects_state_key_length_mismatch(css_qecx_dict: dict) -> None:
    """A state key whose length differs from the code's logical-qubit count is rejected, agreeing with STATE_KEY_LENGTH."""
    assert_engine_flags(
        css_qecx_dict,
        lambda d: d["operations"]["state_preparation"].__setitem__(
            "0", d["operations"]["state_preparation"].pop("00")),
        _STATE_KEY_LENGTH)
    doc = build_document()
    variant = make_state_preparation_variant(doc, name="prep", state="0")
    with pytest.raises(QECXAuthoringError) as exc:
        doc.add_operation(variant)
    assert exc.value.rule == _STATE_KEY_LENGTH
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is variant


def test_add_operation_rejects_variant_without_data_register_binding(css_qecx_dict: dict) -> None:
    """A state-preparation variant inheriting no data register is rejected, agreeing with REG_DATA_QREG_BINDING."""
    assert_engine_flags(
        css_qecx_dict,
        lambda d: d["operations"]["state_preparation"]["00"]["variants"]["prep"][
            "qregs"].__setitem__("q_data", {"scope": "scratch", "size": 2}),
        _REG_DATA_QREG_BINDING)
    doc = build_document()
    qreg = QuantumRegister(2, "q_scratch")
    circuit = QuantumCircuit(qreg)
    circuit.reset(0)
    circuit.reset(1)
    variant = StatePreparationVariant(
        name="prep", circuit=circuit,
        registers={qreg: DynamicRegisterDecl(scope=RegisterScope.SCRATCH, size=2)},
        fault_tolerant=False, state="00")
    with pytest.raises(QECXAuthoringError) as exc:
        doc.add_operation(variant)
    assert exc.value.rule == _REG_DATA_QREG_BINDING
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is variant


def test_add_operation_registers_state_key_matching_code_k() -> None:
    """A physically correct state key whose length equals the code's logical-qubit count registers under that key."""
    doc = build_document()
    qreg = _data_register(doc)
    circuit = QuantumCircuit(qreg)
    circuit.reset(0)
    circuit.reset(1)
    circuit.x(1)
    variant = StatePreparationVariant(
        name="prep", circuit=circuit, registers={qreg: data_register_decl(doc)},
        fault_tolerant=False, state="01")
    doc.add_operation(variant)
    assert doc.state_preparations["01"].default is variant


def test_add_operation_rejects_operand_logical_qubit_out_of_range(css_qecx_dict: dict) -> None:
    """A gate operand at or beyond the code's logical-qubit count is rejected, agreeing with GATE_LOGICAL_QUBIT_RANGE."""
    assert_engine_flags(
        css_qecx_dict,
        lambda d: d["operations"]["logical_gates"]["h"][0]["operands"][0].__setitem__(
            "logical_qubit", 2),
        _GATE_LOGICAL_QUBIT_RANGE)
    doc = build_document()
    qreg = _data_register(doc)
    circuit = QuantumCircuit(qreg)
    circuit.h(0)
    operand = Operand(block=0, logical_qubit=2)
    variant = LogicalGateVariant(
        name="h_bad", circuit=circuit,
        registers={qreg: data_register_decl(doc, block_index=0)},
        fault_tolerant=False, gate="h", operands=(operand,))
    with pytest.raises(QECXAuthoringError) as exc:
        doc.add_operation(variant)
    assert exc.value.rule == _GATE_LOGICAL_QUBIT_RANGE
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is operand


def test_add_operation_registers_operand_logical_qubit_at_max_index() -> None:
    """A gate operand addressing the highest in-range logical qubit registers and resolves by signature."""
    doc = build_document()
    qreg = _data_register(doc)
    circuit = QuantumCircuit(qreg)
    circuit.h(1)
    variant = LogicalGateVariant(
        name="plain", circuit=circuit,
        registers={qreg: data_register_decl(doc, block_index=0)},
        fault_tolerant=False, gate="h",
        operands=(Operand(block=0, logical_qubit=1),))
    doc.add_operation(variant)
    assert doc.logical_gates.find("h", (Operand(block=0, logical_qubit=1),)) is variant


def test_add_operation_rejects_wildcard_block_operand_count_mismatch(css_qecx_dict: dict) -> None:
    """An all-wildcard block not covering the full logical-qubit set is rejected, agreeing with OPERAND_WILDCARD_UNSOUND."""
    assert_engine_flags(
        css_qecx_dict,
        lambda d: d["operations"]["logical_gates"]["swap"][2].__setitem__(
            "operands", [{"block": 0, "logical_qubit": None}]),
        _OPERAND_WILDCARD_UNSOUND)
    doc = build_document()
    qreg = _data_register(doc)
    circuit = QuantumCircuit(qreg)
    circuit.h(0)
    wildcard = Operand(block=0, logical_qubit=None)
    variant = LogicalGateVariant(
        name="wild_bad", circuit=circuit,
        registers={qreg: data_register_decl(doc, block_index=0)},
        fault_tolerant=False, gate="h", operands=(wildcard,))
    with pytest.raises(QECXAuthoringError) as exc:
        doc.add_operation(variant)
    assert exc.value.rule == _OPERAND_WILDCARD_UNSOUND
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is wildcard


def test_add_operation_registers_wildcard_block_covering_full_logical_set() -> None:
    """An all-wildcard block whose operand count equals the code's logical-qubit count registers and resolves by signature."""
    doc = build_document()
    qreg = _data_register(doc)
    circuit = QuantumCircuit(qreg)
    circuit.swap(0, 1)
    operands = (Operand(block=0, logical_qubit=None), Operand(block=0, logical_qubit=None))
    variant = LogicalGateVariant(
        name="wild", circuit=circuit,
        registers={qreg: data_register_decl(doc, block_index=0)},
        fault_tolerant=False, gate="swap", operands=operands)
    doc.add_operation(variant)
    assert doc.logical_gates.find("swap", operands) is variant


def test_add_operation_rejects_data_measurement_result_size_mismatch(css_qecx_dict: dict) -> None:
    """A data-measurement result register not sized to the code's physical qubits is rejected, agreeing with DEST_RESULT_SIZE."""
    assert_engine_flags(
        css_qecx_dict,
        lambda d: d["operations"]["data_measurement"]["Z"]["variants"]["direct"][
            "cregs"]["c_data"].__setitem__("size", 3),
        _DEST_RESULT_SIZE)
    doc = build_document()
    qreg = _data_register(doc)
    c_data = ClassicalRegister(3, "c_data")
    circuit = QuantumCircuit(qreg, c_data)
    circuit.measure(qreg[0], c_data[0])
    circuit.measure(qreg[1], c_data[1])
    variant = DataMeasurementVariant(
        name="direct", circuit=circuit,
        registers={qreg: data_register_decl(doc),
                   c_data: DynamicRegisterDecl(scope=RegisterScope.OUTPUT, size=3)},
        fault_tolerant=False, basis=MeasurementBasis.Z, result_creg=c_data)
    with pytest.raises(QECXAuthoringError) as exc:
        doc.add_operation(variant)
    assert exc.value.rule == _DEST_RESULT_SIZE
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is variant


def test_add_operation_registers_data_measurement_result_matching_code_n() -> None:
    """A data-measurement result register sized to the code's physical-qubit count registers under its basis."""
    doc = build_document()
    qreg = _data_register(doc)
    c_data = ClassicalRegister(2, "c_data")
    circuit = QuantumCircuit(qreg, c_data)
    circuit.measure(qreg[0], c_data[0])
    circuit.measure(qreg[1], c_data[1])
    variant = DataMeasurementVariant(
        name="direct", circuit=circuit,
        registers={qreg: data_register_decl(doc),
                   c_data: DynamicRegisterDecl(scope=RegisterScope.OUTPUT, size=2)},
        fault_tolerant=False, basis=MeasurementBasis.Z, result_creg=c_data)
    doc.add_operation(variant)
    assert doc.data_measurements[MeasurementBasis.Z].default is variant


def test_add_operation_rejects_invalid_syndrome_source(steane_qecx_dict: dict) -> None:
    """A syndrome source invalid for the document's code type is rejected, agreeing with SYN_CREG_SOURCE."""
    assert_engine_flags(
        steane_qecx_dict,
        lambda d: d["operations"]["syndrome_measurement"]["variants"]["non_ft"][
            "syndrome_cregs"][0].__setitem__("source", "gauge_X"),
        _SYN_CREG_SOURCE)
    doc, ancilla = build_chain_document_with_ancilla()
    variant, decl = _syndrome_variant(
        doc, ancilla, name="bad_source", source=SyndromeSource.GAUGE_X, creg_size=1)
    with pytest.raises(QECXAuthoringError) as exc:
        doc.add_operation(variant)
    assert exc.value.rule == _SYN_CREG_SOURCE
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is decl


def test_add_operation_registers_valid_syndrome_source() -> None:
    """A syndrome variant whose source is valid for the code type registers and retains that source."""
    doc, ancilla = build_chain_document_with_ancilla()
    variant, creg = make_chain_syndrome_variant(doc, ancilla)
    doc.add_operation(variant)
    registered = doc.syndrome_measurements["bare_ancilla"]
    assert registered is variant
    assert {decl.name: decl for decl in registered.syndrome_cregs}[creg.name].source is SyndromeSource.H_X


def _projecting_preparation(
        doc: QECXDocument, ancilla: RegisterTemplateEntry, source: SyndromeSource
) -> tuple[StatePreparationVariant, SyndromeCregDecl]:
    """A ``00`` preparation resetting the data qubits and projecting onto the X check, with a syndrome readout.

    The X-check extraction cites the bare-ancilla X check of Linke 2017 Fig. 2, after
    the resets of the readouts fixture's ``reset_and_project`` preparation;
    the check bit is declared in ``syndrome_cregs`` with ``source``. Returns
    the variant together with that declaration.
    """
    qreg = _data_register(doc)
    a_syndrome = QuantumRegister(ancilla.size, ancilla.name)
    creg = ClassicalRegister(1, "c_x_syndrome")
    circuit = QuantumCircuit(qreg, a_syndrome, creg)
    circuit.reset(qreg)
    circuit.reset(a_syndrome[0])
    circuit.h(a_syndrome[0])
    for i in range(qreg.size):
        circuit.cx(a_syndrome[0], qreg[i])
    circuit.h(a_syndrome[0])
    circuit.measure(a_syndrome[0], creg[0])
    decl = SyndromeCregDecl(name=creg.name, source=source)
    variant = StatePreparationVariant(
        name="reset_and_project", circuit=circuit,
        registers={qreg: data_register_decl(doc),
                   a_syndrome: InheritedRegisterDecl(scope=RegisterScope.BLOCK, target=ancilla),
                   creg: DynamicRegisterDecl(scope=RegisterScope.OUTPUT, size=1)},
        fault_tolerant=False, state="00", syndrome_cregs=(decl,))
    return variant, decl


def _reading_data_measurement(
        doc: QECXDocument, ancilla: RegisterTemplateEntry, source: SyndromeSource
) -> tuple[DataMeasurementVariant, TransversalReadoutCregDecl]:
    """A Z-basis data measurement whose result register is declared a transversal readout of ``source``.

    Every data qubit is measured into ``c_data``, as in the readouts
    fixture's ``direct`` data measurement. Returns the variant together with
    the readout declaration; ``ancilla`` is unused.
    """
    qreg = _data_register(doc)
    c_data = ClassicalRegister(qreg.size, "c_data")
    circuit = QuantumCircuit(qreg, c_data)
    circuit.measure(qreg, c_data)
    decl = TransversalReadoutCregDecl(name=c_data.name, source=source)
    variant = DataMeasurementVariant(
        name="direct", circuit=circuit,
        registers={qreg: data_register_decl(doc),
                   c_data: DynamicRegisterDecl(scope=RegisterScope.OUTPUT, size=qreg.size)},
        fault_tolerant=False, basis=MeasurementBasis.Z, result_creg=c_data,
        transversal_readout_cregs=(decl,))
    return variant, decl


# A non-syndrome variant per readout field, with the readouts-fixture entry
# the engine mutation targets: (builder, rule, kind, key, variant name, field).
_READOUT_SOURCE_CASES = {
    "syndrome-state_preparation": (
        _projecting_preparation, _SYN_CREG_SOURCE,
        "state_preparation", "0", "reset_and_project", "syndrome_cregs"),
    "transversal-data_measurement": (
        _reading_data_measurement, _TRO_CREG_SOURCE,
        "data_measurement", "Z", "direct", "transversal_readout_cregs"),
}


@pytest.mark.parametrize("case", list(_READOUT_SOURCE_CASES), ids=list(_READOUT_SOURCE_CASES))
def test_add_operation_rejects_invalid_readout_source_beyond_syndrome_measurement(
        readouts_qecx_dict: dict, case: str) -> None:
    """A readout source invalid for the code type is rejected on a non-syndrome variant, agreeing with the field's rule.

    The declaration is the offender, under the rule of its field. A source
    check left on syndrome-measurement variants registers the variant; one
    reading ``syndrome_cregs`` only registers the data measurement.
    """
    build, rule, kind, key, variant_name, field = _READOUT_SOURCE_CASES[case]
    assert_engine_flags(
        readouts_qecx_dict,
        lambda d: readouts_variant(d, kind, key, variant_name)[field][0].__setitem__("source", "gauge_X"),
        rule)
    doc, ancilla = build_chain_document_with_ancilla()
    variant, decl = build(doc, ancilla, SyndromeSource.GAUGE_X)
    with pytest.raises(QECXAuthoringError) as exc:
        doc.add_operation(variant)
    assert exc.value.rule == rule
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is decl


@pytest.mark.parametrize(
    ("build", "source", "group"),
    [(_projecting_preparation, SyndromeSource.H_X, lambda doc: doc.state_preparations["00"]),
     (_reading_data_measurement, SyndromeSource.H_Z, lambda doc: doc.data_measurements[MeasurementBasis.Z])],
    ids=["syndrome-state_preparation", "transversal-data_measurement"])
def test_add_operation_registers_valid_readout_source_beyond_syndrome_measurement(
        build: Callable[[QECXDocument, RegisterTemplateEntry, SyndromeSource], tuple[OperationVariant, object]],
        source: SyndromeSource,
        group: Callable[[QECXDocument], object]) -> None:
    """A non-syndrome variant whose readout source is valid for the code type registers as its group's default.

    A source check reading the wrong table for a field, or rejecting every
    declaration off the syndrome measurement, refuses it.
    """
    doc, ancilla = build_chain_document_with_ancilla()
    variant, _decl = build(doc, ancilla, source)
    doc.add_operation(variant)
    assert group(doc).default is variant


def test_add_operation_rejects_syndrome_register_size_mismatch(steane_qecx_dict: dict) -> None:
    """A syndrome register whose size differs from its source's operator count is rejected, agreeing with SYN_REG_SIZE."""
    assert_engine_flags(steane_qecx_dict, _oversize_z_syndrome_creg, _SYN_REG_SIZE)
    doc, ancilla = build_chain_document_with_ancilla()
    variant, decl = _syndrome_variant(
        doc, ancilla, name="wide_creg", source=SyndromeSource.H_X, creg_size=2)
    with pytest.raises(QECXAuthoringError) as exc:
        doc.add_operation(variant)
    assert exc.value.rule == _SYN_REG_SIZE
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is decl


def test_add_operation_registers_size_matched_syndrome_register() -> None:
    """A syndrome register sized to its source's operator count registers as the syndrome-measurement default."""
    doc, ancilla = build_chain_document_with_ancilla()
    variant, _ = make_chain_syndrome_variant(doc, ancilla)
    doc.add_operation(variant)
    assert doc.syndrome_measurements.default is variant


def _readouts_code_document(readouts_qecx_dict: dict) -> QECXDocument:
    """A document on the readouts fixture's distance-3 color code, carrying no operations.

    The code fields are read from ``valid/color_code_666_d3_check_readouts.qecx``.
    """
    code = readouts_qecx_dict["code"]
    code_data = CSSCodeData(
        n=code["n"], k=code["k"], d=code["d"],
        H_X=np.array(code["H_X"], dtype=np.uint8),
        H_Z=np.array(code["H_Z"], dtype=np.uint8),
        logical_operators_X=tuple(PauliProductOperator.from_big_endian(s) for s in code["logical_operators"]["X"]),
        logical_operators_Z=tuple(PauliProductOperator.from_big_endian(s) for s in code["logical_operators"]["Z"]))
    return QECXDocument(code_data, code_name="color_code_666_d3")


def _direct_data_measurement(
        readouts_qecx_dict: dict, **decl_fields: tuple[int, ...]
) -> tuple[QECXDocument, DataMeasurementVariant, TransversalReadoutCregDecl]:
    """The readouts fixture's ``direct`` Z-basis data measurement, its ``H_Z`` readout carrying ``decl_fields``.

    Every data qubit is measured into the 7-bit ``c_data_meas``, as in the
    fixture's variant. Returns the color-code document, the variant and its
    readout declaration.
    """
    doc = _readouts_code_document(readouts_qecx_dict)
    qreg = _data_register(doc)
    c_data_meas = ClassicalRegister(qreg.size, "c_data_meas")
    circuit = QuantumCircuit(qreg, c_data_meas)
    circuit.measure(qreg, c_data_meas)
    decl = TransversalReadoutCregDecl(name=c_data_meas.name, source=SyndromeSource.H_Z, **decl_fields)
    variant = DataMeasurementVariant(
        name="direct", circuit=circuit,
        registers={qreg: data_register_decl(doc),
                   c_data_meas: DynamicRegisterDecl(scope=RegisterScope.OUTPUT, size=qreg.size)},
        fault_tolerant=False, basis=MeasurementBasis.Z, result_creg=c_data_meas,
        transversal_readout_cregs=(decl,))
    return doc, variant, decl


def _partially_reading_preparation(
        readouts_qecx_dict: dict, *, indices: tuple[int, ...] | None
) -> tuple[QECXDocument, StatePreparationVariant, TransversalReadoutCregDecl]:
    """A ``0`` preparation of the color code reading data qubits 0 to 5 into a 6-bit transversal readout of ``H_Z``.

    The data qubits are reset, as in the readouts fixture's
    ``reset_and_project`` preparation, qubits 0 to 5 are measured, as in its
    ``direct`` data measurement, and the gates of its ``css_encoder``
    preparation then prepare |0_L⟩; ``qubits`` is ``(0, ..., 5)``. Returns
    the color-code document, the variant and its readout declaration.
    """
    doc = _readouts_code_document(readouts_qecx_dict)
    qreg = _data_register(doc)
    c_read = ClassicalRegister(6, "c_read")
    circuit = QuantumCircuit(qreg, c_read)
    circuit.reset(qreg)
    for i in range(c_read.size):
        circuit.measure(qreg[i], c_read[i])
    # The css_encoder gates of valid/color_code_666_d3_check_readouts.qecx.
    for i in (0, 1, 2):
        circuit.h(qreg[i])
    for control, target in ((0, 3), (0, 4), (0, 5), (1, 3), (1, 4), (1, 6), (2, 3), (2, 5), (2, 6)):
        circuit.cx(qreg[control], qreg[target])
    decl = TransversalReadoutCregDecl(
        name=c_read.name, source=SyndromeSource.H_Z, indices=indices, qubits=tuple(range(c_read.size)))
    variant = StatePreparationVariant(
        name="reset_and_read", circuit=circuit,
        registers={qreg: data_register_decl(doc),
                   c_read: DynamicRegisterDecl(scope=RegisterScope.OUTPUT, size=c_read.size)},
        fault_tolerant=False, state="0", transversal_readout_cregs=(decl,))
    return doc, variant, decl


def _projecting_preparation_with_indices(
        *, indices: tuple[int, ...]) -> tuple[QECXDocument, StatePreparationVariant, SyndromeCregDecl]:
    """The [[4, 2, 2]] projecting preparation, its one-bit ``H_X`` readout selecting ``indices``.

    Returns the [[4, 2, 2]] document, the variant and its readout declaration.
    """
    doc, ancilla = build_chain_document_with_ancilla()
    variant, decl = _projecting_preparation(doc, ancilla, SyndromeSource.H_X)
    decl = dataclasses.replace(decl, indices=indices)
    return doc, dataclasses.replace(variant, syndrome_cregs=(decl,)), decl


# Shape mismatches of a readout declaration, each mirrored by a readouts
# fixture mutation: (builder, entry kind, key, variant name, field, entry
# keys set, rule). The builder takes the readouts dict and returns the
# document, the variant and the offending declaration.
_READOUT_SHAPE_CASES = {
    "transversal-register_size": (
        lambda d: _direct_data_measurement(d, qubits=(0, 1, 2, 3, 4, 5), indices=(0, 1)),
        "data_measurement", "Z", "direct", "transversal_readout_cregs",
        {"qubits": [0, 1, 2, 3, 4, 5], "indices": [0, 1]}, _TRO_REG_SIZE),
    "transversal-qubit_out_of_range": (
        lambda d: _direct_data_measurement(d, qubits=(0, 1, 2, 3, 4, 5, 7), indices=(0, 1)),
        "data_measurement", "Z", "direct", "transversal_readout_cregs",
        {"qubits": [0, 1, 2, 3, 4, 5, 7], "indices": [0, 1]}, _TRO_QUBITS_RANGE),
    "transversal-index_out_of_range": (
        lambda d: _direct_data_measurement(d, qubits=(0, 1, 2, 3, 4, 5, 6), indices=(0, 1, 3)),
        "data_measurement", "Z", "direct", "transversal_readout_cregs",
        {"qubits": [0, 1, 2, 3, 4, 5, 6], "indices": [0, 1, 3]}, _TRO_INDICES_RANGE),
    "transversal-coverage": (
        lambda d: _partially_reading_preparation(d, indices=None),
        "data_measurement", "Z", "direct", "transversal_readout_cregs",
        {"qubits": [0, 1, 2, 3, 4, 5]}, _TRO_COVERAGE),
    "syndrome-register_size": (
        lambda _d: _projecting_preparation_with_indices(indices=(0, 0)),
        "state_preparation", "0", "reset_and_project", "syndrome_cregs",
        {"indices": [0, 1]}, _SYN_REG_SIZE),
    "syndrome-index_out_of_range": (
        lambda _d: _projecting_preparation_with_indices(indices=(1,)),
        "state_preparation", "0", "reset_and_project", "syndrome_cregs",
        {"indices": [0, 1, 3]}, _SYN_INDICES_RANGE),
}


@pytest.mark.parametrize("case", list(_READOUT_SHAPE_CASES), ids=list(_READOUT_SHAPE_CASES))
def test_add_operation_rejects_readout_shape_mismatch(readouts_qecx_dict: dict, case: str) -> None:
    """A readout declaration whose shape does not fit its register or the code is rejected on a non-syndrome variant.

    The declaration is the offender, under the rule the engine reports for
    the mirrored mutation. Each typed case fails one rule only: the 7-bit
    transversal register reads qubits 0 to 5; a qubit is 7 on a 7-qubit
    code; an index is 3 over three rows, which the coverage check, seeing
    the full ``qubits`` list, skips; the 6-bit register reads qubits 0 to 5
    while row 2 of ``H_Z`` acts on qubit 6; the one-bit syndrome
    register carries two indices; its one index is past the single row. A
    check left on syndrome-measurement variants registers the variant.
    """
    build, kind, key, variant_name, field, entry_keys, rule = _READOUT_SHAPE_CASES[case]
    assert_engine_flags(
        readouts_qecx_dict,
        lambda d: readouts_variant(d, kind, key, variant_name)[field][0].update(entry_keys),
        rule)
    doc, variant, decl = build(readouts_qecx_dict)
    with pytest.raises(QECXAuthoringError) as exc:
        doc.add_operation(variant)
    assert exc.value.rule == rule
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is decl


def test_add_operation_registers_partial_readout_of_rows_inside_its_qubits(readouts_qecx_dict: dict) -> None:
    """A 6-bit readout of qubits 0 to 5 declaring only rows 0 and 1 of ``H_Z`` registers.

    Rows 0 and 1 act on qubits within 0 to 5. A coverage check reading every
    row of the source, rather than the declared ones, rejects it.
    """
    doc, variant, _decl = _partially_reading_preparation(readouts_qecx_dict, indices=(0, 1))
    doc.add_operation(variant)
    assert doc.state_preparations["0"].default is variant


# ---------------------------------------------------------------------------
# set_default
# ---------------------------------------------------------------------------


def test_set_default_promotes_registered_variant() -> None:
    """set_default makes a registered variant its group's default."""
    doc = build_document()
    first = make_state_preparation_variant(doc, name="first", state="00")
    second = make_state_preparation_variant(doc, name="second", state="00")
    doc.add_operation(first)
    doc.add_operation(second)
    doc.set_default(second)
    assert doc.state_preparations["00"].default is second


def test_set_default_rejects_unregistered_variant() -> None:
    """set_default on a variant that is not the registered object of its group is rejected with QECXAuthoringError."""
    # Membership is by object identity, which the serialized default field cannot express, so no engine-rule mirror.
    doc = build_document()
    doc.add_operation(make_state_preparation_variant(doc, name="prep", state="00"))
    stranger = make_state_preparation_variant(doc, name="prep", state="00")
    with pytest.raises(QECXAuthoringError) as exc:
        doc.set_default(stranger)
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is stranger


# ---------------------------------------------------------------------------
# Error-correction cycles
# ---------------------------------------------------------------------------


def test_add_error_correction_cycle_variant_registers_first_as_default() -> None:
    """The first error-correction-cycle variant registered becomes the section default."""
    doc = build_document()
    synd = make_syndrome_measurement_variant(doc, name="empty")
    doc.add_operation(synd)
    cycle = ECCycleVariant(
        name="standard", steps=(ECCycleStep(measurement=synd),), fault_tolerant=False)
    doc.add_error_correction_cycle_variant(cycle)
    assert doc.error_correction_cycles.default is cycle


def test_add_error_correction_cycle_variant_rejects_unregistered_measurement(css_qecx_dict: dict) -> None:
    """A cycle step whose measurement is not a registered syndrome variant is rejected, agreeing with ECC_MEASUREMENT_REF."""
    assert_engine_flags(
        css_qecx_dict,
        lambda d: d["error_correction_cycle"]["variants"]["standard"]["steps"][0].__setitem__(
            "measurement", "ghost"),
        _ECC_MEASUREMENT_REF)
    doc = build_document()
    stray = make_syndrome_measurement_variant(doc, name="empty")
    cycle = ECCycleVariant(
        name="standard", steps=(ECCycleStep(measurement=stray),), fault_tolerant=False)
    with pytest.raises(QECXAuthoringError) as exc:
        doc.add_error_correction_cycle_variant(cycle)
    assert exc.value.rule == _ECC_MEASUREMENT_REF
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is stray


def test_add_error_correction_cycle_variant_rejects_duplicate_name() -> None:
    """A second cycle variant reusing a registered name is rejected with QECXAuthoringError."""
    # Cycle variants are keyed by unique name in the serialized form, so a duplicate has no engine-rule mirror.
    doc = build_document()
    synd = make_syndrome_measurement_variant(doc, name="empty")
    doc.add_operation(synd)
    first = ECCycleVariant(
        name="standard", steps=(ECCycleStep(measurement=synd),), fault_tolerant=False)
    doc.add_error_correction_cycle_variant(first)
    duplicate = ECCycleVariant(
        name="standard", steps=(ECCycleStep(measurement=synd),), fault_tolerant=False)
    with pytest.raises(QECXAuthoringError) as exc:
        doc.add_error_correction_cycle_variant(duplicate)
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is first


def test_add_error_correction_cycle_variant_rejects_unresolvable_repeat_ref(css_qecx_dict: dict) -> None:
    """A parametric repeat that addresses no field of the document is rejected, agreeing with ECC_REF_RESOLVE."""
    assert_engine_flags(
        css_qecx_dict,
        lambda d: d["error_correction_cycle"]["variants"]["scaled"]["steps"][0][
            "repeat"].__setitem__("ref", "code.does_not_exist"),
        _ECC_REF_RESOLVE)
    doc = build_document()
    synd = make_syndrome_measurement_variant(doc, name="empty")
    doc.add_operation(synd)
    bad_ref = ScalarRef("code.does_not_exist")
    cycle = ECCycleVariant(
        name="scaled", steps=(ECCycleStep(measurement=synd, repeat=bad_ref),),
        fault_tolerant=False)
    with pytest.raises(QECXAuthoringError) as exc:
        doc.add_error_correction_cycle_variant(cycle)
    assert exc.value.rule == _ECC_REF_RESOLVE
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is bad_ref


def test_add_error_correction_cycle_variant_keyword_form_matches_object_form() -> None:
    """The keyword form registers a cycle variant equal to the object form's and returns it."""
    doc = build_document()
    synd = make_syndrome_measurement_variant(doc, name="empty")
    doc.add_operation(synd)
    expected = ECCycleVariant(
        name="standard", steps=(ECCycleStep(measurement=synd),), fault_tolerant=False)
    returned = doc.add_error_correction_cycle_variant(
        name="standard", steps=(ECCycleStep(measurement=synd),), fault_tolerant=False)
    assert doc.error_correction_cycles.default == expected
    assert returned is doc.error_correction_cycles.default


def test_add_error_correction_cycle_variant_rejects_object_and_field_keyword() -> None:
    """Passing both a cycle object and a field keyword raises ValueError."""
    doc = build_document()
    synd = make_syndrome_measurement_variant(doc, name="empty")
    cycle = ECCycleVariant(
        name="standard", steps=(ECCycleStep(measurement=synd),), fault_tolerant=False)
    with pytest.raises(ValueError):
        doc.add_error_correction_cycle_variant(cycle, name=cycle.name)


def test_add_error_correction_cycle_variant_object_form_allows_make_default_keyword() -> None:
    """make_default is a verb keyword, not a field, so the object form with make_default registers and returns the variant."""
    doc = build_document()
    synd = make_syndrome_measurement_variant(doc, name="empty")
    doc.add_operation(synd)
    cycle = ECCycleVariant(
        name="standard", steps=(ECCycleStep(measurement=synd),), fault_tolerant=False)
    returned = doc.add_error_correction_cycle_variant(cycle, make_default=True)
    assert returned is doc.error_correction_cycles.default


def test_add_error_correction_cycle_variant_keyword_form_missing_steps_surfaces_dataclass_error() -> None:
    """Omitting the required steps in the keyword form surfaces ECCycleVariant's own missing-argument error."""
    doc = build_document()
    with pytest.raises(TypeError, match=r"'steps'"):
        doc.add_error_correction_cycle_variant(name="standard")


def test_add_error_correction_cycle_variant_rejects_object_and_explicit_none_field() -> None:
    """Passing a cycle object alongside an explicit None field keyword raises ValueError, locking the unset-vs-None guard."""
    doc = build_document()
    synd = make_syndrome_measurement_variant(doc, name="empty")
    cycle = ECCycleVariant(
        name="standard", steps=(ECCycleStep(measurement=synd),), fault_tolerant=False)
    with pytest.raises(ValueError):
        doc.add_error_correction_cycle_variant(cycle, fault_tolerant=None)


# ---------------------------------------------------------------------------
# Decoders
# ---------------------------------------------------------------------------


def test_add_decoder_registers_by_slug() -> None:
    """A registered decoder appears in decoder_config keyed by its slug."""
    doc = build_document()
    entry = DecoderEntry(slug="pymatching")
    doc.add_decoder(entry)
    assert doc.decoder_config["pymatching"] is entry


def test_add_decoder_rejects_duplicate_slug() -> None:
    """A second decoder under an existing slug is rejected with QECXAuthoringError."""
    # Decoders are keyed by unique slug in the serialized form, so a duplicate has no engine-rule mirror.
    doc = build_document()
    first = DecoderEntry(slug="pymatching")
    doc.add_decoder(first)
    duplicate = DecoderEntry(slug="pymatching")
    with pytest.raises(QECXAuthoringError) as exc:
        doc.add_decoder(duplicate)
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is first


def test_add_decoder_rejects_invalid_tag_source(color_code_qecx_dict: dict) -> None:
    """A decoder tag whose source is invalid for the code type is rejected, agreeing with DECODER_TAG_ANCHOR."""
    assert_engine_flags(
        color_code_qecx_dict,
        lambda d: d.__setitem__("decoder_config", {"chromobius": {"color": {"gauge_X": [0]}}}),
        _DECODER_TAG_ANCHOR)
    doc = build_document()
    tag = DecoderTag(name="color", by_source={SyndromeSource.GAUGE_X: [0]})
    entry = DecoderEntry(slug="chromobius", tags=(tag,))
    with pytest.raises(QECXAuthoringError) as exc:
        doc.add_decoder(entry)
    assert exc.value.rule == _DECODER_TAG_ANCHOR
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is tag


def test_add_decoder_rejects_source_value_length_mismatch(color_code_qecx_dict: dict) -> None:
    """A by-source value whose length is not the source's operator count is rejected, agreeing with DECODER_SOURCE_LENGTH."""
    assert_engine_flags(
        color_code_qecx_dict,
        lambda d: d.__setitem__("decoder_config", {"chromobius": {"color": {"H_X": [0, 0, 0]}}}),
        _DECODER_SOURCE_LENGTH)
    doc = build_document()
    tag = DecoderTag(name="color", by_source={SyndromeSource.H_X: [0]})
    entry = DecoderEntry(slug="chromobius", tags=(tag,))
    with pytest.raises(QECXAuthoringError) as exc:
        doc.add_decoder(entry)
    assert exc.value.rule == _DECODER_SOURCE_LENGTH
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is tag


def test_add_decoder_rejects_override_length_mismatch(color_code_qecx_dict: dict) -> None:
    """An override value whose length is not its register size is rejected, agreeing with DECODER_SYNDROME_CREG_LENGTH."""
    assert_engine_flags(
        color_code_qecx_dict,
        lambda d: d.__setitem__("decoder_config", {"chromobius": {"color": {
            "syndrome_measurement": {"sequential": {"c_x_syndrome": [0, 0]}}}}}),
        _DECODER_SYNDROME_CREG_LENGTH)
    chain = build_referrer_chain(with_cycle=False, with_decoder=False)
    doc = chain.document
    tag = DecoderTag(
        name="x_detectors",
        overrides={chain.syndrome_variant: {chain.syndrome_creg: [0, 0]}})
    entry = DecoderEntry(slug="pymatching", tags=(tag,))
    with pytest.raises(QECXAuthoringError) as exc:
        doc.add_decoder(entry)
    assert exc.value.rule == _DECODER_SYNDROME_CREG_LENGTH
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is tag


def test_add_decoder_rejects_unregistered_override_variant(color_code_qecx_dict: dict) -> None:
    """A decoder override citing an unregistered syndrome variant is rejected, agreeing with DECODER_SYNDROME_VARIANT."""
    assert_engine_flags(
        color_code_qecx_dict,
        lambda d: d.__setitem__("decoder_config", {"chromobius": {"color": {
            "syndrome_measurement": {"bogus_variant": {"c_x_syndrome": [0] * 8}}}}}),
        _DECODER_SYNDROME_VARIANT)
    chain = build_referrer_chain(with_cycle=False, with_decoder=False)
    doc = chain.document
    stray, stray_creg = make_chain_syndrome_variant(doc, chain.ancilla, name="stray")
    tag = DecoderTag(name="x_detectors", overrides={stray: {stray_creg: [0]}})
    entry = DecoderEntry(slug="pymatching", tags=(tag,))
    with pytest.raises(QECXAuthoringError) as exc:
        doc.add_decoder(entry)
    assert exc.value.rule == _DECODER_SYNDROME_VARIANT
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is stray


def test_add_decoder_rejects_override_register_not_in_variant(color_code_qecx_dict: dict) -> None:
    """A decoder override citing a register absent from its variant is rejected, agreeing with DECODER_SYNDROME_CREG."""
    assert_engine_flags(
        color_code_qecx_dict,
        lambda d: d.__setitem__("decoder_config", {"chromobius": {"color": {
            "syndrome_measurement": {"sequential": {"no_such_creg": [0] * 8}}}}}),
        _DECODER_SYNDROME_CREG)
    chain = build_referrer_chain(with_cycle=False, with_decoder=False)
    doc = chain.document
    alien = ClassicalRegister(1, "c_alien")
    tag = DecoderTag(
        name="x_detectors", overrides={chain.syndrome_variant: {alien: [0]}})
    entry = DecoderEntry(slug="pymatching", tags=(tag,))
    with pytest.raises(QECXAuthoringError) as exc:
        doc.add_decoder(entry)
    assert exc.value.rule == _DECODER_SYNDROME_CREG
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is alien


def test_add_decoder_rejects_override_register_of_variant_without_syndrome_cregs(readouts_qecx_dict: dict) -> None:
    """An override on a register of a syndrome variant without ``syndrome_cregs`` is rejected with DECODER_SYNDROME_CREG_DECLARED.

    ``steane_ec`` of ``valid/color_code_666_d3_check_readouts.qecx``
    declares its check readouts through ``transversal_readout_cregs`` only,
    so none of its registers, ``c_x`` included, is a syndrome register an
    override may address. A check reading the absent field as declaring no
    register refuses the override with ``c_x`` as the offender; one
    iterating the absent field raises a different error.
    """
    doc = QECXDocument.from_dict(readouts_qecx_dict)
    variant = doc.syndrome_measurements.variants["steane_ec"]
    c_x = next(creg for creg in variant.circuit.cregs if creg.name == "c_x")
    tag = DecoderTag(name="x_detectors", overrides={variant: {c_x: [0] * c_x.size}})
    with pytest.raises(QECXAuthoringError) as exc:
        doc.add_decoder(DecoderEntry(slug="override_on_transversal_round", tags=(tag,)))
    assert exc.value.rule == _DECODER_SYNDROME_CREG_DECLARED
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is c_x


def _unlist_c_x_syndrome(d: dict) -> None:
    """Keep the first ``syndrome_cregs`` entry of the readouts document's ``sequential`` variant, unlisting ``c_x_syndrome``."""
    del readouts_variant(d, "syndrome_measurement", None, "sequential")["syndrome_cregs"][1:]


def test_add_decoder_rejects_override_register_unlisted_in_syndrome_cregs(readouts_qecx_dict: dict) -> None:
    """An override citing a register its variant declares but does not list is rejected under DECODER_SYNDROME_CREG_DECLARED.

    ``sequential`` lists ``c_z_syndrome`` only, while still declaring the
    3-bit ``c_x_syndrome``. A check reading only whether the variant has
    ``syndrome_cregs`` accepts the override; one reporting the register
    under ``DECODER_SYNDROME_CREG`` gives another rule.
    """
    def add_override(d: dict) -> None:
        _unlist_c_x_syndrome(d)
        d["decoder_config"]["chromobius"]["color"]["syndrome_measurement"] = {"sequential": {"c_x_syndrome": [0] * 3}}

    assert_engine_flags(readouts_qecx_dict, add_override, _DECODER_SYNDROME_CREG_DECLARED)
    unlisted = deepcopy(readouts_qecx_dict)
    _unlist_c_x_syndrome(unlisted)
    doc = QECXDocument.from_dict(unlisted)
    variant = doc.syndrome_measurements.variants["sequential"]
    c_x_syndrome = next(creg for creg in variant.circuit.cregs if creg.name == "c_x_syndrome")
    tag = DecoderTag(name="x_detectors", overrides={variant: {c_x_syndrome: [0] * c_x_syndrome.size}})
    with pytest.raises(QECXAuthoringError) as exc:
        doc.add_decoder(DecoderEntry(slug="override_on_unlisted_register", tags=(tag,)))
    assert exc.value.rule == _DECODER_SYNDROME_CREG_DECLARED
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is c_x_syndrome


def test_add_decoder_reports_undeclared_override_registers_before_unlisted_ones(readouts_qecx_dict: dict) -> None:
    """An override citing an undeclared register and a declared unlisted one is rejected with DECODER_SYNDROME_CREG alone.

    ``steane_ec`` declares ``c_x`` but no ``syndrome_cregs``, and
    ``c_alien`` is no register of it; the undeclared ``c_alien`` is the one
    offender. A check grouping both registers under one rule names both
    offenders; one checking the listing first raises
    ``DECODER_SYNDROME_CREG_DECLARED``.
    """
    doc = QECXDocument.from_dict(readouts_qecx_dict)
    variant = doc.syndrome_measurements.variants["steane_ec"]
    c_x = next(creg for creg in variant.circuit.cregs if creg.name == "c_x")
    alien = ClassicalRegister(1, "c_alien")
    tag = DecoderTag(name="x_detectors", overrides={variant: {c_x: [0] * c_x.size, alien: [0]}})
    with pytest.raises(QECXAuthoringError) as exc:
        doc.add_decoder(DecoderEntry(slug="override_on_two_registers", tags=(tag,)))
    assert exc.value.rule == _DECODER_SYNDROME_CREG
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is alien


def test_add_operation_accepts_syndrome_variant_declaring_only_transversal_readouts(
        readouts_qecx_dict: dict) -> None:
    """A syndrome variant declaring its readouts only through ``transversal_readout_cregs`` is added.

    Adding a variant runs the source and register-size checks of its
    ``syndrome_cregs``; for ``steane_ec`` of
    ``valid/color_code_666_d3_check_readouts.qecx``, which leaves that
    field absent, a check reading the absent field as declaring nothing
    accepts the copy, while one iterating the absent field raises
    ``TypeError``.
    """
    doc = QECXDocument.from_dict(readouts_qecx_dict)
    copy = dataclasses.replace(doc.syndrome_measurements.variants["steane_ec"], name="steane_ec_copy")
    assert copy.syndrome_cregs is None
    doc.add_operation(copy)
    assert doc.syndrome_measurements.variants["steane_ec_copy"] == copy


def test_add_decoder_tag_rejects_unregistered_slug() -> None:
    """add_decoder_tag on a slug no decoder carries raises QECXAuthoringError with an empty offenders tuple."""
    doc = build_document()
    with pytest.raises(QECXAuthoringError) as exc:
        doc.add_decoder_tag("absent", _decoder_tag())
    assert exc.value.offenders == ()


def test_add_decoder_tag_returns_rebuilt_entry_under_slug() -> None:
    """add_decoder_tag returns the rebuilt decoder entry, now the one registered under the slug."""
    doc = build_document()
    doc.add_decoder(DecoderEntry(slug="chromobius"))
    rebuilt = doc.add_decoder_tag("chromobius", _decoder_tag())
    assert doc.decoder_config["chromobius"] is rebuilt


def test_add_decoder_keyword_form_matches_object_form() -> None:
    """The keyword form registers the same decoder and returns it, matching the object form."""
    obj = DecoderEntry(slug="pymatching", parameters={"weights": "uniform"})
    doc_obj = build_document()
    returned_obj = doc_obj.add_decoder(obj)
    doc_kw = build_document()
    returned_kw = doc_kw.add_decoder(slug=obj.slug, parameters=dict(obj.parameters))
    assert doc_kw.decoder_config[obj.slug] == doc_obj.decoder_config[obj.slug]
    assert returned_obj is obj
    assert returned_kw is doc_kw.decoder_config[obj.slug]


def test_add_decoder_rejects_object_and_field_keyword() -> None:
    """Passing both a decoder object and a field keyword raises ValueError."""
    entry = DecoderEntry(slug="pymatching")
    doc = build_document()
    with pytest.raises(ValueError):
        doc.add_decoder(entry, slug=entry.slug)


def test_add_decoder_keyword_form_missing_slug_surfaces_dataclass_error() -> None:
    """Omitting the required slug in the keyword form surfaces DecoderEntry's own missing-argument error."""
    doc = build_document()
    with pytest.raises(TypeError, match=r"'slug'"):
        doc.add_decoder(parameters={})


def test_add_decoder_tag_keyword_form_matches_object_form() -> None:
    """The keyword form attaches a tag equal to the object form's and returns the rebuilt entry."""
    expected_tag = _decoder_tag()
    doc = build_document()
    doc.add_decoder(DecoderEntry(slug="chromobius"))
    returned = doc.add_decoder_tag(
        "chromobius", name=expected_tag.name, by_source=dict(expected_tag.by_source))
    assert doc.decoder_config["chromobius"].tags[-1] == expected_tag
    assert returned is doc.decoder_config["chromobius"]


def test_add_decoder_tag_rejects_object_and_field_keyword() -> None:
    """Passing both a tag object and a DecoderTag field keyword raises ValueError."""
    tag = _decoder_tag()
    doc = build_document()
    doc.add_decoder(DecoderEntry(slug="chromobius"))
    with pytest.raises(ValueError):
        doc.add_decoder_tag("chromobius", tag, name=tag.name)


def test_add_decoder_tag_keyword_form_missing_name_surfaces_dataclass_error() -> None:
    """Omitting the required name in the keyword form surfaces DecoderTag's own missing-argument error."""
    doc = build_document()
    doc.add_decoder(DecoderEntry(slug="chromobius"))
    with pytest.raises(TypeError, match=r"'name'"):
        doc.add_decoder_tag("chromobius", by_source={SyndromeSource.H_X: []})


# ---------------------------------------------------------------------------
# References
# ---------------------------------------------------------------------------


def test_add_reference_registers_in_order() -> None:
    """References register into the bibliography in call order."""
    doc = build_document()
    first = _steane_reference()
    second = Reference(key="fowler2012", arxiv="1208.0928")
    doc.add_reference(first)
    doc.add_reference(second)
    assert doc.references == (first, second)


def test_add_reference_equal_resubmission_is_noop() -> None:
    """Re-registering an equal reference leaves the bibliography unchanged."""
    doc = build_document()
    doc.add_reference(_steane_reference())
    doc.add_reference(_steane_reference())
    assert doc.references == (_steane_reference(),)


def test_add_reference_rejects_differing_entry_under_same_key(css_qecx_dict: dict) -> None:
    """A differing reference sharing a registered key is rejected, agreeing with REF_KEY_UNIQUE."""
    assert_engine_flags(
        css_qecx_dict,
        lambda d: d["properties"]["references"].append(
            {"key": d["properties"]["references"][0]["key"], "doi": "10.9999/dup"}),
        _REF_KEY_UNIQUE)
    doc = build_document()
    first = _steane_reference(title="A")
    doc.add_reference(first)
    differing = _steane_reference(title="B")
    with pytest.raises(QECXAuthoringError) as exc:
        doc.add_reference(differing)
    assert exc.value.rule == _REF_KEY_UNIQUE
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is first


def test_add_reference_keyword_form_matches_object_form() -> None:
    """The keyword form registers the same bibliography and returns the same reference as the object form."""
    obj = _steane_reference()
    doc_obj = build_document()
    returned_obj = doc_obj.add_reference(obj)
    doc_kw = build_document()
    returned_kw = doc_kw.add_reference(key=obj.key, doi=obj.doi)
    assert doc_kw.references == doc_obj.references
    assert returned_obj is obj
    assert returned_kw == doc_kw.references[0]


def test_add_reference_rejects_object_and_field_keyword() -> None:
    """Passing both a reference object and a field keyword raises ValueError."""
    ref = _steane_reference()
    doc = build_document()
    with pytest.raises(ValueError):
        doc.add_reference(ref, doi=ref.doi)


def test_add_reference_keyword_form_missing_key_surfaces_dataclass_error() -> None:
    """Omitting the required key in the keyword form surfaces Reference's own missing-argument error."""
    doc = build_document()
    with pytest.raises(TypeError, match=r"'key'"):
        doc.add_reference(doi="10.1103/PhysRevA.54.4741")


# ---------------------------------------------------------------------------
# Operation accessors and the operations mapping
# ---------------------------------------------------------------------------


def test_operation_accessors_return_their_set_types() -> None:
    """Each operation accessor returns its operation-set type."""
    doc = build_document()
    assert isinstance(doc.state_preparations, StatePreparationSet)
    assert isinstance(doc.resets, ResetSet)
    assert isinstance(doc.data_measurements, DataMeasurementSet)
    assert isinstance(doc.syndrome_measurements, SyndromeMeasurementSet)
    assert isinstance(doc.logical_gates, LogicalGateSet)
    assert isinstance(doc.logical_measurements, LogicalMeasurementSet)


def test_operations_maps_registered_types_to_accessor_views() -> None:
    """Each registered operation type is keyed by its operations_key and maps to the accessor view object."""
    doc = build_document()
    doc.add_operation(make_state_preparation_variant(doc, name="prep", state="00"))
    doc.add_operation(make_syndrome_measurement_variant(doc, name="empty"))
    keys = set(doc.operations)
    assert {StatePreparationSet.operations_key, SyndromeMeasurementSet.operations_key} <= keys
    assert doc.operations[StatePreparationSet.operations_key] is doc.state_preparations
    assert doc.operations[SyndromeMeasurementSet.operations_key] is doc.syndrome_measurements


def test_logical_gates_find_resolves_registered_signature() -> None:
    """logical_gates.find returns the registered variant for its signature and None for an unknown one."""
    doc = build_document()
    variant = make_logical_h_variant(doc, name="plain", block=0)
    doc.add_operation(variant)
    signature = (Operand(block=0, logical_qubit=0),)
    assert doc.logical_gates.find("h", signature) is variant
    assert doc.logical_gates.find("h", (Operand(block=0, logical_qubit=1),)) is None


def test_logical_measurements_find_resolves_registered_signature() -> None:
    """logical_measurements.find returns the registered variant for its observable and signature and None for an unknown one."""
    doc = build_document()
    qreg = _data_register(doc)
    a_meas = QuantumRegister(1, "a_meas")
    c_result = ClassicalRegister(1, "c_result")
    circuit = QuantumCircuit(qreg, a_meas, c_result)
    circuit.reset(a_meas[0])
    circuit.h(a_meas[0])
    circuit.cx(a_meas[0], qreg[0])
    circuit.cz(a_meas[0], qreg[1])
    circuit.h(a_meas[0])
    circuit.measure(a_meas[0], c_result[0])
    observable = PauliProductOperator.from_big_endian("XZ")
    signature = (Operand(block=0, logical_qubit=0), Operand(block=0, logical_qubit=1))
    variant = LogicalMeasurementVariant(
        name="bare_ancilla", circuit=circuit,
        registers={qreg: data_register_decl(doc, block_index=0),
                   a_meas: DynamicRegisterDecl(scope=RegisterScope.SCRATCH, size=1),
                   c_result: DynamicRegisterDecl(scope=RegisterScope.OUTPUT, size=1)},
        fault_tolerant=False, observable=observable, operands=signature,
        result_creg=c_result)
    doc.add_operation(variant)
    assert doc.logical_measurements.find(observable, signature) is variant
    other = PauliProductOperator.from_big_endian("ZZ")
    assert doc.logical_measurements.find(other, signature) is None


# ---------------------------------------------------------------------------
# Completeness preview
# ---------------------------------------------------------------------------


def test_missing_returns_findings_tuple_for_incomplete_document() -> None:
    """missing() returns a tuple of validation findings, non-empty for a freshly built, incomplete document."""
    doc = build_document()
    unmet = doc.missing()
    assert isinstance(unmet, tuple)
    assert unmet
    assert all(isinstance(finding, ValidationError) for finding in unmet)


# ---------------------------------------------------------------------------
# Viewer access
# ---------------------------------------------------------------------------


def test_view_header_shows_the_format_version() -> None:
    """The viewer of an authored document shows the document's format version in its HTML header."""
    document = build_document()
    html = document.view(circuit_mode="none")._repr_html_()
    assert f"QECX v{document.to_dict()['qec_version']}" in html


def test_view_applies_overrides_on_top_of_the_current_default_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """view() starts from DEFAULT_VIEWER_CONFIG as currently set, applies its overrides, and leaves the default unchanged."""
    # A changed default tells a viewer built from DEFAULT_VIEWER_CONFIG apart from one built from ViewerConfig().
    monkeypatch.setattr(DEFAULT_VIEWER_CONFIG, "circuit_scale", 2.5)
    assert DEFAULT_VIEWER_CONFIG != ViewerConfig() and DEFAULT_VIEWER_CONFIG.circuit_mode != "text"
    default_before = dataclasses.replace(DEFAULT_VIEWER_CONFIG)
    viewer = build_document().view(circuit_mode="text")
    assert viewer.config == dataclasses.replace(default_before, circuit_mode="text")
    assert DEFAULT_VIEWER_CONFIG == default_before


def test_view_applies_overrides_on_top_of_a_passed_config() -> None:
    """view(config=...) starts from the passed config, applies its overrides, and leaves that config and the default unchanged."""
    # figure_format differs from the default, so a viewer built from DEFAULT_VIEWER_CONFIG instead of cfg fails the check.
    cfg = ViewerConfig(figure_format="svg")
    assert cfg != DEFAULT_VIEWER_CONFIG and cfg.circuit_mode != "text"
    cfg_before = dataclasses.replace(cfg)
    default_before = dataclasses.replace(DEFAULT_VIEWER_CONFIG)
    viewer = build_document().view(config=cfg, circuit_mode="text")
    assert viewer.config == dataclasses.replace(cfg_before, circuit_mode="text")
    assert cfg == cfg_before
    assert DEFAULT_VIEWER_CONFIG == default_before
