"""Cascade, atomicity, stale-variable, removal-referrer, and section-verb contracts for QECXDocument edits."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from qecx import QECXAuthoringError, QECXDocument
from qecx.model import (
    CSSCodeData,
    CellPlacement,
    CoordinatePlacement,
    DecoderEntry,
    ECCycleStep,
    ECCycleVariant,
    InheritedRegisterDecl,
    PauliProductOperator,
    Properties,
    QubitLayout,
    Reference,
    RegisterPurpose,
    RegisterTemplateEntry,
    StabilizerCodeData,
)

from .conftest import (
    assert_engine_flags,
    build_chain_document_with_ancilla,
    build_document,
    build_referrer_chain,
    build_referrer_chain_css_code,
    build_trivial_css_code,
    chain_reference,
    make_chain_syndrome_variant,
    make_state_preparation_variant,
)

# Engine rule ids the removal-referrer failures mirror; each names the exact
# dangling-reference rule the removed node would leave behind.
_REG_INHERITED_REF = "REG_INHERITED_REF"
_ECC_MEASUREMENT_REF = "ECC_MEASUREMENT_REF"
_DECODER_SYNDROME_VARIANT = "DECODER_SYNDROME_VARIANT"
_REF_KEY_RESOLVE = "REF_KEY_RESOLVE"

# The re-check rule replace_code_data reports when a registered state key no
# longer fits the new code's logical-qubit count.
_STATE_KEY_LENGTH = "STATE_KEY_LENGTH"

# Placement rule ids the section-verb input checks mirror.
_LAYOUT_PLACEMENT_MAPPING_LEN = "LAYOUT_PLACEMENT_MAPPING_LEN"
_LAYOUT_PLACEMENT_COORD_COUNT = "LAYOUT_PLACEMENT_COORD_COUNT"
_LAYOUT_PLACEMENT_CELL_REQUIRES_CC = "LAYOUT_PLACEMENT_CELL_REQUIRES_CC"
_LAYOUT_PLACEMENT_VERTEX_RANGE = "LAYOUT_PLACEMENT_VERTEX_RANGE"
_LAYOUT_PLACEMENT_EDGE_RANGE = "LAYOUT_PLACEMENT_EDGE_RANGE"
_LAYOUT_PLACEMENT_FACE_RANGE = "LAYOUT_PLACEMENT_FACE_RANGE"
_LAYOUT_PLACEMENT_FACE_REQUIRED = "LAYOUT_PLACEMENT_FACE_REQUIRED"
_LAYOUT_PLACEMENT_COORD_DIM = "LAYOUT_PLACEMENT_COORD_DIM"
_LAYOUT_PLACEMENT_REG_NAME = "LAYOUT_PLACEMENT_REG_NAME"

# The uniqueness rule a colliding replacement citation key mirrors.
_REF_KEY_UNIQUE = "REF_KEY_UNIQUE"

# The re-check rule a cascade-rebuilt inherited register fails when its size no
# longer matches the replacement template entry.
_QASM_REGISTER_SIZE = "QASM_REGISTER_SIZE"

# The externalization payload name addressing a whole element, the code
# payload holding the logical-operator lists, and the properties payload
# holding the bibliography.
_WHOLE_ELEMENT = "."
_LOGICAL_OPERATORS = "logical_operators"
_BIBLIOGRAPHY_PAYLOAD = "references"


def _two_qubit_k1_css_code() -> CSSCodeData:
    """A two-qubit k=1 CSS code with a single ZZ check; the minimal code that shrinks the logical count to one."""
    return CSSCodeData(
        n=2, k=1, d=1,
        H_X=np.zeros((0, 2), dtype=np.uint8),
        H_Z=np.array([[1, 1]], dtype=np.uint8),
        logical_operators_X=(PauliProductOperator.from_big_endian("XX"),),
        logical_operators_Z=(PauliProductOperator.from_big_endian("ZI"),))


def _two_qubit_stabilizer_code() -> StabilizerCodeData:
    """The trivial two-qubit identity code in its stabilizer form (cites fixtures/trivial/stabilizer.qecx)."""
    return StabilizerCodeData(
        n=2, k=2, d=1, stabilizer_generators=(),
        logical_operators_X=(PauliProductOperator.from_big_endian("XI"),
                             PauliProductOperator.from_big_endian("IX")),
        logical_operators_Z=(PauliProductOperator.from_big_endian("ZI"),
                             PauliProductOperator.from_big_endian("IZ")))


def _document_with_bibliography() -> QECXDocument:
    """A document holding two bibliography entries (Steane 1996 cites the steane_7_1_3.qecx fixture)."""
    doc = build_document()
    doc.set_properties(Properties(description="Trivial identity code with a two-entry bibliography"))
    doc.add_reference(Reference(
        key="steane_1996",
        title="Error correcting codes in quantum theory",
        authors="A. M. Steane",
        year=1996,
        doi="10.1103/PhysRevLett.77.793"))
    doc.add_reference(chain_reference())
    return doc


def _drop_inherited_ancilla(d: dict) -> None:
    """Delete the syndrome ancilla template entry the syndrome variant still inherits."""
    del d["register_template"]["per_code_block"]["ancilla_qregs"]["syndrome"]


def _drop_cited_syndrome_variant(d: dict) -> None:
    """Delete a syndrome variant a cycle step still runs, keeping another so the variant set stays non-empty."""
    del d["operations"]["syndrome_measurement"]["variants"]["parallel"]


def _add_dangling_decoder_override(d: dict) -> None:
    """Install a decoder override citing a syndrome-measurement variant that is not declared."""
    d["decoder_config"] = {"pymatching": {"x_detectors": {"syndrome_measurement": {"ghost": {}}}}}


def _drop_cited_reference(d: dict) -> None:
    """Delete a bibliography entry a variant still cites."""
    d["properties"]["references"] = [
        r for r in d["properties"]["references"] if r["key"] != "mqt_qecc"]


def _shorten_state_prep_key(d: dict) -> None:
    """Rename a state-preparation key so its length no longer equals code.k."""
    prep = d["operations"]["state_preparation"]
    prep["0"] = prep.pop("00")


def _shrink_data_qreg_cell_mapping(d: dict) -> None:
    """Give the data-register cell placement fewer mapping entries than the register size."""
    d["qubit_layout"]["qubit_placement"]["data_qreg"]["mapping"] = [0, 1]


def _oversize_corner_coordinates(d: dict) -> None:
    """Give the coordinate-placed corner register more coordinate tuples than its size."""
    d["qubit_layout"]["qubit_placement"]["corner"]["coordinates"] = [[0.0, 0.0], [0.6, 0.6]]


def _drop_cell_complex(d: dict) -> None:
    """Delete the cell complex while cell placements still reference it."""
    del d["qubit_layout"]["cell_complex"]


def _empty_faces(d: dict) -> None:
    """Empty the face list while a face placement still references it."""
    d["qubit_layout"]["cell_complex"]["faces"] = []


def _reshape_corner_coordinate_dimension(d: dict) -> None:
    """Give the corner coordinate placement a tuple arity that disagrees with the embedding dimension."""
    d["qubit_layout"]["qubit_placement"]["corner"]["coordinates"] = [[0.0, 0.0, 0.0]]


def _add_placement_under_unregistered_name(d: dict) -> None:
    """Add a placement keyed by a register name absent from the template."""
    d["qubit_layout"]["qubit_placement"]["no_such_reg"] = {"cell": "vertex", "mapping": [0]}


def _widen_prep_qasm_data_register(d: dict) -> None:
    """Widen a state-prep variant's QASM data register beyond the inherited data_qreg size."""
    variant = d["operations"]["state_preparation"]["0"]["variants"]["non_ft"]
    variant["qasm"] = variant["qasm"].replace("qubit[7] q_data", "qubit[8] q_data")


def _append_reference_with_duplicate_key(d: dict) -> None:
    """Append a bibliography entry duplicating the first entry's key with different content."""
    refs = d["properties"]["references"]
    refs.append({"key": refs[0]["key"], "doi": "10.9999/dup"})


# ---------------------------------------------------------------------------
# Cascade closure and transitivity: a replace rewrites the full referrer closure
# ---------------------------------------------------------------------------


def test_replace_template_entry_rewrites_full_referrer_closure() -> None:
    """replace_template_entry rewrites the inherited decl, variant, cycle step, and decoder override onto the new entry."""
    chain = build_referrer_chain()
    doc = chain.document
    # Value-distinct in the non-key purpose_description; name and size stay load-bearing.
    new_entry = RegisterTemplateEntry("ancilla", 1, RegisterPurpose.SYNDROME, "rebuilt")
    returned = doc.replace_template_entry(chain.ancilla, new_entry)
    assert returned is new_entry
    assert doc.template_entry("ancilla") is new_entry
    rebuilt_variant = doc.syndrome_measurements["bare_ancilla"]
    inherited_targets = {
        decl.target for decl in rebuilt_variant.registers.values()
        if isinstance(decl, InheritedRegisterDecl)}
    assert new_entry in inherited_targets
    assert chain.ancilla not in inherited_targets
    assert doc.error_correction_cycles["standard"].steps[0].measurement is rebuilt_variant
    overrides = doc.decoder_config["pymatching"].tags[0].overrides
    assert any(k is rebuilt_variant for k in overrides)
    assert not any(k is chain.syndrome_variant for k in overrides)


def test_replace_operation_rewrites_cycle_step_and_decoder_override() -> None:
    """replace_operation rebuilds the referring cycle step and decoder override to the new variant."""
    chain = build_referrer_chain()
    doc = chain.document
    new_variant, _ = make_chain_syndrome_variant(doc, chain.ancilla, description="rebuilt")
    returned = doc.replace_operation(chain.syndrome_variant, new_variant)
    assert returned is new_variant
    assert doc.syndrome_measurements["bare_ancilla"] is new_variant
    assert doc.error_correction_cycles["standard"].steps[0].measurement is new_variant
    overrides = doc.decoder_config["pymatching"].tags[0].overrides
    assert any(k is new_variant for k in overrides)
    assert not any(k is chain.syndrome_variant for k in overrides)


def test_replace_reference_rewrites_citing_variant() -> None:
    """replace_reference rebuilds the citing variant to carry the new reference and registers it in place."""
    chain = build_referrer_chain()
    doc = chain.document
    new_ref = Reference(key="knill_2004", title="C4 code (revised note)", arxiv="quant-ph/0402171")
    returned = doc.replace_reference(chain.reference, new_ref)
    assert returned is new_ref
    assert new_ref in doc.references
    assert new_ref in doc.syndrome_measurements["bare_ancilla"].references


# ---------------------------------------------------------------------------
# Atomicity: a failing edit leaves the document untouched
# ---------------------------------------------------------------------------


def test_failing_replace_operation_leaves_document_unchanged() -> None:
    """A replace_operation that fails its add-time checks raises and leaves the document unchanged."""
    chain = build_referrer_chain()
    doc = chain.document
    before = doc.copy()
    ghost = RegisterTemplateEntry("ghost", 1, RegisterPurpose.SYNDROME)
    invalid_new, _ = make_chain_syndrome_variant(doc, ghost)
    with pytest.raises(QECXAuthoringError) as exc:
        doc.replace_operation(chain.syndrome_variant, invalid_new)
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is ghost
    assert doc == before


# ---------------------------------------------------------------------------
# Stale-variable semantics: the replaced object is no longer registered
# ---------------------------------------------------------------------------


def test_stale_variable_after_replace_operation_is_rejected() -> None:
    """After replace_operation the old variant is no longer registered, so verbs keyed on it by identity are rejected."""
    chain = build_referrer_chain(with_cycle=False, with_decoder=False)
    doc = chain.document
    old = chain.syndrome_variant
    new_variant, _ = make_chain_syndrome_variant(doc, chain.ancilla)
    doc.replace_operation(old, new_variant)
    with pytest.raises(QECXAuthoringError) as set_exc:
        doc.set_default(old)
    assert len(set_exc.value.offenders) == 1
    assert set_exc.value.offenders[0] is old
    with pytest.raises(QECXAuthoringError) as remove_exc:
        doc.remove_operation(old)
    assert len(remove_exc.value.offenders) == 1
    assert remove_exc.value.offenders[0] is old


# ---------------------------------------------------------------------------
# Removal referrer fail-fast: a remove raises while the target is referenced
# ---------------------------------------------------------------------------


def test_remove_template_entry_referenced_by_inherited_decl_is_rejected(steane_qecx_dict: dict) -> None:
    """Removing an ancilla template entry an inherited decl still targets is rejected, agreeing with REG_INHERITED_REF."""
    assert_engine_flags(steane_qecx_dict, _drop_inherited_ancilla, _REG_INHERITED_REF)
    chain = build_referrer_chain(with_cycle=False, with_decoder=False)
    doc = chain.document
    before = doc.copy()
    with pytest.raises(QECXAuthoringError) as exc:
        doc.remove_template_entry(chain.ancilla)
    assert exc.value.rule == _REG_INHERITED_REF
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is chain.syndrome_variant
    assert doc == before


def test_remove_operation_referenced_by_cycle_step_is_rejected(color_code_qecx_dict: dict) -> None:
    """Removing a syndrome variant a cycle step still runs is rejected, agreeing with ECC_MEASUREMENT_REF."""
    assert_engine_flags(color_code_qecx_dict, _drop_cited_syndrome_variant, _ECC_MEASUREMENT_REF)
    chain = build_referrer_chain(with_decoder=False)
    doc = chain.document
    before = doc.copy()
    with pytest.raises(QECXAuthoringError) as exc:
        doc.remove_operation(chain.syndrome_variant)
    assert exc.value.rule == _ECC_MEASUREMENT_REF
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is chain.cycle
    assert doc == before


def test_remove_operation_referenced_by_decoder_override_is_rejected(steane_qecx_dict: dict) -> None:
    """Removing a syndrome variant a decoder override still cites is rejected, agreeing with DECODER_SYNDROME_VARIANT."""
    assert_engine_flags(steane_qecx_dict, _add_dangling_decoder_override, _DECODER_SYNDROME_VARIANT)
    chain = build_referrer_chain(with_cycle=False)
    doc = chain.document
    before = doc.copy()
    with pytest.raises(QECXAuthoringError) as exc:
        doc.remove_operation(chain.syndrome_variant)
    assert exc.value.rule == _DECODER_SYNDROME_VARIANT
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is chain.decoder
    assert doc == before


def test_remove_reference_still_cited_is_rejected(steane_qecx_dict: dict) -> None:
    """Removing a bibliography entry a variant still cites is rejected, agreeing with REF_KEY_RESOLVE."""
    assert_engine_flags(steane_qecx_dict, _drop_cited_reference, _REF_KEY_RESOLVE)
    chain = build_referrer_chain(with_cycle=False, with_decoder=False)
    doc = chain.document
    before = doc.copy()
    with pytest.raises(QECXAuthoringError) as exc:
        doc.remove_reference(chain.reference)
    assert exc.value.rule == _REF_KEY_RESOLVE
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is chain.syndrome_variant
    assert doc == before


def test_remove_data_register_entry_is_rejected() -> None:
    """The auto-seeded data-register entry is structurally required and cannot be removed."""
    doc = build_document()
    data = doc.data_qreg
    with pytest.raises(QECXAuthoringError) as exc:
        doc.remove_template_entry(data)
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is data


# ---------------------------------------------------------------------------
# replace_code_data / update_code_data revalidation scope
# ---------------------------------------------------------------------------


def test_replace_code_data_rebuilds_data_register_and_preserves_name() -> None:
    """replace_code_data with a different physical-qubit count resizes the data register and keeps the code name."""
    doc = build_document(code_name="trivial_2_2_1")
    new_code = build_referrer_chain_css_code()
    returned = doc.replace_code_data(new_code)
    assert returned is new_code
    assert doc.data_qreg.size == new_code.n
    assert doc.code_name == "trivial_2_2_1"


def test_replace_code_data_inconsistent_with_registered_content_is_rejected(css_qecx_dict: dict) -> None:
    """replace_code_data with a code whose logical-qubit count no longer fits a registered state key is rejected."""
    assert_engine_flags(css_qecx_dict, _shorten_state_prep_key, _STATE_KEY_LENGTH)
    doc = build_document()
    prep = make_state_preparation_variant(doc, name="prep", state="00")
    doc.add_operation(prep)
    new_code = _two_qubit_k1_css_code()
    with pytest.raises(QECXAuthoringError) as exc:
        doc.replace_code_data(new_code)
    assert exc.value.rule == _STATE_KEY_LENGTH
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is prep


def test_update_code_data_rebuilds_within_class_and_preserves_unnamed_fields() -> None:
    """update_code_data rewrites the named field and preserves the unnamed ones within the same code class."""
    doc = build_document()
    original = doc.code_data
    updated = doc.update_code_data(d=3)
    assert doc.code_data is updated
    assert isinstance(updated, CSSCodeData)
    assert updated.d == 3
    assert updated.n == original.n and updated.k == original.k


def test_update_code_data_rejects_unknown_field_name() -> None:
    """update_code_data raises when a name is not a field of the stored code class, with no offender."""
    # An unknown keyword names no graph object, so the offenders tuple is empty.
    doc = build_document()
    with pytest.raises(QECXAuthoringError) as exc:
        doc.update_code_data(not_a_code_field=0)
    assert exc.value.offenders == ()


# ---------------------------------------------------------------------------
# Externalization hints across a replace, a rebuild, and a retirement
# ---------------------------------------------------------------------------


def test_replace_operation_migrates_externalization_hint() -> None:
    """A replaced variant's externalization hint is carried to its replacement, not left on the stale variant."""
    doc, ancilla = build_chain_document_with_ancilla()
    old, _ = make_chain_syndrome_variant(doc, ancilla)
    doc.add_operation(old, externalize=True)
    # Value-distinct replacement so the migration is observable under identity- or value-keyed hints.
    new_variant, _ = make_chain_syndrome_variant(doc, ancilla, description="rebuilt")
    doc.replace_operation(old, new_variant)
    assert doc.externalized.get(new_variant) == {"qasm": True}
    assert old not in doc.externalized


def test_replace_code_data_migrates_same_named_payload_hints() -> None:
    """A code payload's hint follows the replacement code object, which carries a payload of that name."""
    doc = build_document()
    old_code = doc.code_data
    doc.set_externalization(old_code, "H_X", True)
    new_code = build_referrer_chain_css_code()
    doc.replace_code_data(new_code)
    assert doc.externalized.get(new_code) == {"H_X": True}
    assert old_code not in doc.externalized


def test_replace_code_data_drops_a_hint_the_new_code_class_lacks() -> None:
    """A hinted payload the replacement's code class does not carry is dropped with the replaced object."""
    doc = build_document()
    stabilizer_code = _two_qubit_stabilizer_code()
    doc.replace_code_data(stabilizer_code)
    doc.set_externalization(stabilizer_code, "stabilizer_generators", True)
    new_code = doc.replace_code_data(build_trivial_css_code())
    assert new_code not in doc.externalized
    assert stabilizer_code not in doc.externalized


def test_set_qubit_placement_migrates_the_layout_hint() -> None:
    """A placement edit rebuilds the layout section, and the rebuilt object takes over its hint."""
    doc = build_document()
    doc.set_qubit_layout(QubitLayout(tiling_type="square"))
    doc.set_externalization(doc.qubit_layout, _WHOLE_ELEMENT, True)
    retired = doc.qubit_layout
    doc.set_qubit_placement(
        doc.data_qreg, CoordinatePlacement(coordinates=((0.0, 0.0), (1.0, 0.0))))
    assert doc.qubit_layout is not retired
    assert doc.externalized.get(doc.qubit_layout) == {_WHOLE_ELEMENT: True}
    assert len(doc.externalized) == 1


def test_set_qubit_layout_none_forgets_the_retired_hints() -> None:
    """The layout section leaving the document takes its externalization hints with it."""
    doc = build_document()
    doc.set_qubit_layout(QubitLayout(tiling_type="square"))
    doc.set_externalization(doc.qubit_layout, _WHOLE_ELEMENT, True)
    doc.set_qubit_layout(None)
    assert len(doc.externalized) == 0


def test_update_properties_migrates_the_section_hints() -> None:
    """A rebuilt properties section takes over the hints of the section it replaces."""
    doc = build_document()
    doc.update_properties(description="two-qubit identity code")
    doc.set_externalization(doc.properties, _WHOLE_ELEMENT, True)
    rebuilt = doc.update_properties(license="CC-BY-4.0")
    assert doc.externalized.get(rebuilt) == {_WHOLE_ELEMENT: True}
    assert len(doc.externalized) == 1


# ---------------------------------------------------------------------------
# Externalization-hint authoring
# ---------------------------------------------------------------------------


def test_set_externalization_hints_a_registered_variant() -> None:
    """set_externalization hints a registered variant's circuit text after its registration."""
    doc = build_document()
    variant = make_state_preparation_variant(doc)
    doc.add_operation(variant)
    doc.set_externalization(variant, "qasm", True)
    assert doc.externalized.get(variant) == {"qasm": True}


@pytest.mark.parametrize("payload", ["H_X", _WHOLE_ELEMENT])
def test_set_externalization_hints_a_code_payload(payload: str) -> None:
    """A code field and the code section as a whole each take a hint."""
    doc = build_document()
    doc.set_externalization(doc.code_data, payload, False)
    assert doc.externalized.get(doc.code_data) == {payload: False}


def test_set_externalization_hints_the_layout_section() -> None:
    """The layout section takes a hint although it carries mapping fields and so cannot be hashed."""
    doc = build_document()
    doc.set_qubit_layout(QubitLayout(tiling_type="square"))
    doc.set_externalization(doc.qubit_layout, _WHOLE_ELEMENT, True)
    assert doc.externalized.get(doc.qubit_layout) == {_WHOLE_ELEMENT: True}


def test_set_externalization_none_clears_a_recorded_hint() -> None:
    """Clearing a payload's hint leaves the payload to the save-time layout mode and the element unhinted."""
    doc = build_document()
    variant = make_state_preparation_variant(doc)
    doc.add_operation(variant, externalize=True)
    doc.set_externalization(variant, "qasm", None)
    assert variant not in doc.externalized


def test_set_externalization_rejects_an_unregistered_variant() -> None:
    """A variant the document never registered cannot be hinted; the passed variant is the offender."""
    doc = build_document()
    variant = make_state_preparation_variant(doc)
    with pytest.raises(QECXAuthoringError) as exc:
        doc.set_externalization(variant, "qasm", True)
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is variant


def test_set_externalization_rejects_a_replaced_code_object() -> None:
    """The code object a replacement retired is no longer part of the document and cannot be hinted."""
    doc = build_document()
    old_code = doc.code_data
    doc.replace_code_data(build_referrer_chain_css_code())
    with pytest.raises(QECXAuthoringError) as exc:
        doc.set_externalization(old_code, "H_X", True)
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is old_code


@pytest.mark.parametrize("payload", ["gauge_X", "qasm"])
def test_set_externalization_rejects_a_payload_the_element_lacks(payload: str) -> None:
    """A name outside the element's payload vocabulary is rejected, the element being the offender."""
    doc = build_document()
    with pytest.raises(QECXAuthoringError) as exc:
        doc.set_externalization(doc.code_data, payload, True)
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is doc.code_data


def test_set_externalization_whole_element_replaces_the_field_hints() -> None:
    """Hinting an element as a whole drops every per-field hint it carried."""
    doc = build_document()
    doc.set_externalization(doc.code_data, "H_X", True)
    doc.set_externalization(doc.code_data, _WHOLE_ELEMENT, False)
    assert doc.externalized.get(doc.code_data) == {_WHOLE_ELEMENT: False}


@pytest.mark.parametrize("externalize", [True, False])
def test_set_externalization_field_hint_converts_the_whole_element_hint(externalize: bool) -> None:
    """Hinting one field of a whole-hinted element externalizes the element's other fields."""
    doc = build_document()
    doc.set_externalization(doc.code_data, _WHOLE_ELEMENT, True)
    doc.set_externalization(doc.code_data, "H_X", externalize)
    assert doc.externalized.get(doc.code_data) == {
        "H_X": externalize, "H_Z": True, _LOGICAL_OPERATORS: True}


def test_set_externalization_none_on_a_field_converts_the_whole_element_hint() -> None:
    """A clearing call converts the whole-element hint too, leaving the named field unhinted."""
    doc = build_document()
    doc.set_externalization(doc.code_data, _WHOLE_ELEMENT, True)
    doc.set_externalization(doc.code_data, "H_X", None)
    assert doc.externalized.get(doc.code_data) == {"H_Z": True, _LOGICAL_OPERATORS: True}


def test_set_externalization_conversion_carries_an_inline_whole_element_hint() -> None:
    """A field call on an element hinted inline as a whole carries the inline value to the other fields."""
    doc = build_document()
    doc.set_externalization(doc.code_data, _WHOLE_ELEMENT, False)
    doc.set_externalization(doc.code_data, "H_X", True)
    assert doc.externalized.get(doc.code_data) == {
        "H_X": True, "H_Z": False, _LOGICAL_OPERATORS: False}


def test_set_externalization_conversion_carries_onto_the_disturbed_subtree_roots() -> None:
    """Hinting a nested payload carries the dissolved value onto the root of every subtree the descent steps past."""
    doc = build_document()
    doc.set_qubit_layout(QubitLayout(tiling_type="square"))
    doc.set_externalization(doc.qubit_layout, _WHOLE_ELEMENT, True)
    doc.set_externalization(doc.qubit_layout, "cell_complex.edges", False)
    assert doc.externalized.get(doc.qubit_layout) == {
        "embedding": True, "qubit_placement": True, "cell_complex.faces": True,
        "cell_complex.edges": False}


def test_set_externalization_enclosing_hint_replaces_the_payloads_it_holds() -> None:
    """Hinting a payload drops the hints of the payloads nested inside it."""
    doc = build_document()
    doc.set_qubit_layout(QubitLayout(tiling_type="square"))
    doc.set_externalization(doc.qubit_layout, "cell_complex.edges", True)
    doc.set_externalization(doc.qubit_layout, "cell_complex.faces", False)
    doc.set_externalization(doc.qubit_layout, "cell_complex", True)
    assert doc.externalized.get(doc.qubit_layout) == {"cell_complex": True}


def test_set_externalization_dissolves_the_hint_of_the_element_holding_the_hinted_one() -> None:
    """Hinting a bibliography entry dissolves the properties hint holding it, carrying its value onto the other entries."""
    doc = _document_with_bibliography()
    doc.set_externalization(doc.properties, _WHOLE_ELEMENT, False)
    doc.set_externalization(doc.references[0], _WHOLE_ELEMENT, True)
    assert doc.externalized.get(doc.properties) is None
    assert doc.externalized.get(doc.references[0]) == {_WHOLE_ELEMENT: True}
    assert doc.externalized.get(doc.references[1]) == {_WHOLE_ELEMENT: False}


def test_set_externalization_enclosing_hint_replaces_the_hints_of_the_elements_it_holds() -> None:
    """Hinting the properties section drops the hints of the bibliography entries sitting inside it."""
    doc = _document_with_bibliography()
    doc.set_externalization(doc.references[0], _WHOLE_ELEMENT, True)
    doc.set_externalization(doc.properties, _WHOLE_ELEMENT, True)
    assert doc.externalized.get(doc.properties) == {_WHOLE_ELEMENT: True}
    assert doc.externalized.get(doc.references[0]) is None


def test_set_externalization_dissolves_the_bibliography_hint_holding_the_hinted_entry() -> None:
    """Hinting one entry dissolves the bibliography hint holding it, carrying its value onto the other entries."""
    doc = _document_with_bibliography()
    doc.set_externalization(doc.properties, _BIBLIOGRAPHY_PAYLOAD, True)
    doc.set_externalization(doc.references[0], _WHOLE_ELEMENT, False)
    assert doc.externalized.get(doc.properties) is None
    assert doc.externalized.get(doc.references[0]) == {_WHOLE_ELEMENT: False}
    assert doc.externalized.get(doc.references[1]) == {_WHOLE_ELEMENT: True}


def test_set_externalization_bibliography_hint_replaces_the_hints_of_its_entries() -> None:
    """Hinting the bibliography drops the hints of the entries sitting inside it."""
    doc = _document_with_bibliography()
    doc.set_externalization(doc.references[0], _WHOLE_ELEMENT, True)
    doc.set_externalization(doc.properties, _BIBLIOGRAPHY_PAYLOAD, False)
    assert doc.externalized.get(doc.properties) == {_BIBLIOGRAPHY_PAYLOAD: False}
    assert doc.externalized.get(doc.references[0]) is None


# ---------------------------------------------------------------------------
# Section verbs: update_ / set_ / remove_ over layout and properties
# ---------------------------------------------------------------------------


def test_update_properties_rewrites_named_field() -> None:
    """update_properties rebuilds the properties section with the named field set."""
    doc = build_document()
    props = doc.update_properties(description="two-qubit identity code")
    assert doc.properties is props
    assert props.description == "two-qubit identity code"


def test_update_properties_rejects_unknown_field_name() -> None:
    """update_properties raises when a name is not a Properties field, with no offender."""
    # An unknown keyword names no graph object, so the offenders tuple is empty.
    doc = build_document()
    with pytest.raises(QECXAuthoringError) as exc:
        doc.update_properties(not_a_property=1)
    assert exc.value.offenders == ()


def test_set_properties_none_clears_the_section() -> None:
    """set_properties(None) clears the properties section."""
    doc = build_document()
    doc.update_properties(description="x")
    doc.set_properties(None)
    assert doc.properties is None


def test_set_qubit_layout_none_clears_the_section() -> None:
    """set_qubit_layout(None) clears the layout section."""
    doc = build_document()
    doc.set_qubit_layout(None)
    assert doc.qubit_layout is None


def test_set_qubit_placement_rejects_unregistered_entry() -> None:
    """set_qubit_placement raises when the entry is not a registered template entry."""
    doc = build_document()
    stranger = RegisterTemplateEntry("stranger", 2, RegisterPurpose.SYNDROME)
    placement = CoordinatePlacement(coordinates=((0.0, 0.0), (1.0, 0.0)))
    with pytest.raises(QECXAuthoringError) as exc:
        doc.set_qubit_placement(stranger, placement)
    # The call passes both an entry and a placement; the unregistered entry is the offender.
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is stranger


def test_remove_qubit_placement_rejects_when_none_recorded() -> None:
    """remove_qubit_placement raises when no placement is recorded for the entry."""
    doc = build_document()
    data = doc.data_qreg
    with pytest.raises(QECXAuthoringError) as exc:
        doc.remove_qubit_placement(data)
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is data


# ---------------------------------------------------------------------------
# set_qubit_placement / set_qubit_layout input checks: the passed placement
# (or the unregistered entry key) is the offender
# ---------------------------------------------------------------------------


def test_set_qubit_placement_rejects_wrong_cell_mapping_length(subsystem_css_qecx_dict: dict) -> None:
    """set_qubit_placement rejects a cell placement whose mapping length differs from the entry size."""
    assert_engine_flags(
        subsystem_css_qecx_dict, _shrink_data_qreg_cell_mapping, _LAYOUT_PLACEMENT_MAPPING_LEN)
    doc = QECXDocument.from_dict(subsystem_css_qecx_dict, validate=False)
    entry = doc.template_entry("data_qreg")
    placement = CellPlacement(cell="vertex", mapping=[0, 1])
    with pytest.raises(QECXAuthoringError) as exc:
        doc.set_qubit_placement(entry, placement)
    assert exc.value.rule == _LAYOUT_PLACEMENT_MAPPING_LEN
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is placement


def test_set_qubit_placement_rejects_wrong_coordinate_count(subsystem_css_qecx_dict: dict) -> None:
    """set_qubit_placement rejects a coordinate placement whose tuple count differs from the entry size."""
    assert_engine_flags(
        subsystem_css_qecx_dict, _oversize_corner_coordinates, _LAYOUT_PLACEMENT_COORD_COUNT)
    doc = QECXDocument.from_dict(subsystem_css_qecx_dict, validate=False)
    entry = doc.template_entry("corner")
    placement = CoordinatePlacement(coordinates=((0.0, 0.0), (0.6, 0.6)))
    with pytest.raises(QECXAuthoringError) as exc:
        doc.set_qubit_placement(entry, placement)
    assert exc.value.rule == _LAYOUT_PLACEMENT_COORD_COUNT
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is placement


def test_set_qubit_placement_rejects_cell_placement_without_cell_complex(
        subsystem_css_qecx_dict: dict) -> None:
    """set_qubit_placement rejects a cell placement recorded while no cell complex is stored."""
    assert_engine_flags(
        subsystem_css_qecx_dict, _drop_cell_complex, _LAYOUT_PLACEMENT_CELL_REQUIRES_CC)
    doc = build_document()
    entry = doc.data_qreg
    placement = CellPlacement(cell="vertex", mapping=[0, 1])
    with pytest.raises(QECXAuthoringError) as exc:
        doc.set_qubit_placement(entry, placement)
    assert exc.value.rule == _LAYOUT_PLACEMENT_CELL_REQUIRES_CC
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is placement


@pytest.mark.parametrize(
    ("rule", "reg_name", "cell", "size"),
    [
        (_LAYOUT_PLACEMENT_VERTEX_RANGE, "data_qreg", "vertex", 4),
        (_LAYOUT_PLACEMENT_EDGE_RANGE, "synd", "edge", 1),
        (_LAYOUT_PLACEMENT_FACE_RANGE, "flagq", "face", 1),
    ],
    ids=["vertex", "edge", "face"])
def test_set_qubit_placement_rejects_out_of_range_cell_index(
        subsystem_css_qecx_dict: dict, rule: str, reg_name: str, cell: str, size: int) -> None:
    """set_qubit_placement rejects a cell placement addressing an element index beyond its cell type's range."""
    def mutate(d: dict) -> None:
        d["qubit_layout"]["qubit_placement"][reg_name]["mapping"][0] = 999

    assert_engine_flags(subsystem_css_qecx_dict, mutate, rule)
    doc = QECXDocument.from_dict(subsystem_css_qecx_dict, validate=False)
    entry = doc.template_entry(reg_name)
    placement = CellPlacement(cell=cell, mapping=[999] + list(range(1, size)))
    with pytest.raises(QECXAuthoringError) as exc:
        doc.set_qubit_placement(entry, placement)
    assert exc.value.rule == rule
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is placement


def test_set_qubit_placement_rejects_face_placement_without_faces(
        subsystem_css_qecx_dict: dict) -> None:
    """set_qubit_placement rejects a face placement while the stored cell complex declares no faces."""
    assert_engine_flags(subsystem_css_qecx_dict, _empty_faces, _LAYOUT_PLACEMENT_FACE_REQUIRED)
    faceless = copy.deepcopy(subsystem_css_qecx_dict)
    faceless["qubit_layout"]["cell_complex"]["faces"] = []
    del faceless["qubit_layout"]["qubit_placement"]["flagq"]
    doc = QECXDocument.from_dict(faceless, validate=False)
    entry = doc.template_entry("flagq")
    placement = CellPlacement(cell="face", mapping=[0])
    with pytest.raises(QECXAuthoringError) as exc:
        doc.set_qubit_placement(entry, placement)
    assert exc.value.rule == _LAYOUT_PLACEMENT_FACE_REQUIRED
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is placement


def test_set_qubit_placement_rejects_wrong_coordinate_dimension(
        subsystem_css_qecx_dict: dict) -> None:
    """set_qubit_placement rejects a coordinate placement whose tuple arity differs from the embedding dimension."""
    assert_engine_flags(
        subsystem_css_qecx_dict, _reshape_corner_coordinate_dimension, _LAYOUT_PLACEMENT_COORD_DIM)
    doc = QECXDocument.from_dict(subsystem_css_qecx_dict, validate=False)
    entry = doc.template_entry("corner")
    placement = CoordinatePlacement(coordinates=((0.0, 0.0, 0.0),))
    with pytest.raises(QECXAuthoringError) as exc:
        doc.set_qubit_placement(entry, placement)
    assert exc.value.rule == _LAYOUT_PLACEMENT_COORD_DIM
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is placement


def test_set_qubit_layout_rejects_placement_keyed_by_unregistered_entry(
        subsystem_css_qecx_dict: dict) -> None:
    """set_qubit_layout rejects a layout whose placement is keyed by an unregistered template entry."""
    assert_engine_flags(
        subsystem_css_qecx_dict, _add_placement_under_unregistered_name, _LAYOUT_PLACEMENT_REG_NAME)
    doc = build_document()
    stranger = RegisterTemplateEntry("stranger", 2, RegisterPurpose.SYNDROME)
    layout = QubitLayout(
        qubit_placement={stranger: CoordinatePlacement(coordinates=((0.0, 0.0), (1.0, 0.0)))})
    with pytest.raises(QECXAuthoringError) as exc:
        doc.set_qubit_layout(layout)
    assert exc.value.rule == _LAYOUT_PLACEMENT_REG_NAME
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is stranger


# ---------------------------------------------------------------------------
# Whole edit / removal verbs: unregistered targets, contract violations,
# key collisions, and cascade re-check failures
# ---------------------------------------------------------------------------


def test_replace_error_correction_cycle_variant_rejects_unregistered_old() -> None:
    """replace_error_correction_cycle_variant rejects an old variant that is not registered."""
    chain = build_referrer_chain(with_decoder=False)
    doc = chain.document
    unregistered = ECCycleVariant(
        name="unregistered", steps=(ECCycleStep(measurement=chain.syndrome_variant),),
        fault_tolerant=False)
    replacement = ECCycleVariant(
        name="replacement", steps=(ECCycleStep(measurement=chain.syndrome_variant),),
        fault_tolerant=False)
    with pytest.raises(QECXAuthoringError) as exc:
        doc.replace_error_correction_cycle_variant(unregistered, replacement)
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is unregistered


def test_replace_decoder_rejects_slug_mismatch() -> None:
    """replace_decoder rejects a replacement whose slug differs from the slug being replaced."""
    chain = build_referrer_chain()
    doc = chain.document
    replacement = DecoderEntry(slug="different")
    with pytest.raises(QECXAuthoringError) as exc:
        doc.replace_decoder("pymatching", replacement)
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is replacement


def test_replace_decoder_rejects_unregistered_slug() -> None:
    """replace_decoder rejects a slug that is not a registered decoder, naming no offender."""
    doc = build_document()
    replacement = DecoderEntry(slug="ghost")
    with pytest.raises(QECXAuthoringError) as exc:
        doc.replace_decoder("ghost", replacement)
    assert exc.value.offenders == ()


def test_remove_error_correction_cycle_variant_rejects_unregistered_variant() -> None:
    """remove_error_correction_cycle_variant rejects a variant that is not registered."""
    chain = build_referrer_chain(with_decoder=False)
    doc = chain.document
    unregistered = ECCycleVariant(
        name="unregistered", steps=(ECCycleStep(measurement=chain.syndrome_variant),),
        fault_tolerant=False)
    with pytest.raises(QECXAuthoringError) as exc:
        doc.remove_error_correction_cycle_variant(unregistered)
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is unregistered


def test_remove_decoder_rejects_unregistered_slug() -> None:
    """remove_decoder rejects a slug that is not a registered decoder, naming no offender."""
    doc = build_document()
    with pytest.raises(QECXAuthoringError) as exc:
        doc.remove_decoder("ghost")
    assert exc.value.offenders == ()


def test_replace_reference_rejects_unregistered_old() -> None:
    """replace_reference rejects an old reference that is not a registered bibliography entry."""
    chain = build_referrer_chain(with_cycle=False, with_decoder=False)
    doc = chain.document
    unregistered = Reference(key="unregistered", title="Placeholder entry", url="https://example.com/a")
    replacement = Reference(key="unregistered", title="Placeholder entry (revised)", url="https://example.com/a")
    with pytest.raises(QECXAuthoringError) as exc:
        doc.replace_reference(unregistered, replacement)
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is unregistered


def test_replace_reference_rejects_colliding_key(css_qecx_dict: dict) -> None:
    """replace_reference rejects a replacement whose key collides with a registered entry other than old."""
    assert_engine_flags(css_qecx_dict, _append_reference_with_duplicate_key, _REF_KEY_UNIQUE)
    chain = build_referrer_chain(with_cycle=False, with_decoder=False)
    doc = chain.document
    first = Reference(
        key="steane_1996",
        title="Multiple-particle interference and quantum error correction",
        arxiv="quant-ph/9601029")
    doc.add_reference(first)
    # Value-distinct in the title so the offender identity is load-bearing.
    replacement = Reference(
        key="steane_1996", title="Steane code (revised note)", arxiv="quant-ph/9601029")
    with pytest.raises(QECXAuthoringError) as exc:
        doc.replace_reference(chain.reference, replacement)
    assert exc.value.rule == _REF_KEY_UNIQUE
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is first


def test_replace_template_entry_rejects_unregistered_old() -> None:
    """replace_template_entry rejects an old entry that is not a registered template entry."""
    doc = build_document()
    unregistered = RegisterTemplateEntry("ghost", 1, RegisterPurpose.SYNDROME)
    replacement = RegisterTemplateEntry("ghost", 1, RegisterPurpose.SYNDROME, "rebuilt")
    with pytest.raises(QECXAuthoringError) as exc:
        doc.replace_template_entry(unregistered, replacement)
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is unregistered


def test_replace_template_entry_rebuilt_referrer_failing_recheck_is_rejected(
        steane_qecx_dict: dict) -> None:
    """replace_template_entry rejects a resize whose cascade rebuilds a referrer that fails its size re-check."""
    assert_engine_flags(steane_qecx_dict, _widen_prep_qasm_data_register, _QASM_REGISTER_SIZE)
    chain = build_referrer_chain(with_cycle=False, with_decoder=False)
    doc = chain.document
    before = doc.copy()
    resized = RegisterTemplateEntry("ancilla", 2, RegisterPurpose.SYNDROME)
    with pytest.raises(QECXAuthoringError) as exc:
        doc.replace_template_entry(chain.ancilla, resized)
    assert exc.value.rule == _QASM_REGISTER_SIZE
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is chain.syndrome_variant
    assert doc == before


def test_replace_template_entry_rejects_data_register_entry() -> None:
    """The auto-seeded data-register entry cannot be a replace target; only replace_code_data rebuilds it."""
    doc = build_document()
    data = doc.data_qreg
    replacement = RegisterTemplateEntry("q_data", data.size, RegisterPurpose.LOGICAL_DATA)
    with pytest.raises(QECXAuthoringError) as exc:
        doc.replace_template_entry(data, replacement)
    assert len(exc.value.offenders) == 1
    assert exc.value.offenders[0] is data
