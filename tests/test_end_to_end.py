"""Integrated authoring, round-trip, and editing flows over the QECXDocument surface."""
from __future__ import annotations

import zipfile
from dataclasses import replace
from pathlib import Path

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from qecx import QECXDocument
from qecx.model import (
    CellComplex,
    CellPlacement,
    CellType,
    DataMeasurementVariant,
    DecoderEntry,
    DecoderTag,
    DynamicRegisterDecl,
    ECCycleStep,
    ECCycleVariant,
    Embedding,
    Face,
    InheritedRegisterDecl,
    LogicalGateVariant,
    LogicalMeasurementVariant,
    MeasurementBasis,
    Operand,
    PauliProductOperator,
    QubitLayout,
    Reference,
    RegisterPurpose,
    RegisterScope,
    RegisterTemplateEntry,
    ResetVariant,
    StatePreparationVariant,
    SyndromeCregDecl,
    SyndromeMeasurementVariant,
    SyndromeSource,
    ref,
)

from .conftest import (
    VALID_DIR,
    build_referrer_chain_css_code,
    chain_reference,
)

# Name of the manifest member every archive carries.
_MANIFEST = "manifest.json"

# The fixture the editing flow loads, and the gate group it removes from that
# fixture: no cycle step and no decoder cites a logical gate.
_EDIT_SOURCE = VALID_DIR / "steane_7_1_3.qecx"
_UNREFERENCED_GATE = "s"

# Description the editing flow gives the syndrome variant it replaces.
_REPLACEMENT_DESCRIPTION = "Weight-3 X and Z checks."


def _members(target: Path) -> frozenset[str] | None:
    """The written document's members without the manifest, or None for one written as text."""
    if not zipfile.is_zipfile(target):
        return None
    with zipfile.ZipFile(target) as archive:
        return frozenset(archive.namelist()) - {_MANIFEST}


def _external_paths(document: QECXDocument) -> frozenset[str]:
    """The member path of every payload the document records as externalized."""
    return frozenset(
        hint for payloads in document.externalized.values()
        for hint in payloads.values() if isinstance(hint, str))


def _data_register(data_qreg: RegisterTemplateEntry) -> QuantumRegister:
    """A quantum register matching the auto-seeded data-register entry."""
    return QuantumRegister(data_qreg.size, data_qreg.name)


def _block(
        target: RegisterTemplateEntry,
        *, block_index: int | None = None) -> InheritedRegisterDecl:
    """Block-scoped inherited declaration targeting ``target``.

    ``block_index`` is left unset by default, matching the single-block
    operations; a caller building a multi-block operation passes the block the
    register belongs to.
    """
    return InheritedRegisterDecl(
        scope=RegisterScope.BLOCK, target=target, block_index=block_index)


def _output(size: int, *, purpose: RegisterPurpose | None = None) -> DynamicRegisterDecl:
    """Output-scoped dynamic declaration of a classical register of ``size`` bits."""
    return DynamicRegisterDecl(scope=RegisterScope.OUTPUT, size=size, purpose=purpose)


# ---------------------------------------------------------------------------
# Variant builders for the authoring flow.
#
# The flow authors the [[4, 2, 2]] C4 code, whose algebra conftest carries as
# ``build_referrer_chain_css_code``. Each builder names the published figure
# its circuit follows.
# ---------------------------------------------------------------------------


def _ghz_ladder_preparation(
        data_qreg: RegisterTemplateEntry, citation: Reference) -> StatePreparationVariant:
    """Non-FT GHZ-type preparation of |00_L> (cites Linke 2017 Fig. 2(a))."""
    q_data = _data_register(data_qreg)
    circuit = QuantumCircuit(q_data)
    circuit.h(q_data[0])
    circuit.cx(q_data[0], q_data[1])
    circuit.cx(q_data[1], q_data[2])
    circuit.cx(q_data[2], q_data[3])
    return StatePreparationVariant(
        name="ghz_ladder", circuit=circuit, registers={q_data: _block(data_qreg)},
        fault_tolerant=False, state="00", references=(citation,),
        description="Non-FT GHZ-type preparation of the logical all-zero state.")


def _bare_ancilla_syndrome(
        data_qreg: RegisterTemplateEntry, ancilla: RegisterTemplateEntry,
        citation: Reference) -> SyndromeMeasurementVariant:
    """Sequential XXXX then ZZZZ extraction on one reused ancilla.

    Cites Linke 2017 Fig. 2(e) and Fig. 2(f).
    """
    q_data = _data_register(data_qreg)
    a_syndrome = QuantumRegister(ancilla.size, "a_syndrome")
    c_x = ClassicalRegister(1, "c_x_syndrome")
    c_z = ClassicalRegister(1, "c_z_syndrome")
    circuit = QuantumCircuit(q_data, a_syndrome, c_x, c_z)
    circuit.reset(a_syndrome[0])
    circuit.h(a_syndrome[0])
    for qubit in q_data:
        circuit.cx(a_syndrome[0], qubit)
    circuit.h(a_syndrome[0])
    circuit.measure(a_syndrome[0], c_x[0])
    circuit.reset(a_syndrome[0])
    for qubit in q_data:
        circuit.cx(qubit, a_syndrome[0])
    circuit.measure(a_syndrome[0], c_z[0])
    return SyndromeMeasurementVariant(
        name="bare_ancilla", circuit=circuit, fault_tolerant=False,
        registers={
            q_data: _block(data_qreg),
            a_syndrome: _block(ancilla),
            c_x: _output(c_x.size, purpose=RegisterPurpose.SYNDROME),
            c_z: _output(c_z.size, purpose=RegisterPurpose.SYNDROME),
        },
        syndrome_cregs=(
            SyndromeCregDecl(name=c_x.name, source=SyndromeSource.H_X),
            SyndromeCregDecl(name=c_z.name, source=SyndromeSource.H_Z),
        ),
        references=(citation,))


def _transversal_cz(data_qreg: RegisterTemplateEntry, citation: Reference) -> LogicalGateVariant:
    """Logical CZ between the block's two logical qubits via transversal S.

    Cites Gottesman 2016 Sec. III.
    """
    q_data = _data_register(data_qreg)
    circuit = QuantumCircuit(q_data)
    for qubit in q_data:
        circuit.s(qubit)
    return LogicalGateVariant(
        name="transversal", circuit=circuit,
        registers={q_data: _block(data_qreg, block_index=0)},
        fault_tolerant=True, gate="cz",
        operands=(Operand(block=0, logical_qubit=0), Operand(block=0, logical_qubit=1)),
        references=(citation,))


def _destructive_z_measurement(
        data_qreg: RegisterTemplateEntry, citation: Reference) -> DataMeasurementVariant:
    """Destructive Z-basis readout of every data qubit (cites Gottesman 2016 Sec. III)."""
    q_data = _data_register(data_qreg)
    c_data_meas = ClassicalRegister(q_data.size, "c_data_meas")
    circuit = QuantumCircuit(q_data, c_data_meas)
    circuit.measure(q_data, c_data_meas)
    return DataMeasurementVariant(
        name="direct", circuit=circuit, fault_tolerant=False,
        registers={q_data: _block(data_qreg), c_data_meas: _output(c_data_meas.size)},
        basis=MeasurementBasis.Z, result_creg=c_data_meas, references=(citation,))


def _ancilla_z_measurement(
        data_qreg: RegisterTemplateEntry, ancilla: RegisterTemplateEntry,
        citation: Reference) -> LogicalMeasurementVariant:
    """Indirect logical-Z readout of logical qubit 0 (cites Gottesman 2009 Sec. 4.4 Fig. 1)."""
    q_data = _data_register(data_qreg)
    a_meas = QuantumRegister(ancilla.size, "a_meas")
    c_result = ClassicalRegister(1, "c_result")
    circuit = QuantumCircuit(q_data, a_meas, c_result)
    circuit.reset(a_meas[0])
    circuit.h(a_meas[0])
    circuit.cz(a_meas[0], q_data[0])
    circuit.cz(a_meas[0], q_data[2])
    circuit.h(a_meas[0])
    circuit.measure(a_meas[0], c_result[0])
    return LogicalMeasurementVariant(
        name="bare_ancilla", circuit=circuit, fault_tolerant=False,
        registers={
            q_data: _block(data_qreg, block_index=0),
            a_meas: _block(ancilla, block_index=0),
            c_result: _output(c_result.size),
        },
        observable=PauliProductOperator.from_big_endian("Z"),
        operands=(Operand(block=0, logical_qubit=0),), result_creg=c_result,
        references=(citation,))


def _square_layout(
        data_qreg: RegisterTemplateEntry, ancilla: RegisterTemplateEntry) -> QubitLayout:
    """Unit-square layout placing the four data qubits on vertices and the ancilla on an edge.

    Cites tests/fixtures/trivial/subsystem_css.qecx, whose four-qubit
    code carries the same complex, embedding, and placement kinds.
    """
    return QubitLayout(
        tiling_type="square", topology="planar",
        cell_complex=CellComplex(
            num_vertices=4, edges=((0, 1), (1, 2), (2, 3), (3, 0)),
            faces=(Face(vertices=(0, 1, 2, 3), color=0),)),
        embedding=Embedding(
            dimension=2, coordinate_type="cartesian",
            vertex_coordinates=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))),
        qubit_placement={
            data_qreg: CellPlacement(cell=CellType.VERTEX, mapping=(0, 1, 2, 3)),
            ancilla: CellPlacement(cell=CellType.EDGE, mapping=(0,)),
        })


# ---------------------------------------------------------------------------
# Authoring a document from scratch
# ---------------------------------------------------------------------------


def test_authored_document_round_trips_through_both_envelopes(tmp_path: Path) -> None:
    """A document authored section by section saves complete and valid, and reloads equal from text and from an archive."""
    code = build_referrer_chain_css_code()
    document = QECXDocument(code, code_name="css_4_2_2")

    # Bibliography: the code-defining entry plus the two the variants cite.
    knill = chain_reference()
    linke = Reference(
        key="linke_2017", title="Fault-tolerant quantum error detection",
        doi="10.1126/sciadv.1701074", arxiv="1611.06946")
    gottesman = Reference(
        key="gottesman_2016", title="Quantum fault tolerance in small experiments",
        arxiv="1610.03507")
    gottesman_review = Reference(
        key="gottesman_review_2009",
        title="An Introduction to Quantum Error Correction and Fault-Tolerant "
              "Quantum Computation",
        arxiv="0904.2557")
    for citation in (knill, linke, gottesman, gottesman_review):
        document.add_reference(citation)

    # Register template: the data register is auto-seeded, so only the ancilla
    # and the spare flag bit are registered here.
    ancilla = RegisterTemplateEntry("ancilla", 1, RegisterPurpose.SYNDROME)
    document.add_ancilla_register_template(ancilla)
    document.add_classical_register_template(
        RegisterTemplateEntry("flagc", 1, RegisterPurpose.FLAG))

    # Operations: one variant of each kind the code supports, all built
    # against the document's auto-seeded data-register entry.
    data_qreg = document.data_qreg
    preparation = _ghz_ladder_preparation(data_qreg, linke)
    syndrome = _bare_ancilla_syndrome(data_qreg, ancilla, linke)
    logical_gate = _transversal_cz(data_qreg, gottesman)
    data_measurement = _destructive_z_measurement(data_qreg, gottesman)
    logical_measurement = _ancilla_z_measurement(data_qreg, ancilla, gottesman_review)
    for variant in (preparation, syndrome, logical_gate, data_measurement, logical_measurement):
        document.add_operation(variant)

    # Error-correction cycles: a single round, and a code-distance-many one.
    document.add_error_correction_cycle_variant(ECCycleVariant(
        name="single_round", steps=(ECCycleStep(measurement=syndrome),), fault_tolerant=False))
    document.add_error_correction_cycle_variant(ECCycleVariant(
        name="repeated", steps=(ECCycleStep(measurement=syndrome, repeat=ref(code).d),),
        fault_tolerant=False))

    # Layout before the decoder: the color tag resolves a reference into it.
    layout = _square_layout(data_qreg, ancilla)
    document.set_qubit_layout(layout)
    face_colors = ref(layout).cell_complex.faces.each.color
    document.add_decoder(DecoderEntry(
        slug="chromobius",
        tags=(DecoderTag(
            name="color",
            by_source={SyndromeSource.H_X: face_colors, SyndromeSource.H_Z: face_colors}),)))
    document.add_decoder(DecoderEntry(slug="pymatching"))

    document.update_properties(
        author=("A. Tester",), license="CC-BY-4.0",
        creator="hand-written synthetic test document",
        description="Authoring-flow [[4, 2, 2]] document.")
    document.set_externalization(syndrome, "qasm", True)

    assert document.missing() == ()
    assert document.validate() == ()

    text_target = tmp_path / "authored_text.qecx"
    archive_target = tmp_path / "authored_archive.qecx"
    document.save(text_target, layout="inline")
    document.save(archive_target)
    from_text = QECXDocument.load(text_target)
    from_archive = QECXDocument.load(archive_target)

    assert from_text == document
    assert from_archive == document
    assert from_text == from_archive

    # Envelopes: everything inline writes text, while the hinted circuit is the
    # one payload the default save places in a member.
    assert _members(text_target) is None
    assert _members(archive_target) == _external_paths(from_archive)
    (syndrome_member,) = _external_paths(from_archive)

    authored_kinds = {
        "state_preparation", "syndrome_measurement", "logical_gates",
        "data_measurement", "logical_measurement"}
    assert ({kind: len(section) for kind, section in from_archive.operations.items() if section}
            == dict.fromkeys(authored_kinds, 1))

    reloaded_syndrome = from_archive.syndrome_measurements["bare_ancilla"]
    cycles = from_archive.error_correction_cycles
    assert set(cycles) == {"single_round", "repeated"}
    assert cycles.default is cycles["single_round"]
    assert all(
        step.measurement is reloaded_syndrome
        for cycle in cycles.values() for step in cycle.steps)
    assert cycles["repeated"].steps[0].repeat == ref(from_archive.code_data).d

    # The hint is not part of document equality, so it is asserted on its own.
    assert from_archive.externalized[reloaded_syndrome] == {"qasm": syndrome_member}
    assert (from_text.externalized[from_text.syndrome_measurements["bare_ancilla"]]
            == {"qasm": False})


# ---------------------------------------------------------------------------
# Loading and saving every shipped fixture unchanged
# ---------------------------------------------------------------------------


def test_shipped_fixture_reloads_equal_after_an_unchanged_save(
        tmp_path: Path, clean_fixture_paths: Path) -> None:
    """Every shipped fixture reloads equal after a default save, keeping each payload at the member it sat in."""
    document = QECXDocument.load(clean_fixture_paths)
    target = tmp_path / clean_fixture_paths.name
    document.save(target)
    reloaded = QECXDocument.load(target)
    assert reloaded == document
    # An externalized payload keeps its member path; one holding no content
    # stops being a member, so the reload's paths are a subset.
    assert _external_paths(reloaded) <= _external_paths(document)

    if not zipfile.is_zipfile(clean_fixture_paths):
        return
    assert zipfile.is_zipfile(target)
    with zipfile.ZipFile(clean_fixture_paths) as source, zipfile.ZipFile(target) as resaved:
        # Every reference of a shipped archive stands at a payload, so the
        # re-saved archive carries exactly the source members holding content.
        carried = {
            name for name in set(source.namelist()) - {_MANIFEST} if source.read(name).strip()}
        assert set(resaved.namelist()) - {_MANIFEST} == carried
        assert set(resaved.namelist()) - {_MANIFEST} == _external_paths(reloaded)


# ---------------------------------------------------------------------------
# Loading, editing, and saving again
# ---------------------------------------------------------------------------


def test_edits_to_a_loaded_document_survive_a_save_and_reload(tmp_path: Path) -> None:
    """An addition, a cascading replacement, an externalization hint, and a removal all reach the reloaded document."""
    document = QECXDocument.load(_EDIT_SOURCE)
    preparation = document.state_preparations["0"].default
    syndrome = document.syndrome_measurements.default
    gate_group = next(iter(document.logical_gates[_UNREFERENCED_GATE].values()))
    baseline_gates = set(document.logical_gates)
    baseline_resets = set(document.resets["0"])
    assert syndrome.description != _REPLACEMENT_DESCRIPTION

    # Add: the reset the fixture's own preparation circuit induces.
    added = ResetVariant.from_state_preparation(preparation, name="from_state_prep")
    document.add_operation(added)

    # Replace: the cycle steps citing the syndrome variant are rewritten too.
    document.replace_operation(syndrome, replace(syndrome, description=_REPLACEMENT_DESCRIPTION))

    document.set_externalization(added, "qasm", True)
    document.remove_operation(gate_group.default)

    target = tmp_path / "edited"
    document.save(target)
    reloaded = QECXDocument.load(target)

    assert reloaded == document
    assert _members(target) == _external_paths(reloaded)
    (added_member,) = _external_paths(reloaded)
    assert reloaded.externalized[reloaded.resets["0"]["from_state_prep"]] == {"qasm": added_member}

    assert set(reloaded.resets["0"]) == baseline_resets | {"from_state_prep"}
    assert reloaded.syndrome_measurements.default.description == _REPLACEMENT_DESCRIPTION
    assert all(
        step.measurement is reloaded.syndrome_measurements.default
        for cycle in reloaded.error_correction_cycles.values() for step in cycle.steps)
    assert set(reloaded.logical_gates) == baseline_gates - {_UNREFERENCED_GATE}
