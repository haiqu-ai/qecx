"""
test_viewer.py

Tests for qecx.QECXFile / QECXViewer (property accessors, display smokes,
circuit extraction, optional-dependency fallbacks).
"""
from __future__ import annotations

import copy
import io
import json
import re
from collections.abc import Callable
from dataclasses import replace
from html import escape
from pathlib import Path

import pytest
from qiskit.circuit import QuantumCircuit

from qecx import (
    DEFAULT_VIEWER_CONFIG,
    QECXFile,
    QECXValidationFailedError,
    ViewerConfig,
    load_qecx,
)
from qecx import viewer as viewer_module

from .conftest import (
    BROKEN_DIR,
    CURRENT_QECX_VERSION,
    TRIVIAL_DIR,
    VALID_DIR,
    listing_required_features,
    readouts_variant,
)


# Construction and accessors


def test_repr_html_operands_nested_with_logical_qubit() -> None:
    # The operand logical_qubit was silently dropped from the HTML; the shipped
    # valid fixtures all have null operands, which hid it. Built in-memory so the
    # viewer fix is self-contained (no fixture-file dependency). circuit_mode
    # "none" keeps this to the operand summary, not circuit rendering.
    stub = {"fault_tolerant": False, "qasm": "OPENQASM 3.0;"}
    data = {
        "qec_version": CURRENT_QECX_VERSION,
        "code": {
            "code_type": "css", "n": 2, "k": 2, "d": 1,
            "logical_operators": {"X": ["XI", "IX"], "Z": ["ZI", "IZ"]},
        },
        "register_template": {"per_code_block": {"data_qreg": {"size": 2}}},
        "operations": {
            "logical_gates": {
                "swap": [
                    {"operands": [
                        {"block": 0, "logical_qubit": 0, "role": "a"},
                        {"block": 0, "logical_qubit": 1, "role": "b"}],
                     "default": "plain", "variants": {"plain": stub}},
                    {"operands": [
                        {"block": 0, "logical_qubit": None},
                        {"block": 0, "logical_qubit": 0}],
                     "default": "plain", "variants": {"plain": stub}},
                ],
                "h": [
                    {"operands": [{"block": 0, "logical_qubit": 0}],
                     "default": "plain", "variants": {"plain": stub}},
                ],
            },
        },
    }
    html = QECXFile(data=data, source="in-memory").view(circuit_mode="none")._repr_html_()

    # Per-operand render: q<lq>, role suffix, "*" for a null wildcard.
    assert "q0 (a)" in html
    assert "q1 (b)" in html
    assert "q*" in html
    # The two swap operand groups nest under one foldable per gate, not the old
    # flat per-group label; the single-group "h" shows its operands directly.
    assert "(2 operand groups)" in html
    assert "[group 0]" not in html


def test_load_returns_qecfile(valid_fixture_paths: Path) -> None:
    qf = load_qecx(valid_fixture_paths, validate=False)

    assert isinstance(qf, QECXFile)
    assert isinstance(qf.name, str) and qf.name
    assert isinstance(qf.n, int)
    assert isinstance(qf.k, int)
    # ``d`` is either an int (symmetric) or a dict {"X": ..., "Z": ...}.
    assert isinstance(qf.d, (int, dict))


def test_steane_scalar_metadata() -> None:
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)

    assert qf.name == "Steane Code"
    assert qf.n == 7
    assert qf.k == 1
    assert qf.d == 3


def test_steane_property_accessors_return_dicts() -> None:
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)

    code = qf.code
    operations = qf.operations
    properties = qf.properties

    assert isinstance(code, dict) and "code_type" in code
    assert isinstance(operations, dict) and "syndrome_measurement" in operations
    assert isinstance(properties, dict) and "references" in properties


# error_correction_cycle property


def test_error_correction_cycle_resolves_step_ref() -> None:
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)

    section = qf.error_correction_cycle

    assert section["variants"]["repeated_non_ft"]["steps"][0]["repeat"] == 3
    # One whole-section equality pins "everything else passes through
    # unchanged": the resolved section equals the raw section with only
    # the ref dict replaced by the integer it addresses (code.d == 3).
    expected = qf.to_dict()["error_correction_cycle"]
    expected["variants"]["repeated_non_ft"]["steps"][0]["repeat"] = 3
    assert section == expected


def test_error_correction_cycle_cycle_level_ref_and_plain_integer() -> None:
    # The shipped fixture only carries a step-level ref; amend it to
    # exercise a cycle-level ref and a plain-integer repeat side by side.
    data = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False).to_dict()
    variants = data["error_correction_cycle"]["variants"]
    variants["non_ft"]["repeat"] = 2
    variants["repeated_non_ft"]["repeat"] = {"ref": "code.d"}
    qf = QECXFile(data=data)

    section = qf.error_correction_cycle

    assert section["variants"]["non_ft"]["repeat"] == 2
    assert section["variants"]["repeated_non_ft"]["repeat"] == 3


def test_error_correction_cycle_is_fresh_copy_preserving_raw_refs() -> None:
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)

    section = qf.error_correction_cycle

    assert section is not qf._data["error_correction_cycle"]
    # Mutating the returned copy must not leak into later accesses...
    section["variants"]["repeated_non_ft"]["steps"][0]["repeat"] = 999
    fresh = qf.error_correction_cycle
    assert fresh["variants"]["repeated_non_ft"]["steps"][0]["repeat"] == 3
    # ...and to_dict() still carries the raw parametric form.
    raw = qf.to_dict()["error_correction_cycle"]
    assert raw["variants"]["repeated_non_ft"]["steps"][0]["repeat"] == {
        "ref": "code.d"}


@pytest.mark.parametrize(
    "ref_path",
    [
        "code.nope",   # does not resolve to a field
        "code.name",   # resolves to a string, not an integer
    ],
)
def test_error_correction_cycle_bad_ref_raises(ref_path: str) -> None:
    data = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False).to_dict()
    step = data["error_correction_cycle"]["variants"]["repeated_non_ft"]["steps"][0]
    step["repeat"] = {"ref": ref_path}
    qf = QECXFile(data=data)

    with pytest.raises(ValueError):
        qf.error_correction_cycle


def test_error_correction_cycle_without_refs_roundtrips() -> None:
    data = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False).to_dict()
    step = data["error_correction_cycle"]["variants"]["repeated_non_ft"]["steps"][0]
    step["repeat"] = 5
    qf = QECXFile(data=data)

    assert qf.error_correction_cycle == data["error_correction_cycle"]


# decoder_config property


def test_decoder_config_resolves_projection_ref(color_code_qecx_dict: dict) -> None:
    qf = QECXFile(data=copy.deepcopy(color_code_qecx_dict))

    section = qf.decoder_config

    # The ``*`` projection maps faces.*.color to one color per face.
    faces = color_code_qecx_dict["qubit_layout"]["cell_complex"]["faces"]
    expected = [face["color"] for face in faces]
    assert section["chromobius"]["color"]["H_X"] == expected
    assert section["chromobius"]["color"]["H_Z"] == expected
    # A ref-free subsection passes through unchanged.
    assert section["tesseract"] == {}


def test_decoder_config_resolves_scalar_ref() -> None:
    # A ref with no ``*`` resolves to the scalar the dot-path addresses.
    data = {
        "code": {"d": 5},
        "decoder_config": {
            "chromobius": {"parameters": {"distance": {"ref": "code.d"}}},
        },
    }
    qf = QECXFile(data=data)

    section = qf.decoder_config

    assert section["chromobius"]["parameters"]["distance"] == 5


def test_decoder_config_none_when_absent(steane_qecx_dict: dict) -> None:
    qf = QECXFile(data=copy.deepcopy(steane_qecx_dict))

    assert qf.decoder_config is None


def test_decoder_config_returns_fresh_copy_and_preserves_raw_refs(
    color_code_qecx_dict: dict,
) -> None:
    qf = QECXFile(data=copy.deepcopy(color_code_qecx_dict))

    section = qf.decoder_config

    faces = color_code_qecx_dict["qubit_layout"]["cell_complex"]["faces"]
    expected_colors = [face["color"] for face in faces]
    assert section is not qf._data["decoder_config"]
    # Mutating the returned copy must not leak into later accesses...
    section["chromobius"]["color"]["H_X"] = ["mutated"]
    fresh = qf.decoder_config
    assert fresh["chromobius"]["color"]["H_X"] == expected_colors
    # ...and to_dict() still carries the raw parametric form.
    raw = qf.to_dict()["decoder_config"]
    assert raw["chromobius"]["color"]["H_X"] == {
        "ref": "qubit_layout.cell_complex.faces.*.color"}


@pytest.mark.parametrize(
    "ref_path",
    [
        "code.nope",   # dot-path resolves to nothing
        "code.d.*.x",  # a ``*`` projection where there is no list
        # two or more ``*`` segments: multi-projection is unsupported.
        "qubit_layout.cell_complex.faces.*.vertices.*",
    ],
)
def test_decoder_config_bad_ref_raises(ref_path: str) -> None:
    data = {
        "code": {"d": 5},
        "decoder_config": {"chromobius": {"parameters": {"distance": {"ref": ref_path}}}},
    }
    qf = QECXFile(data=data)

    with pytest.raises(ValueError):
        qf.decoder_config


# Decoder-config rendering


def _fixture_face_colors(qf: QECXFile) -> list[int]:
    """Per-face colors the ``color`` tag's refs resolve to, in face order."""
    faces = qf.to_dict()["qubit_layout"]["cell_complex"]["faces"]
    return [face["color"] for face in faces]


def _contains_ordered_run(text: str, values: list[int]) -> bool:
    """Whether ``values`` appears as a contiguous run of integer tokens in ``text``.

    Separator-agnostic: extracts integer tokens (any markup or delimiter
    between them) so a faithful render that resolved the refs matches, while a
    raw-ref echo (which lacks the resolved values) does not.
    """
    tokens = [int(t) for t in re.findall(r"-?\d+", text)]
    return any(
        tokens[i:i + len(values)] == values
        for i in range(len(tokens) - len(values) + 1)
    )


def test_html_decoder_config_section_renders_slugs_tag_and_resolved_ref() -> None:
    qf = load_qecx(VALID_DIR / "color_488_d5.qecx", validate=False)
    colors = _fixture_face_colors(qf)

    html = qf.view(circuit_mode="none")._html_decoder_config_section()

    # Slugs (tesseract too, though empty), the tag name, and the ref path.
    assert "chromobius" in html
    assert "tesseract" in html
    assert "color" in html
    assert "qubit_layout.cell_complex.faces.*.color" in html
    # The resolved projection, not just the ref echoed: the ordered color
    # sequence appears as a contiguous run alongside the path.
    assert _contains_ordered_run(html, colors)
    # Resolved value renders before its (dimmed) ref path.
    assert html.index(str(colors)) < html.index("qubit_layout.cell_complex.faces.*.color")
    # Slugs are collapsed by default, like the ECC section's variants.
    assert "<details><summary><b>Chromobius (chromobius)</b>" in html
    # An empty slug (tesseract: no parameters, no tags) is not collapsible.
    assert "<b>Tesseract (tesseract)</b>" in html
    assert "<details><summary><b>Tesseract (tesseract)</b>" not in html


def test_show_decoder_config_prints_slugs_tag_and_resolved_ref(
    capsys: pytest.CaptureFixture[str],
) -> None:
    qf = load_qecx(VALID_DIR / "color_488_d5.qecx", validate=False)
    colors = _fixture_face_colors(qf)

    qf.view(circuit_mode="none").show_decoder_config()
    out = capsys.readouterr().out

    assert "chromobius" in out
    assert "Chromobius (chromobius)" in out
    assert "Tesseract (tesseract)" in out
    assert "color" in out
    assert "qubit_layout.cell_complex.faces.*.color" in out
    assert _contains_ordered_run(out, colors)
    # Resolved value renders before its ref path (in parentheses).
    assert out.index(str(colors)) < out.index("qubit_layout.cell_complex.faces.*.color")


def test_repr_html_wires_decoder_section_before_properties() -> None:
    qf = load_qecx(VALID_DIR / "color_488_d5.qecx", validate=False)

    html = qf.view(circuit_mode="none")._repr_html_()

    # Decoder content is present in the full document render.
    assert "chromobius" in html
    # It renders before the Properties section, a stable unique anchor.
    assert html.index("chromobius") < html.index("Properties")


def test_summary_lists_decoder_slugs() -> None:
    qf = load_qecx(VALID_DIR / "color_488_d5.qecx", validate=False)
    # summary writes through Console(file=...); capsys does not reliably
    # capture rich console output, so route a buffer instead.
    buf = io.StringIO()

    qf.view(circuit_mode="none").summary(file=buf)
    output = buf.getvalue()

    assert "Decoders" in output
    assert "chromobius" in output
    assert "tesseract" in output
    assert "Chromobius" in output
    assert "Tesseract" in output


def test_decoder_config_bad_ref_degrades_to_path(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A slightly-broken unvalidated file must render without raising: the
    # resolving accessor is stricter than the viewer, which degrades to the
    # path alone. Rebuilt in-memory so validate=False keeps the bad ref intact.
    data = load_qecx(VALID_DIR / "color_488_d5.qecx", validate=False).to_dict()
    data["decoder_config"] = {
        "chromobius": {"color": {"H_X": {"ref": "code.does_not_exist"}}},
    }
    qf = QECXFile(data=data)

    html = qf.view(circuit_mode="none")._html_decoder_config_section()
    full = qf.view(circuit_mode="none")._repr_html_()
    qf.view(circuit_mode="none").show_decoder_config()
    out = capsys.readouterr().out

    # No exception escaped and the bad ref path still appears (path-only).
    assert "code.does_not_exist" in html
    assert "code.does_not_exist" in full
    assert "code.does_not_exist" in out


def test_decoder_section_absent_when_no_decoder_config() -> None:
    # steane_7_1_3 carries no decoder_config: neither the HTML section header
    # nor the summary line may appear.
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)

    html = qf.view(circuit_mode="none")._repr_html_()
    assert "Decoders" not in html

    buf = io.StringIO()
    qf.view(circuit_mode="none").summary(file=buf)
    assert "Decoders" not in buf.getvalue()


def test_decoder_section_suppressed_when_empty_decoder_config() -> None:
    # An empty decoder_config ({}) is valid but has nothing to show; all render
    # paths suppress it, matching the absent case (not just non-dict values).
    data = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False).to_dict()
    data["decoder_config"] = {}
    view = QECXFile(data=data).view(circuit_mode="none")

    assert view._html_decoder_config_section() == ""
    assert "Decoders" not in view._repr_html_()

    detail = io.StringIO()
    view.show_decoder_config(file=detail)
    assert detail.getvalue() == ""

    summary = io.StringIO()
    view.summary(file=summary)
    assert "Decoders" not in summary.getvalue()


# Display smokes


def test_summary_smoke() -> None:
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)
    # summary(file=buf) routes the rich branch's Console through the buffer;
    # capsys would not capture rich output gated on `out is sys.stdout`.
    buf = io.StringIO()

    qf.view().summary(file=buf)
    output = buf.getvalue()

    assert output
    assert "Steane Code" in output
    assert "H_X" in output


@pytest.mark.slow
def test_repr_html_smoke() -> None:
    qf = load_qecx(VALID_DIR / "color_488_d5.qecx", validate=False)

    output = qf._repr_html_()

    assert isinstance(output, str)
    assert output
    assert "Qubit Layout" in output
    assert "Cell Complex" in output
    # Cell-complex visualization is embedded as a base64 PNG when matplotlib is available.
    assert "data:image/png;base64," in output


def test_show_variant_smoke(capsys: pytest.CaptureFixture[str]) -> None:
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)

    qf.view().show_variant("syndrome_measurement", "non_ft", draw_circuit=False)
    out = capsys.readouterr().out

    assert out
    assert "non_ft" in out
    assert "q_data" in out


def test_show_gate_smoke(capsys: pytest.CaptureFixture[str]) -> None:
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)

    qf.view().show_gate("h", draw_circuit=False)
    out = capsys.readouterr().out

    assert out
    assert "Logical Gate: h" in out
    assert "transversal" in out


def test_show_matrix_smoke(capsys: pytest.CaptureFixture[str]) -> None:
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)

    qf.view().show_matrix("H_X")
    out = capsys.readouterr().out

    assert out
    assert "H_X" in out
    assert "3x7" in out


def test_show_matrix_missing_field(capsys: pytest.CaptureFixture[str]) -> None:
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)

    qf.view().show_matrix("not_a_field")
    out = capsys.readouterr().out

    assert "not found" in out


# Unknown required features

# A feature name no feature table holds.
_UNKNOWN_FEATURE = "unknown_feature"


def _requiring_unknown_feature(steane_qecx_dict: dict, directory: Path) -> QECXFile:
    """The steane fixture requiring a feature no reader knows, read by ``load_qecx`` without validation."""
    data = copy.deepcopy(steane_qecx_dict)
    data["required_features"] = [_UNKNOWN_FEATURE]
    source = directory / "document.qecx"
    source.write_text(json.dumps(data), encoding="utf-8")
    return load_qecx(source, validate=False)


@pytest.mark.parametrize("has_rich", [True, False], ids=["rich", "plain"])
def test_summary_names_unknown_required_features(
        steane_qecx_dict: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, has_rich: bool) -> None:
    """The raw loader reads a document requiring an unknown feature without validation, and its terminal summary names it."""
    monkeypatch.setattr(viewer_module, "_HAS_RICH", has_rich)
    buf = io.StringIO()

    _requiring_unknown_feature(steane_qecx_dict, tmp_path).view().summary(file=buf)
    output = buf.getvalue()

    assert output
    assert _UNKNOWN_FEATURE in output


def test_html_names_unknown_required_features(steane_qecx_dict: dict, tmp_path: Path) -> None:
    """The raw loader reads a document requiring an unknown feature without validation, and its HTML view names it."""
    output = _requiring_unknown_feature(steane_qecx_dict, tmp_path).view(circuit_mode="none")._repr_html_()

    assert output
    assert _UNKNOWN_FEATURE in output


def test_html_names_every_unknown_required_feature(tmp_path: Path) -> None:
    """The HTML view of a document requiring several unknown features names each of them."""
    names = ["first_unknown_feature", "second_unknown_feature"]
    path = listing_required_features(VALID_DIR / "steane_7_1_3.qecx", tmp_path, names)

    output = load_qecx(path, validate=False).view(circuit_mode="none")._repr_html_()

    assert all(name in output for name in names)


def test_rich_summary_prints_an_unknown_feature_name_with_markup_literally(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An unknown feature name that reads as terminal markup is printed as written."""
    monkeypatch.setattr(viewer_module, "_HAS_RICH", True)
    path = listing_required_features(VALID_DIR / "steane_7_1_3.qecx", tmp_path, ["[/name]"])
    buf = io.StringIO()

    load_qecx(path, validate=False).view().summary(file=buf)

    assert "[/name]" in buf.getvalue()


def test_html_escapes_an_unknown_feature_name(tmp_path: Path) -> None:
    """An unknown feature name that holds HTML is escaped in the HTML view."""
    path = listing_required_features(VALID_DIR / "steane_7_1_3.qecx", tmp_path, ["<b>name</b>"])

    output = load_qecx(path, validate=False).view(circuit_mode="none")._repr_html_()

    assert "&lt;b&gt;name&lt;/b&gt;" in output
    assert "<b>name</b>" not in output


@pytest.mark.parametrize("required", [None, [1]], ids=["null", "non_string_entry"])
def test_views_render_a_document_with_mistyped_required_features(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, required: object) -> None:
    """The terminal summaries and the HTML view show a document whose ``required_features`` is not a list of strings."""
    path = listing_required_features(VALID_DIR / "steane_7_1_3.qecx", tmp_path, required)
    viewer = load_qecx(path, validate=False).view(circuit_mode="none")
    outputs = [viewer._repr_html_()]
    for has_rich in (True, False):
        monkeypatch.setattr(viewer_module, "_HAS_RICH", has_rich)
        buf = io.StringIO()
        viewer.summary(file=buf)
        outputs.append(buf.getvalue())

    assert all("Steane" in output for output in outputs)


# Circuit extraction


def test_get_circuit_syndrome_measurement_non_ft() -> None:
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)

    circuit = qf.view().get_circuit("syndrome_measurement", "non_ft")

    assert isinstance(circuit, QuantumCircuit)
    # Steane non_ft fragment declares q_data[7] + a_syndrome[3] = 10 qubits
    # and c_z_syndrome[3] + c_x_syndrome[3] = 6 clbits, with cx for the
    # stabilizer-extraction CNOTs.
    assert circuit.num_qubits == 10
    assert circuit.num_clbits == 6
    assert "cx" in circuit.count_ops()


def test_get_circuit_unknown_variant_raises() -> None:
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)

    with pytest.raises(ValueError):
        qf.view().get_circuit("syndrome_measurement", "no_such_variant")


# Outer-key addressing


def test_get_circuit_gate_outer_key_selects_that_gate() -> None:
    # Steane declares "transversal" under h, s and cx alike. Addressing cx
    # must return the two-block CNOT fragment, not the first gate that
    # happens to declare the name: the single-block h fragment.
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)

    circuit = qf.view().get_circuit("logical_gates", "transversal", outer_key="cx")

    assert isinstance(circuit, QuantumCircuit)
    assert circuit.num_qubits == 14
    assert [reg.name for reg in circuit.qregs] == ["q_data_ctrl", "q_data_tgt"]
    assert dict(circuit.count_ops()) == {"cx": 7}


def test_get_circuit_observable_outer_key_selects_that_observable() -> None:
    # The trivial CSS fixture declares ZZ.shor_cat and XZ.bare_ancilla; the
    # key picks the observable, so a variant declared under a different one
    # is absent rather than substituted.
    view = load_qecx(TRIVIAL_DIR / "css.qecx", validate=False).view()

    circuit = view.get_circuit("logical_measurement", "shor_cat", outer_key="ZZ")

    assert circuit.num_qubits == 4
    assert circuit.num_clbits == 1
    assert "measure" in circuit.count_ops()
    with pytest.raises(ValueError, match="not found"):
        view.get_circuit("logical_measurement", "shor_cat", outer_key="XZ")


def test_get_circuit_unknown_gate_key_lists_declared_keys() -> None:
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)

    with pytest.raises(ValueError, match="has no gate 'cnot'") as excinfo:
        qf.view().get_circuit("logical_gates", "transversal", outer_key="cnot")

    # The declared keys ride the message, so a caller can correct the call
    # from what it printed.
    assert "cx" in str(excinfo.value)


def test_get_circuit_omitted_gate_key_with_several_declared_raises() -> None:
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)

    with pytest.raises(ValueError, match="pass outer_key"):
        qf.view().get_circuit("logical_gates", "transversal")


def test_get_circuit_omitted_gate_key_auto_selects_single_gate() -> None:
    # No shipped fixture declares exactly one gate, so the single-key case is
    # built by dropping the others from a loaded document.
    data = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False).to_dict()
    gates = data["operations"]["logical_gates"]
    data["operations"]["logical_gates"] = {"cx": gates["cx"]}

    circuit = QECXFile(data=data).view().get_circuit("logical_gates", "transversal")

    assert circuit.num_qubits == 14
    assert [reg.name for reg in circuit.qregs] == ["q_data_ctrl", "q_data_tgt"]


def test_get_circuit_variant_in_several_gate_groups_raises() -> None:
    # The trivial CSS fixture declares "plain" in both operand groups of h,
    # with a different body in each, so the gate key alone picks no body.
    view = load_qecx(TRIVIAL_DIR / "css.qecx", validate=False).view()

    with pytest.raises(ValueError, match="operand groups 0, 1") as excinfo:
        view.get_circuit("logical_gates", "plain", outer_key="h")

    # Gates have a group-precise accessor; the message routes to it.
    assert "get_gate_circuit" in str(excinfo.value)


def test_get_circuit_variant_in_several_observable_groups_raises() -> None:
    # Observables have no group-precise accessor, so their ambiguity message
    # says so rather than routing. Built by duplicating ZZ's only group.
    data = load_qecx(TRIVIAL_DIR / "css.qecx", validate=False).to_dict()
    groups = data["operations"]["logical_measurement"]["ZZ"]
    groups.append(copy.deepcopy(groups[0]))

    with pytest.raises(ValueError, match="operand groups 0, 1") as excinfo:
        QECXFile(data=data).view().get_circuit(
            "logical_measurement", "shor_cat", outer_key="ZZ")

    assert "No group-precise accessor" in str(excinfo.value)


def test_get_circuit_flat_component_rejects_outer_key() -> None:
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)

    with pytest.raises(ValueError, match="takes no outer key"):
        qf.view().get_circuit("syndrome_measurement", "non_ft", outer_key="Z")


def test_get_circuit_unknown_keyed_container_key_raises() -> None:
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)

    with pytest.raises(ValueError, match="has no state '1'") as excinfo:
        qf.view().get_circuit("state_preparation", "non_ft", outer_key="1")

    assert "Declared: 0" in str(excinfo.value)


def test_get_circuit_omitted_keyed_container_key_raises() -> None:
    # The trivial CSS fixture measures in two bases, so the basis cannot be
    # inferred; the message names both.
    view = load_qecx(TRIVIAL_DIR / "css.qecx", validate=False).view()

    with pytest.raises(ValueError, match="pass outer_key") as excinfo:
        view.get_circuit("data_measurement", "direct")

    message = str(excinfo.value)
    assert "Z" in message
    assert "X" in message


def test_show_variant_header_names_the_addressed_gate(
        capsys: pytest.CaptureFixture[str]) -> None:
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)

    qf.view().show_variant("logical_gates", "transversal", outer_key="cx",
                           draw_circuit=False)
    out = capsys.readouterr().out

    # The header chip names the addressed gate, and the body below it is that
    # gate's: the two-block CNOT declares q_data_ctrl.
    assert "Logical Gates cx / transversal" in out
    assert "q_data_ctrl" in out


def test_show_variant_prints_the_diagnostic_get_circuit_raises(
        capsys: pytest.CaptureFixture[str]) -> None:
    # Display methods stay free of exceptions: the same text the accessor
    # raises is printed instead, so the CLI reports it without a traceback.
    view = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False).view()
    with pytest.raises(ValueError) as excinfo:
        view.get_circuit("logical_gates", "transversal", outer_key="cnot")

    view.show_variant("logical_gates", "transversal", outer_key="cnot",
                      draw_circuit=False)
    out = capsys.readouterr().out

    assert out.strip() == str(excinfo.value)


def test_html_placeholder_copy_line_carries_outer_key() -> None:
    # Zero budgets put every variant on the placeholder tier, which offers a
    # copy-line for explicit rendering. The component and the key travel as
    # separate arguments so the line runs as written.
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)

    rendered = qf.view(circuit_mpl_total_budget=0,
                       circuit_text_total_budget=0)._repr_html_()

    assert escape("show_variant('logical_gates', 'transversal', outer_key='cx'") in rendered
    # The arguments the line carries address a variant that resolves, so the
    # hint is runnable rather than merely well-formed.
    assert isinstance(
        qf.view().get_circuit("logical_gates", "transversal", outer_key="cx"),
        QuantumCircuit,
    )


# Group-precise gate access


def test_get_gate_circuit_returns_the_addressed_group_variant() -> None:
    # The trivial CSS fixture's swap declares three operand groups: "alternate"
    # sits in group 0, which the default group_index reaches, and "wild" only
    # in group 2, which nothing but the index can reach.
    view = load_qecx(TRIVIAL_DIR / "css.qecx", validate=False).view()

    alternate = view.get_gate_circuit("swap", "alternate")
    wild = view.get_gate_circuit("swap", "wild", group_index=2)

    assert isinstance(alternate, QuantumCircuit)
    assert isinstance(wild, QuantumCircuit)
    assert [reg.name for reg in alternate.qregs] == ["q_data"]
    # The decomposed swap and the native one differ in their op counts, so the
    # two indices return distinguishable bodies.
    assert dict(alternate.count_ops()) == {"cx": 3}
    assert dict(wild.count_ops()) == {"swap": 1}


def test_get_gate_circuit_group_index_selects_among_same_named_variants() -> None:
    # h declares "plain" in both of its operand groups, one per logical qubit.
    # The two bodies agree on every aggregate property, so the operand each
    # acts on is what separates them.
    view = load_qecx(TRIVIAL_DIR / "css.qecx", validate=False).view()

    first = view.get_gate_circuit("h", "plain", group_index=0)
    second = view.get_gate_circuit("h", "plain", group_index=1)

    assert dict(first.count_ops()) == dict(second.count_ops()) == {"h": 1}
    assert first.find_bit(first.data[0].qubits[0]).index == 0
    assert second.find_bit(second.data[0].qubits[0]).index == 1


def test_get_gate_circuit_absent_gate_raises() -> None:
    # Steane declares cx, not cnot.
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)

    with pytest.raises(ValueError, match="Gate 'cnot' not found"):
        qf.view().get_gate_circuit("cnot", "transversal")


def test_get_gate_circuit_absent_variant_in_group_raises() -> None:
    # swap's group 1 declares only "plain", so a name carried by a sibling
    # group is absent here rather than resolved from wherever it does appear.
    view = load_qecx(TRIVIAL_DIR / "css.qecx", validate=False).view()

    with pytest.raises(ValueError, match="not found in gate 'swap' group 1"):
        view.get_gate_circuit("swap", "alternate", group_index=1)


def test_get_gate_circuit_group_index_out_of_range_raises() -> None:
    # swap declares three groups, so index 3 is one past the last.
    view = load_qecx(TRIVIAL_DIR / "css.qecx", validate=False).view()

    with pytest.raises(ValueError, match="out of range"):
        view.get_gate_circuit("swap", "plain", group_index=3)


def test_get_gate_circuit_negative_group_index_raises() -> None:
    # "wild" is declared in swap's last group, which a negative index reaches
    # under Python's sequence wrap-around. The argument numbers a group, so it
    # is rejected rather than counted from the back.
    view = load_qecx(TRIVIAL_DIR / "css.qecx", validate=False).view()

    with pytest.raises(ValueError, match="out of range"):
        view.get_gate_circuit("swap", "wild", group_index=-1)


# Optional-dependency absent branches


def test_summary_without_rich(
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(viewer_module, "_HAS_RICH", False)
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)

    qf.view().summary()
    out = capsys.readouterr().out

    assert out
    # The plain-text branch prints these tokens unconditionally; their
    # absence would mean the rich branch ran despite the flag flip.
    assert "Steane Code" in out
    assert "Registers" in out


def test_get_circuit_without_qasm3_raises(
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(viewer_module, "_HAS_QASM3", False)
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)

    with pytest.raises(ImportError):
        qf.view().get_circuit("syndrome_measurement", "non_ft")


def test_repr_html_without_matplotlib(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(viewer_module, "_HAS_MATPLOTLIB", False)
    qf = load_qecx(VALID_DIR / "color_488_d5.qecx", validate=False)

    output = qf._repr_html_()

    assert "Visualization unavailable" in output
    assert "install python-qecx[viewer]" in output
    assert "data:image/png;base64," not in output


# Layout drawing


def test_draw_layout_auto_enables_qubit_indices_below_threshold() -> None:
    qf = load_qecx(VALID_DIR / "color_488_d5.qecx", validate=False)

    _fig, ax = qf.view().draw_layout()

    # ax.texts is populated only by qubit-index annotations under default
    # show_vertex_indices=False / show_face_indices=False; require at least the
    # n data-qubit annotations so a regression that drops the data-register
    # branch fails even if ancilla annotations remain.
    assert len(ax.texts) >= qf.n


def test_draw_layout_auto_disables_qubit_indices_above_threshold(
        color_code_qecx_dict: dict) -> None:
    big = copy.deepcopy(color_code_qecx_dict)
    big["qubit_layout"]["qubit_placement"]["data_qreg"]["mapping"] = list(range(17)) * 4
    qf = QECXFile(big)

    _fig, ax = qf.view().draw_layout()

    assert len(ax.texts) == 0


# Validation on construction


def test_load_valid_fixture_default_validates() -> None:
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx")

    assert isinstance(qf, QECXFile)


def test_load_valid_fixture_validate_false_equivalent() -> None:
    qf_default = load_qecx(VALID_DIR / "steane_7_1_3.qecx")
    qf_skipped = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)

    assert qf_default == qf_skipped


def test_load_broken_fixture_default_raises() -> None:
    with pytest.raises(QECXValidationFailedError):
        load_qecx(BROKEN_DIR / "MULTIPLE_VIOLATIONS.qecx")


def test_load_broken_fixture_validate_false_succeeds() -> None:
    qf = load_qecx(BROKEN_DIR / "MULTIPLE_VIOLATIONS.qecx", validate=False)

    assert isinstance(qf, QECXFile)
    assert isinstance(qf._data, dict)


# ViewerConfig


def test_default_viewer_config_is_mutable_singleton() -> None:
    # Sanity-check the field's starting value before mutating the singleton;
    # restore in a try/finally so a failing assertion does not leak state
    # into other tests via the shared module-level handle.
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)
    pre_viewer = qf.view()
    assert pre_viewer.config.circuit_mode == "auto"

    DEFAULT_VIEWER_CONFIG.circuit_mode = "text"
    try:
        # New viewers see the mutated default.
        new_viewer = qf.view()
        assert new_viewer.config.circuit_mode == "text"
        # Construction-time replace makes existing viewers independent of
        # subsequent singleton mutation.
        assert pre_viewer.config.circuit_mode == "auto"
    finally:
        DEFAULT_VIEWER_CONFIG.circuit_mode = "auto"


def test_viewer_per_call_override_circuit_scale() -> None:
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)
    pre_default = DEFAULT_VIEWER_CONFIG.circuit_scale

    assert qf.view(circuit_scale=2.5).config.circuit_scale == 2.5
    # The override path must not leak into the module singleton.
    assert DEFAULT_VIEWER_CONFIG.circuit_scale == pre_default
    assert qf.view().config.circuit_scale == pre_default


def test_viewer_per_call_override_on_top_of_passed_config() -> None:
    """QECXFile.view(config=...) starts from the passed config, applies its overrides, and leaves config and default unchanged."""
    # figure_format differs from the default, so a viewer built from DEFAULT_VIEWER_CONFIG instead of cfg fails the check.
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)
    cfg = ViewerConfig(figure_format="svg")
    assert cfg != DEFAULT_VIEWER_CONFIG and cfg.circuit_scale != 2.5
    cfg_before = replace(cfg)
    default_before = replace(DEFAULT_VIEWER_CONFIG)

    viewer = qf.view(config=cfg, circuit_scale=2.5)

    assert viewer.config == replace(cfg_before, circuit_scale=2.5)
    assert cfg == cfg_before
    assert DEFAULT_VIEWER_CONFIG == default_before


def test_viewer_holds_a_copy_of_a_passed_config() -> None:
    """QECXFile.view(config) without overrides holds a copy, so later changes to config do not reach the viewer."""
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)
    cfg = ViewerConfig(figure_format="svg")
    cfg_before = replace(cfg)

    viewer = qf.view(cfg)
    cfg.circuit_mode = "text" if cfg.circuit_mode != "text" else "none"

    assert viewer.config == cfg_before


def test_viewer_rejects_an_unknown_override() -> None:
    """QECXFile.view raises TypeError for an override that is not a ViewerConfig field, rather than dropping it."""
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)
    with pytest.raises(TypeError):
        qf.view(not_a_viewer_config_field=1)


def test_cli_no_circuit_maps_to_circuit_mode_none(
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch) -> None:
    # Capture the kwargs forwarded to ``QECXFile.view`` so we can verify the
    # ``--no-circuit`` -> ``circuit_mode="none"`` mapping directly, in
    # addition to asserting the user-visible no-circuit-output behaviour.
    from qecx.__main__ import main

    captured_kwargs: dict[str, object] = {}
    original_view = QECXFile.view

    def capturing_view(self, **kwargs):
        captured_kwargs.update(kwargs)
        return original_view(self, **kwargs)

    monkeypatch.setattr(QECXFile, "view", capturing_view)

    fixture = VALID_DIR / "steane_7_1_3.qecx"
    rc = main([
        str(fixture),
        "--no-circuit",
        "--variant",
        "syndrome_measurement.non_ft",
    ])

    captured = capsys.readouterr()
    output = captured.out + captured.err

    assert rc == 0
    assert captured_kwargs.get("circuit_mode") == "none"
    # Variant header still prints; the qiskit-rendered ``Circuit:`` block
    # is suppressed by the existing ``draw_circuit=False`` plumbing.
    assert "non_ft" in output
    assert "Circuit:" not in output


# Figure format


def test_repr_html_default_format_is_png() -> None:
    qf = load_qecx(VALID_DIR / "color_488_d5.qecx", validate=False)

    html = qf._repr_html_()

    assert 'data:image/png;base64,' in html
    assert '<svg ' not in html


def test_repr_html_svg_opt_in_emits_svg() -> None:
    qf = load_qecx(VALID_DIR / "color_488_d5.qecx", validate=False)

    html = qf.view(figure_format="svg")._repr_html_()

    assert '<svg ' in html
    assert 'data:image/png;base64,' not in html


# Render cascade (per-variant)


def _pad_qasm_with_gates(qasm: str, n_extra: int) -> str:
    """Append ``n_extra`` cx lines to ``qasm`` to inflate the gate count.

    The extras target ``q_data[0] -> a_syndrome[0]``, which both Steane
    fixtures already declare; this avoids touching register declarations.
    """
    extra = "\n".join("cx q_data[0], a_syndrome[0];" for _ in range(n_extra))
    return qasm + "\n" + extra


def _steane_with_padded_syndrome(n_extra: int) -> QECXFile:
    """Load Steane and pad ``syndrome_measurement.non_ft.qasm`` to the desired size."""
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)
    data = qf.to_dict()
    variant = data["operations"]["syndrome_measurement"]["variants"]["non_ft"]
    variant["qasm"] = _pad_qasm_with_gates(variant["qasm"], n_extra)
    return QECXFile(data=data)


def test_count_gates_steane_non_ft() -> None:
    # Pin the helper's empirical output for the shipped fixture so a
    # regex regression (e.g. accidentally counting ``qubit[N]`` declarations)
    # surfaces immediately. The cascade tier picker reads this value, so a
    # silent shift would cascade into incorrect tier selection.
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)
    qasm = qf.operations["syndrome_measurement"]["variants"]["non_ft"]["qasm"]

    assert viewer_module._count_gates(qasm) == 42


# Test-only thresholds, kept tiny to divorce the boundary check from the
# production defaults: this test pins the ``<=`` vs ``<`` semantics of the
# tier picker, not the chosen threshold values.
_BOUNDARY_CFG = ViewerConfig(
    circuit_mpl_max_per_variant=10,
    circuit_text_max_per_variant=100,
)


@pytest.mark.parametrize(
    "gate_count, expected_tier",
    [
        (1, "mpl"),             # well within mpl
        (10, "mpl"),            # at mpl threshold
        (11, "text"),           # +1 over mpl
        (100, "text"),          # at text threshold
        (101, "placeholder"),   # +1 over text
        (10_000, "placeholder"),  # well above
    ],
)
def test_pick_variant_tier_boundaries(gate_count: int, expected_tier: str) -> None:
    assert viewer_module._pick_variant_tier(gate_count, _BOUNDARY_CFG) == expected_tier


def test_html_variant_auto_mpl_for_small() -> None:
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)

    html = qf.view()._repr_html_()

    # Default figure_format is PNG; Steane's variants all sit well under
    # the per-variant mpl threshold so the cascade resolves to mpl.
    assert 'data:image/png;base64,' in html
    assert '<pre class="qecx-circuit-text"' not in html
    assert '<div class="qecx-circuit-placeholder"' not in html


def test_html_variant_auto_text_for_medium() -> None:
    # Pad the syndrome variant to land between the mpl and text thresholds;
    # the cascade should downgrade it to the text drawer.
    qf = _steane_with_padded_syndrome(n_extra=500)

    html = qf.view()._repr_html_()

    assert '<pre class="qecx-circuit-text"' in html


def test_html_variant_auto_placeholder_for_huge() -> None:
    # Pad the syndrome variant past the text threshold; the cascade should
    # emit the styled placeholder block instead of trying to draw it.
    qf = _steane_with_padded_syndrome(n_extra=3500)

    html = qf.view()._repr_html_()

    assert '<div class="qecx-circuit-placeholder"' in html


def test_html_variant_explicit_mpl_overrides_size() -> None:
    # ``circuit_mode="mpl"`` forces the mpl path even for huge variants.
    # Use a moderate over-threshold pad to keep the matplotlib draw cost
    # manageable in CI; the contract is "explicit beats cascade", not
    # "mpl scales to arbitrary size".
    qf = _steane_with_padded_syndrome(n_extra=400)
    padded_qasm = qf._data["operations"]["syndrome_measurement"]["variants"]["non_ft"]["qasm"]
    # Anchor the test against threshold drift: confirm the cascade *would*
    # downgrade this variant, so the mpl override is doing real work.
    assert viewer_module._pick_variant_tier(
        viewer_module._count_gates(padded_qasm), ViewerConfig()
    ) == "text"

    html = qf.view(circuit_mode="mpl")._repr_html_()

    assert '<pre class="qecx-circuit-text"' not in html
    assert '<div class="qecx-circuit-placeholder"' not in html
    assert 'data:image/png;base64,' in html


def test_html_variant_explicit_none_omits() -> None:
    # ``circuit_mode="none"`` suppresses circuit rendering across all tiers.
    # Steane carries no qubit_layout so the layout PNG cannot leak into the
    # PNG-presence check; the QASM source <details> block is unaffected.
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)

    html = qf.view(circuit_mode="none")._repr_html_()

    assert 'data:image/png;base64,' not in html
    assert '<pre class="qecx-circuit-text"' not in html
    assert '<div class="qecx-circuit-placeholder"' not in html
    # ``circuit_mode == "none"`` only suppresses the rendered-circuit
    # branch; the QASM source <details> block is a separate sibling.
    assert "QASM source" in html


# Render cascade (aggregate budget)


def test_repr_html_aggregate_mpl_under_budget() -> None:
    # Steane is small enough that both per-variant and aggregate budgets
    # comfortably accommodate every variant at the mpl tier. Steane
    # carries no qubit_layout, so a stray layout PNG cannot leak into
    # the PNG presence check.
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)
    viewer = qf.view()
    # Pre-assert the cascade resolves to mpl across the whole document
    # so the test pins behaviour, not a particular fixture gate count.
    assert viewer_module._pick_document_tier(
        viewer._aggregate_gate_count(), viewer.config,
    ) == "mpl"

    html = viewer._repr_html_()

    assert 'data:image/png;base64,' in html
    assert '<pre class="qecx-circuit-text"' not in html
    assert '<div class="qecx-circuit-placeholder"' not in html


def test_repr_html_aggregate_downgrade_to_text() -> None:
    # Tight document-wide budgets force every variant to the text tier
    # even though each individual variant fits the per-variant mpl
    # threshold. Pinning behaviour via overrides keeps the test robust
    # to fixture changes that shift the absolute gate count.
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)
    viewer = qf.view(
        circuit_mpl_total_budget=10,
        circuit_text_total_budget=10_000,
    )
    assert viewer_module._pick_document_tier(
        viewer._aggregate_gate_count(), viewer.config,
    ) == "text"

    html = viewer._repr_html_()

    assert '<pre class="qecx-circuit-text"' in html
    # Steane has no qubit_layout, so any PNG present would have to come
    # from a variant slipping past the cascade.
    assert 'data:image/png;base64,' not in html
    assert '<div class="qecx-circuit-placeholder"' not in html


def test_repr_html_aggregate_downgrade_to_placeholder() -> None:
    # Driving both budgets to zero collapses the cascade to placeholder
    # without needing a synthetic-padding fixture: every variant emits
    # the styled "circuit not rendered" block.
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)
    viewer = qf.view(
        circuit_mpl_total_budget=0,
        circuit_text_total_budget=0,
    )
    assert viewer_module._pick_document_tier(
        viewer._aggregate_gate_count(), viewer.config,
    ) == "placeholder"

    html = viewer._repr_html_()

    assert '<div class="qecx-circuit-placeholder"' in html
    assert 'data:image/png;base64,' not in html
    assert '<pre class="qecx-circuit-text"' not in html


def test_repr_html_explicit_mpl_bypasses_aggregate() -> None:
    # Explicit ``circuit_mode="mpl"`` must override the aggregate cap.
    # Driving the doc-tier helper to placeholder under the same budgets
    # confirms the cascade *would* downgrade if not for the override,
    # so the assertion below is doing real work.
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)
    placeholder_viewer = qf.view(
        circuit_mpl_total_budget=0,
        circuit_text_total_budget=0,
    )
    assert viewer_module._pick_document_tier(
        placeholder_viewer._aggregate_gate_count(), placeholder_viewer.config,
    ) == "placeholder"

    html = qf.view(
        circuit_mode="mpl",
        circuit_mpl_total_budget=0,
        circuit_text_total_budget=0,
    )._repr_html_()

    assert 'data:image/png;base64,' in html
    assert '<pre class="qecx-circuit-text"' not in html
    assert '<div class="qecx-circuit-placeholder"' not in html


def test_repr_html_stricter_of_per_variant_and_document() -> None:
    # Pad one outlier variant past the per-variant mpl threshold while
    # leaving the document-wide aggregate well under the mpl budget.
    # The stricter-of rule should keep the small variants on mpl while
    # downgrading only the outlier to text.
    qf = _steane_with_padded_syndrome(n_extra=400)
    viewer = qf.view(
        circuit_mpl_max_per_variant=300,
        circuit_text_max_per_variant=10_000,
        circuit_mpl_total_budget=10_000,
        circuit_text_total_budget=100_000,
    )
    # Pre-assert: the document fits comfortably in the mpl total budget,
    # so doc_tier=="mpl"; the outlier alone exceeds the per-variant mpl
    # threshold, so var_tier=="text". stricter_of(mpl, text) == text.
    assert viewer_module._pick_document_tier(
        viewer._aggregate_gate_count(), viewer.config,
    ) == "mpl"
    padded_qasm = qf._data["operations"]["syndrome_measurement"]["variants"]["non_ft"]["qasm"]
    assert viewer_module._pick_variant_tier(
        viewer_module._count_gates(padded_qasm), viewer.config,
    ) == "text"

    html = viewer._repr_html_()

    # Both tier outputs must coexist: the small variants render via the
    # mpl path, the padded outlier renders as text.
    assert '<pre class="qecx-circuit-text"' in html
    assert 'data:image/png;base64,' in html
    assert '<div class="qecx-circuit-placeholder"' not in html


# Variant-level reference rendering

# Resolution handle: the key drives reference lookup; the title it resolves to is
# read from the fixture at test time (see ``_ref_entry``). A title appearing in a
# variant render is evidence the citation key was resolved, not echoed verbatim.
_RESOLVED_KEY = "landahl_anderson_rice_2011"


def _ref_entry(qf: QECXFile, key: str) -> dict:
    """Return the raw properties.references entry for ``key`` (single source of truth)."""
    return next(r for r in qf.properties["references"] if r["key"] == key)


def _ecc_file_with_variant_references(keys: list[str]) -> QECXFile:
    """Color-code fixture with ``keys`` as the first EC-cycle variant's only references, the other variants citing none."""
    qf = load_qecx(VALID_DIR / "color_488_d5.qecx", validate=False)
    data = qf.to_dict()
    variants = data["error_correction_cycle"]["variants"]
    first = next(iter(variants))
    for variant in variants.values():
        variant.pop("references", None)
    variants[first]["references"] = list(keys)
    return QECXFile(data=data, source="in-memory")


def test_show_variant_renders_resolved_reference(
    capsys: pytest.CaptureFixture[str],
) -> None:
    qf = load_qecx(VALID_DIR / "color_488_d5.qecx", validate=False)
    resolved_title = _ref_entry(qf, _RESOLVED_KEY)["title"]

    qf.view(circuit_mode="none").show_variant(
        "syndrome_measurement", "parallel", draw_circuit=False,
    )
    out = capsys.readouterr().out

    assert resolved_title in out


def test_html_variant_renders_resolved_reference() -> None:
    qf = load_qecx(VALID_DIR / "color_488_d5.qecx", validate=False)
    resolved_title = _ref_entry(qf, _RESOLVED_KEY)["title"]
    variant = {"fault_tolerant": True, "references": [_RESOLVED_KEY]}

    html = qf.view(circuit_mode="none")._html_variant(
        "syndrome_measurement", "parallel", variant,
    )

    assert resolved_title in html


def test_html_ecc_section_renders_resolved_reference() -> None:
    qf = _ecc_file_with_variant_references([_RESOLVED_KEY])
    resolved_title = _ref_entry(qf, _RESOLVED_KEY)["title"]

    html = qf.view(circuit_mode="none")._html_ecc_section()

    assert resolved_title in html


def test_html_ecc_section_reference_uses_citation_style() -> None:
    qf = _ecc_file_with_variant_references([_LANDAHL_KEY])
    entry = _ref_entry(qf, _LANDAHL_KEY)

    html = qf.view(circuit_mode="none")._html_ecc_section()

    assert entry["authors"] in html
    assert f"({entry['year']})" in html


def test_html_ecc_section_unresolved_reference_falls_back_to_key() -> None:
    missing_key = "absent_from_registry_2099"
    qf = _ecc_file_with_variant_references([missing_key])
    resolved_title = _ref_entry(qf, _RESOLVED_KEY)["title"]

    html = qf.view(circuit_mode="none")._html_ecc_section()

    assert missing_key in html
    assert resolved_title not in html


# Reference citation rendering

# Resolution handles only: each key names a fixture entry whose verbatim fields
# (authors, year, doi, arxiv, url, title) are read at test time via ``_ref_entry``.
# The bracketed citation key is an implementation detail of the registry and is
# dropped from the rendered citation. bombin and landahl carry authors + year;
# the mqt_qecc tool entry carries only a url and title (no authors / year), so it
# drives both the url-link case and graceful degradation.
_BOMBIN_KEY = "bombin_martin_delgado_2006"
_LANDAHL_KEY = "landahl_anderson_rice_2011"
_TOOL_KEY = "mqt_qecc"


def _synthetic_variant(key: str) -> dict:
    """Minimal variant dict citing ``key``, accepted directly by ``_html_variant``."""
    return {"fault_tolerant": True, "references": [key]}


def test_html_variant_citation_style_drops_key() -> None:
    qf = load_qecx(VALID_DIR / "color_488_d5.qecx", validate=False)
    entry = _ref_entry(qf, _LANDAHL_KEY)

    html = qf.view(circuit_mode="none")._html_variant(
        "syndrome_measurement", "parallel", _synthetic_variant(_LANDAHL_KEY),
    )

    assert entry["authors"] in html
    assert f"({entry['year']})" in html
    assert entry["title"] in html
    assert f"[{_LANDAHL_KEY}]" not in html


@pytest.mark.parametrize(
    "key, field, href_prefix",
    [
        (_BOMBIN_KEY, "doi", "https://doi.org/"),
        (_LANDAHL_KEY, "arxiv", "https://arxiv.org/abs/"),
    ],
    ids=["doi", "arxiv"],
)
def test_html_variant_identifier_links(
    key: str, field: str, href_prefix: str,
) -> None:
    qf = load_qecx(VALID_DIR / "color_488_d5.qecx", validate=False)
    # ``href_prefix`` is the URL-construction contract; the identifier suffix is
    # read verbatim from the fixture entry.
    href = href_prefix + _ref_entry(qf, key)[field]

    html = qf.view(circuit_mode="none")._html_variant(
        "syndrome_measurement", "parallel", _synthetic_variant(key),
    )

    assert f'href="{href}"' in html


def test_html_variant_url_link_text_equals_href() -> None:
    qf = load_qecx(VALID_DIR / "color_488_d5.qecx", validate=False)
    url = _ref_entry(qf, _TOOL_KEY)["url"]

    html = qf.view(circuit_mode="none")._html_variant(
        "state_preparation", "mqt_optimal", _synthetic_variant(_TOOL_KEY),
    )

    # The link-text-equals-href equality is the contract; the value is from the fixture.
    assert f'<a href="{url}">{url}</a>' in html


def test_html_variant_graceful_degradation_for_partial_entry() -> None:
    qf = load_qecx(VALID_DIR / "color_488_d5.qecx", validate=False)
    entry = _ref_entry(qf, _TOOL_KEY)

    html = qf.view(circuit_mode="none")._html_variant(
        "state_preparation", "mqt_optimal", _synthetic_variant(_TOOL_KEY),
    )

    assert entry["title"] in html
    assert f"[{_TOOL_KEY}]" not in html
    # A missing year must not leave an empty ``()``.
    assert "()" not in html
    # A missing author field must not leave a citation that opens on a comma,
    # regardless of the wrapper element used to render it.
    assert re.search(r">\s*,", html) is None


def test_html_variant_references_collapsible_and_last() -> None:
    qf = load_qecx(VALID_DIR / "color_488_d5.qecx", validate=False)
    variant = qf.operations["syndrome_measurement"]["variants"]["parallel"]

    html = qf.view(circuit_mode="none")._html_variant(
        "syndrome_measurement", "parallel", variant,
    )

    refs_marker = "<summary>References</summary>"
    assert refs_marker in html
    assert html.index(refs_marker) > html.index("QASM source")


def test_html_ecc_section_references_collapsible_and_last() -> None:
    qf = _ecc_file_with_variant_references([_LANDAHL_KEY])

    html = qf.view(circuit_mode="none")._html_ecc_section()

    refs_marker = "<summary>References</summary>"
    assert refs_marker in html
    assert html.index(refs_marker) > html.index("Step 1")


@pytest.mark.slow
def test_repr_html_document_references_use_new_style() -> None:
    qf = load_qecx(VALID_DIR / "color_488_d5.qecx", validate=False)
    bombin = _ref_entry(qf, _BOMBIN_KEY)
    landahl = _ref_entry(qf, _LANDAHL_KEY)

    html = qf.view(circuit_mode="none")._repr_html_()

    assert bombin["authors"] in html
    assert f"({bombin['year']})" in html
    assert landahl["authors"] in html
    assert f"({landahl['year']})" in html
    assert f"[{_BOMBIN_KEY}]" not in html
    assert f"[{_LANDAHL_KEY}]" not in html


def test_show_variant_text_references_new_style_and_last(
    capsys: pytest.CaptureFixture[str],
) -> None:
    qf = load_qecx(VALID_DIR / "color_488_d5.qecx", validate=False)
    landahl = _ref_entry(qf, _LANDAHL_KEY)

    qf.view(circuit_mode="none").show_variant(
        "syndrome_measurement", "parallel", draw_circuit=False,
    )
    out = capsys.readouterr().out

    assert landahl["authors"] in out
    assert f"({landahl['year']})" in out
    assert f"[{_LANDAHL_KEY}]" not in out
    # Plain text must not leak HTML link markup.
    assert "<a " not in out
    # References move to the end: after the register listing.
    assert out.index(landahl["title"]) > out.index("Registers")


# Readout declarations


def _readouts_file(readouts: dict, locator: tuple, edit: Callable[[dict], None] | None = None) -> QECXFile:
    """The readouts fixture as a file, the located variant's body passed through ``edit`` first."""
    document = copy.deepcopy(readouts)
    if edit is not None:
        edit(readouts_variant(document, *locator))
    return QECXFile(data=document, source="in-memory")


def _variant_text(qf: QECXFile, locator: tuple) -> str:
    """The text view of the located variant."""
    kind, key, name = locator
    out = io.StringIO()
    qf.view(circuit_mode="none").show_variant(kind, name, outer_key=key, draw_circuit=False, file=out)
    return out.getvalue()


def _variant_html(qf: QECXFile, locator: tuple) -> str:
    """The HTML page's section for the located variant."""
    kind, _key, name = locator
    return qf.view(circuit_mode="none")._html_variant(kind, name, readouts_variant(qf.to_dict(), *locator))


def _drop_field(field_name: str) -> Callable[[dict], None]:
    """Return an edit removing the variant's ``field_name``."""
    def edit(variant: dict) -> None:
        del variant[field_name]
    return edit


def _drop_entry_key(field_name: str, key: str) -> Callable[[dict], None]:
    """Return an edit removing ``key`` from every entry of the variant's ``field_name``."""
    def edit(variant: dict) -> None:
        for entry in variant[field_name]:
            entry.pop(key, None)
    return edit


def _set_entry_key(field_name: str, key: str, value: object) -> Callable[[dict], None]:
    """Return an edit giving every entry of the variant's ``field_name`` the key ``key``: ``value``."""
    def edit(variant: dict) -> None:
        for entry in variant[field_name]:
            entry[key] = copy.deepcopy(value)
    return edit


_VIEWS = [pytest.param(_variant_text, id="text"), pytest.param(_variant_html, id="html")]

# Variants of valid/color_code_666_d3_check_readouts.qecx, by (kind, key, name).
_TELEPORTED_S = ("logical_gates", "s", "teleported")
_PREPARATION = ("state_preparation", "0", "reset_and_project")
_PROJECTION_RESET = ("reset", "0", "reset_and_project")
_Z_WITH_CHECKS = ("logical_measurement", "Z", "bare_ancilla_with_z_checks")
_NO_READOUT = ("data_measurement", "Z", "direct_no_readout")

# One-key edits whose effect the views must show: removals of what the
# teleported s and the bare-ancilla logical measurement declare (their c_gate
# and c_z_checks entries carry block_index), and additions of keys no real
# entry carries.
_READOUT_EDITS = [
    pytest.param(_TELEPORTED_S, _drop_field("transversal_readout_cregs"), id="transversal_field"),
    pytest.param(_TELEPORTED_S, _drop_entry_key("transversal_readout_cregs", "block_index"),
                 id="transversal_block_index"),
    pytest.param(_TELEPORTED_S, _set_entry_key("transversal_readout_cregs", "indices", [0, 1, 2]),
                 id="transversal_indices"),
    pytest.param(_TELEPORTED_S, _set_entry_key("transversal_readout_cregs", "qubits", list(range(7))),
                 id="transversal_qubits"),
    pytest.param(_Z_WITH_CHECKS, _drop_entry_key("syndrome_cregs", "block_index"), id="syndrome_block_index"),
]

# Entries whose frame the views must show as stored: the projection reset's
# c_synd carries "exit"; the preparation's c_synd and the teleported s's c_gate
# carry none, so the case gives them their kind's default.
_FRAME_CASES = [
    pytest.param(_PROJECTION_RESET, "syndrome_cregs", "exit", id="syndrome_frame_stored"),
    pytest.param(_PREPARATION, "syndrome_cregs", "exit", id="syndrome_frame_default"),
    pytest.param(_TELEPORTED_S, "transversal_readout_cregs", "entry", id="transversal_frame_default"),
]


@pytest.mark.parametrize(("locator", "edit"), _READOUT_EDITS)
@pytest.mark.parametrize("render", _VIEWS)
def test_views_show_readout_declarations_as_stored(
        readouts_qecx_dict: dict, render: Callable[[QECXFile, tuple], str],
        locator: tuple, edit: Callable[[dict], None]) -> None:
    """Both views show ``transversal_readout_cregs`` and the ``block_index``, ``indices`` and ``qubits`` of its entries.

    They also show a syndrome entry's ``block_index``. The variants are
    those of ``valid/color_code_666_d3_check_readouts.qecx``; each case
    removes a part the variant declares or adds a key no real entry carries
    (``indices`` and ``qubits`` on the teleported ``s``).
    The view changes with the edit, so that part is rendered; the layout is
    the view's own.
    """
    shown = render(_readouts_file(readouts_qecx_dict, locator), locator)
    edited = render(_readouts_file(readouts_qecx_dict, locator, edit), locator)
    assert edited != shown


@pytest.mark.parametrize(("locator", "field_name", "value"), _FRAME_CASES)
@pytest.mark.parametrize("render", _VIEWS)
def test_views_show_a_stored_frame_and_no_default(
        readouts_qecx_dict: dict, render: Callable[[QECXFile, tuple], str],
        locator: tuple, field_name: str, value: str) -> None:
    """Both views show a readout entry's stored ``frame`` value, and no frame for an entry without one.

    The view of the variant with ``frame`` set to ``value`` on its entries
    holds more occurrences of ``value`` than the view without the key. A view
    omitting the stored frame leaves the counts equal, and so does one filling
    in the kind's default for an entry without ``frame``, since ``value`` is
    that default where the kind has one.
    """
    framed = render(_readouts_file(readouts_qecx_dict, locator, _set_entry_key(field_name, "frame", value)), locator)
    unframed = render(_readouts_file(readouts_qecx_dict, locator, _drop_entry_key(field_name, "frame")), locator)
    assert framed.count(value) > unframed.count(value)


@pytest.mark.parametrize("render", _VIEWS)
def test_views_show_an_empty_readout_field_as_stored(
        readouts_qecx_dict: dict, render: Callable[[QECXFile, tuple], str]) -> None:
    """Both views show an empty ``transversal_readout_cregs`` as stored, distinct from an absent field.

    The data measurement ``direct_no_readout`` of
    ``valid/color_code_666_d3_check_readouts.qecx`` stores the field as
    ``[]``, declaring no readout, where an absent field implies the data
    measurement's readout. A view rendering an empty field as if it were
    absent shows the two alike.
    """
    shown = render(_readouts_file(readouts_qecx_dict, _NO_READOUT), _NO_READOUT)
    absent = render(
        _readouts_file(readouts_qecx_dict, _NO_READOUT, _drop_field("transversal_readout_cregs")), _NO_READOUT)
    assert shown != absent
