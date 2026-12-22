"""
conftest.py

Shared fixtures and path constants for the qecx test suite.
"""
from __future__ import annotations

import copy
import json
import zipfile
from collections.abc import Iterator, Mapping
from importlib.resources import files as _resource_files
from pathlib import Path
from typing import Any, Callable, NamedTuple

import numpy as np
import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from qecx import QECXDocument, ValidationError, examples, validate_qecx
from qecx.model import (
    CSSCodeData,
    DecoderEntry,
    DecoderTag,
    DynamicRegisterDecl,
    ECCycleStep,
    ECCycleVariant,
    InheritedRegisterDecl,
    LogicalGateVariant,
    Operand,
    PauliProductOperator,
    Reference,
    RegisterPurpose,
    RegisterScope,
    RegisterTemplateEntry,
    StatePreparationVariant,
    SyndromeCregDecl,
    SyndromeMeasurementVariant,
    SyndromeSource,
)
from qecx.validation import features
from qecx.validation.features import FormatFeature, iter_variant_dicts

# Sibling tests import CURRENT_QECX_VERSION from here as well.
from qecx import CURRENT_QECX_VERSION


# Fixture directories. Tests that need "all valid fixtures" use
# ``valid_fixture_paths`` below; tests that need a specific file construct the
# path explicitly from ``VALID_DIR``, ``BROKEN_DIR`` or ``TRIVIAL_DIR``.
FIXTURES_DIR = Path(__file__).parent / "fixtures"
# ``steane_7_1_3.qecx``, ``steane_7_1_3_stabilizer.qecx``, ``color_488_d5.qecx``
# and ``color_488_d7.qecx`` under valid/ are byte copies of the shipped example
# files of the same names as of their addition here. They are test fixtures in
# their own right, so the shipped examples can change without changing them.
VALID_DIR = FIXTURES_DIR / "valid"
BROKEN_DIR = FIXTURES_DIR / "broken"
TRIVIAL_DIR = FIXTURES_DIR / "trivial"

# Subsystem fixtures with non-empty syndrome_cregs (Bacon-Shor).
DERIVED_DIR = FIXTURES_DIR / "derived"

# The steane_7_1_3 fixture as an archive placing every circuit in its own
# member, for tests that compare it with the plain-JSON fixture.
STEANE_ARCHIVE = VALID_DIR / "steane_7_1_3_archive.qecx"


# Collect the valid-fixture list at import time. Keeping it module-level
# means pytest can render human-readable ids for each parametrised case
# (see ``fixture_id``) rather than opaque integer indices. The real-code set is
# the example files, read through ``qecx.examples`` so the suite checks the
# copies the installed package ships, plus the fixtures under valid/.
VALID_FIXTURE_FILES = sorted(
    [*map(examples.path, examples.names()), *VALID_DIR.glob("*.qecx")]
)


def fixture_id(path: Path) -> str:
    """The test id of a document file: its directory and file name.

    The directory keeps a shipped example and its fixture copy under valid/
    apart, since both carry the same file name.

    Args:
        path (Path): The document file.

    Returns:
        str: ``"<directory name>/<file name>"``.
    """
    return f"{path.parent.name}/{path.name}"


# The "clean" set is every shipped fixture that must validate without error:
# the real-code valid fixtures plus the trivial surface-coverage set.
_CLEAN_FIXTURE_FILES = sorted(
    [*VALID_FIXTURE_FILES, *TRIVIAL_DIR.glob("*.qecx")]
)


@pytest.fixture(params=VALID_FIXTURE_FILES, ids=fixture_id)
def valid_fixture_paths(request: pytest.FixtureRequest) -> Path:
    """Parametrise over every real-code document: the example files plus ``fixtures/valid/``.

    Yields:
        Path: One path per valid fixture. Tests using this fixture run
        once per file.
    """
    return request.param


@pytest.fixture(params=_CLEAN_FIXTURE_FILES, ids=fixture_id)
def clean_fixture_paths(request: pytest.FixtureRequest) -> Path:
    """Parametrise over every shipped fixture that must validate cleanly:
    the real-code set (the example files plus ``fixtures/valid/``) plus the
    ``fixtures/trivial/`` surface-coverage set.

    Yields:
        Path: One path per clean fixture.
    """
    return request.param


@pytest.fixture(scope="module")
def steane_qecx_dict() -> dict:
    """Module-scoped parsed dict from ``steane_7_1_3.qecx``."""
    # Module scope amortises the JSON parse; mutating consumers must
    # deep-copy first (see ``mutate_and_validate``).
    with (VALID_DIR / "steane_7_1_3.qecx").open("r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def steane_stabilizer_qecx_dict() -> dict:
    """Module-scoped parsed dict from ``steane_7_1_3_stabilizer.qecx``."""
    # Module scope amortises the JSON parse; mutating consumers must
    # deep-copy first (see ``mutate_and_validate``).
    with (VALID_DIR / "steane_7_1_3_stabilizer.qecx").open("r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def css_qecx_dict() -> dict:
    """Module-scoped parsed dict from the trivial k=2 ``css.qecx``."""
    # The trivial [[2,2,1]] CSS code is the only k>=2 base in this suite, so
    # operand-wildcard mutations that need a multi-logical-qubit block use it.
    # Module scope amortises the JSON parse; mutating consumers must
    # deep-copy first (see ``mutate_and_validate``).
    with (TRIVIAL_DIR / "css.qecx").open("r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def color_code_qecx_dict() -> dict:
    """Module-scoped parsed dict from ``color_488_d5.qecx``."""
    # Layout-rule mutation tests use this base because Steane carries no
    # qubit_layout, while the color code has a complete one (cell_complex,
    # embedding, qubit_placement on both vertex and face cells).
    with (VALID_DIR / "color_488_d5.qecx").open("r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def subsystem_css_qecx_dict() -> dict:
    """Module-scoped parsed dict from the trivial ``subsystem_css.qecx``."""
    # This trivial fixture carries the only coordinate placement and a cell
    # complex with all three cell kinds, so it drives the placement-count and
    # cell-requires-cell_complex mutation tests. Module scope amortises the
    # JSON parse; mutating consumers must deep-copy first (see
    # ``mutate_and_validate``).
    with (TRIVIAL_DIR / "subsystem_css.qecx").open("r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def bacon_shor_subsystem_css_qecx_dict() -> dict:
    """Module-scoped parsed dict from ``bacon_shor_9_1_3_subsystem_css.qecx``."""
    # Module scope amortises the JSON parse; mutating consumers must
    # deep-copy first (see ``mutate_and_validate``).
    with (DERIVED_DIR / "bacon_shor_9_1_3_subsystem_css.qecx").open(
            "r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def bacon_shor_subsystem_stabilizer_qecx_dict() -> dict:
    """Module-scoped parsed dict from ``bacon_shor_9_1_3_subsystem_stabilizer.qecx``."""
    # Module scope amortises the JSON parse; mutating consumers must
    # deep-copy first (see ``mutate_and_validate``).
    with (DERIVED_DIR / "bacon_shor_9_1_3_subsystem_stabilizer.qecx").open(
            "r", encoding="utf-8") as f:
        return json.load(f)


def load_schema(version: str = CURRENT_QECX_VERSION) -> dict:
    """Load the bundled schema of a format version.

    Args:
        version (str): The ``"<major>.<minor>"`` format version; the current
            one by default.

    Returns:
        dict: The parsed JSON Schema.
    """
    schema_path = _resource_files("qecx").joinpath(
        f"validation/schema/qecx_v{version}.schema.json"
    )
    return json.loads(schema_path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Closed copies of the bundled schemas.
#
# The bundled schemas are open: their objects carry
# ``additionalProperties: true`` so a reader accepts fields a later format
# version adds. A closed copy rejects every key its version does not define,
# so a document validated against it shows whether it uses a field newer
# than the version it declares.
# ---------------------------------------------------------------------------

# Keywords whose value maps names to subschemas.
_SCHEMA_MAP_KEYWORDS = frozenset({"$defs", "properties", "patternProperties", "dependentSchemas"})
# Keywords whose value is a list of subschemas.
_SCHEMA_LIST_KEYWORDS = frozenset({"allOf", "anyOf", "oneOf", "prefixItems"})
# Keywords whose value is a single subschema.
_SCHEMA_KEYWORDS = frozenset({
    "additionalProperties", "contains", "else", "if", "items", "not", "propertyNames", "then",
    "unevaluatedItems", "unevaluatedProperties"})


def closed_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """A copy of a bundled schema that rejects every object key the schema does not define.

    An object a schema extends through ``allOf`` (a base, such as the fields
    every operation variant shares) stays open itself, so the keys the
    extending schema declares beside it still count; each schema extending it
    is closed instead, and a use of the base on its own is wrapped in a
    closed ``allOf``. Every other object marked ``additionalProperties: true``
    is closed. Every other object is kept as it is: one that leaves
    ``additionalProperties`` unset, such as a free-form parameter map, or that
    already bounds it. The input is not modified.

    Args:
        schema (dict[str, Any]): A parsed JSON Schema (Draft 2020-12) whose
            ``allOf`` bases are referenced as ``#/$defs/<name>``.

    Returns:
        dict[str, Any]: The closed copy.
    """
    bases = frozenset(
        member["$ref"] for node in _subschemas(schema) for member in node.get("allOf", ())
        if isinstance(member, dict) and isinstance(member.get("$ref"), str))
    return _close(schema, bases, is_base=False)


def _subschemas(schema: Any) -> Iterator[dict[str, Any]]:
    """Every object subschema of ``schema``, ``schema`` included."""
    if not isinstance(schema, dict):
        return
    yield schema
    for key, value in schema.items():
        if key in _SCHEMA_MAP_KEYWORDS:
            for subschema in value.values():
                yield from _subschemas(subschema)
        elif key in _SCHEMA_LIST_KEYWORDS:
            for subschema in value:
                yield from _subschemas(subschema)
        elif key in _SCHEMA_KEYWORDS:
            yield from _subschemas(value)


def _close_use(schema: Any, bases: frozenset[str]) -> Any:
    """Close a subschema that applies on its own, wrapping a whole use of a base."""
    if isinstance(schema, dict) and schema.get("$ref") in bases:
        return {"allOf": [copy.deepcopy(schema)], "unevaluatedProperties": False}
    return _close(schema, bases, is_base=False)


def _close(schema: Any, bases: frozenset[str], *, is_base: bool) -> Any:
    """Closed copy of ``schema``; ``is_base`` marks a base, which only loses ``additionalProperties: true``."""
    if not isinstance(schema, dict):
        return schema
    closed: dict[str, Any] = {}
    for key, value in schema.items():
        if key == "$defs":
            closed[key] = {
                name: _close(subschema, bases, is_base=f"#/$defs/{name}" in bases)
                for name, subschema in value.items()}
        elif key in _SCHEMA_MAP_KEYWORDS:
            closed[key] = {name: _close_use(subschema, bases) for name, subschema in value.items()}
        elif key == "allOf":
            # A base referenced here is composed, not used whole: the reference stays.
            closed[key] = [_close(subschema, bases, is_base=False) for subschema in value]
        elif key in _SCHEMA_LIST_KEYWORDS:
            closed[key] = [_close_use(subschema, bases) for subschema in value]
        elif key in _SCHEMA_KEYWORDS:
            closed[key] = _close_use(value, bases)
        else:
            # Any other keyword holds data or annotations, not subschemas.
            closed[key] = copy.deepcopy(value)
    if closed.get("additionalProperties") is True:
        # A kept ``additionalProperties: true`` would mark every key evaluated,
        # so a base drops it too; only the closing keyword is withheld.
        del closed["additionalProperties"]
        if not is_base:
            closed["unevaluatedProperties"] = False
    if any(isinstance(member, dict) and member.get("$ref") in bases for member in schema.get("allOf", ())):
        closed["unevaluatedProperties"] = False
    return closed


# ---------------------------------------------------------------------------
# Test-only format features.
#
# Tests of the code that reads the feature table install two features of
# their own through ``sample_format_features``, independent of the bundled table.
# ---------------------------------------------------------------------------


def _declares_transversal_readouts(document: Mapping[str, Any]) -> bool:
    """Whether an operation variant of a serialised document carries a ``transversal_readout_cregs`` list.

    Args:
        document (Mapping[str, Any]): A serialised document, given as its JSON object.

    Returns:
        bool: ``True`` when some operation variant holds the field as a list.
    """
    return any(isinstance(variant.get("transversal_readout_cregs"), list) for variant in iter_variant_dicts(document))


def _has_qubit_layout(document: Mapping[str, Any]) -> bool:
    """Whether a serialised document carries a ``qubit_layout`` object.

    Args:
        document (Mapping[str, Any]): A serialised document, given as its JSON object.

    Returns:
        bool: ``True`` when the top-level ``qubit_layout`` is an object.
    """
    return isinstance(document.get("qubit_layout"), dict)


class SampleFormatFeatures(NamedTuple):
    """The two test-only format features ``sample_format_features`` installs, in table order.

    Attributes:
        must_understand: A must-understand feature, used by a document whose
            operation variants declare transversal readouts.
        optional: A feature that readers need not understand, used by a
            document with a qubit layout.
    """
    must_understand: FormatFeature
    optional: FormatFeature


def feature_version(feature: FormatFeature) -> str:
    """The format version that introduced a feature, as the ``"major.minor"`` string a document declares.

    Args:
        feature (FormatFeature): The feature.

    Returns:
        str: The version string, such as ``"0.2"``.
    """
    major, minor = feature.since
    return f"{major}.{minor}"


@pytest.fixture
def sample_format_features(monkeypatch: pytest.MonkeyPatch) -> SampleFormatFeatures:
    """Install two test-only features, both introduced in format version 0.2, as the feature table.

    The must-understand feature is a ``transversal_readout_cregs`` list on
    an operation variant, tested through ``iter_variant_dicts``; the other
    is a top-level ``qubit_layout``. The typed model keeps both and
    ``to_dict`` writes them, so a document read and written again uses the
    same features. ``valid/color_488_d5.qecx`` uses both,
    ``trivial/subsystem_css.qecx`` only the qubit layout, and
    ``valid/steane_7_1_3.qecx`` neither. The table is restored after the test.

    Args:
        monkeypatch (pytest.MonkeyPatch): Replaces the module's feature table for one test.

    Returns:
        SampleFormatFeatures: The installed features.
    """
    sample = SampleFormatFeatures(
        must_understand=FormatFeature(
            name="transversal_readouts", since=(0, 2), must_understand=True,
            used_in=_declares_transversal_readouts),
        optional=FormatFeature(
            name="qubit_layout", since=(0, 2), must_understand=False, used_in=_has_qubit_layout),
    )
    monkeypatch.setattr(features, "FORMAT_FEATURES", tuple(sample))
    return sample


def listing_required_features(source: Path, directory: Path, required: object) -> Path:
    """A copy of a document file in ``directory``, in the same envelope, listing ``required`` as its ``required_features``.

    Args:
        source (Path): The document file, inline JSON or an archive.
        directory (Path): The directory the copy is written to, under the
            name of ``source``.
        required (object): The value of the copy's top-level
            ``required_features`` field.

    Returns:
        Path: The written copy.
    """
    target = directory / source.name
    if not zipfile.is_zipfile(source):
        content = json.loads(source.read_text(encoding="utf-8"))
        content["required_features"] = required
        target.write_text(json.dumps(content), encoding="utf-8")
        return target
    with zipfile.ZipFile(source) as original, zipfile.ZipFile(target, "w") as written:
        for name in original.namelist():
            member = original.read(name)
            if name == "manifest.json":
                content = json.loads(member)
                content["required_features"] = required
                member = (json.dumps(content, indent=2) + "\n").encode("utf-8")
            written.writestr(name, member)
    return target


def mutate_and_validate(
        base_dict: dict,
        mutation_fn: Callable[[dict], None]) -> list[ValidationError]:
    """Deep-copy ``base_dict``, apply ``mutation_fn`` in place, validate in memory."""
    mutated = copy.deepcopy(base_dict)
    mutation_fn(mutated)
    return validate_qecx(mutated)


def triples(
        findings: list[ValidationError]) -> list[tuple[str, str, str]]:
    """Project ``findings`` to ``(rule_id, path, severity)`` tuples for exact-equality assertions."""
    return [(f.rule_id, f.path, f.severity) for f in findings]


# ---------------------------------------------------------------------------
# Document-level builders for the QECXDocument authoring surface.
#
# The doc-level tests (tests/test_document.py) sit above tests/model/,
# so they cannot draw on the model-suite conftest. These builders return a
# document anchored on the trivial [[2, 2, 1]] identity CSS code and physically
# coherent variants whose circuit shapes are cited from
# tests/fixtures/trivial/css.qecx.
# ---------------------------------------------------------------------------


def build_trivial_css_code() -> CSSCodeData:
    """Return the trivial ``[[2, 2, 1]]`` identity CSS code (cites fixtures/trivial/css.qecx)."""
    return CSSCodeData(
        n=2, k=2, d=1,
        H_X=np.zeros((0, 2), dtype=np.uint8),
        H_Z=np.zeros((0, 2), dtype=np.uint8),
        logical_operators_X=(PauliProductOperator.from_big_endian("XI"),
                             PauliProductOperator.from_big_endian("IX")),
        logical_operators_Z=(PauliProductOperator.from_big_endian("ZI"),
                             PauliProductOperator.from_big_endian("IZ")),
    )


def build_document(*, code_name: str = "trivial_2_2_1") -> QECXDocument:
    """Return a document anchored on the trivial ``[[2, 2, 1]]`` CSS code."""
    return QECXDocument(build_trivial_css_code(), code_name=code_name)


def data_register_decl(doc: QECXDocument, *, block_index: int | None = None) -> InheritedRegisterDecl:
    """Block-scoped inherited declaration targeting the document's auto-seeded data register.

    ``block_index`` is left unset by default, matching the single-block
    operations; a caller building a multi-block operation passes the block the
    register belongs to.
    """
    return InheritedRegisterDecl(
        scope=RegisterScope.BLOCK, target=doc.data_qreg, block_index=block_index)


def _data_qreg(doc: QECXDocument) -> QuantumRegister:
    """A quantum register matching the auto-seeded data register's name and width."""
    data = doc.data_qreg
    return QuantumRegister(data.size, data.name)


def make_state_preparation_variant(
        doc: QECXDocument, *, name: str = "prep",
        state: str = "00") -> StatePreparationVariant:
    """State-preparation variant resetting every data qubit (cites css.qecx's ``00`` prep)."""
    qreg = _data_qreg(doc)
    circuit = QuantumCircuit(qreg)
    for i in range(qreg.size):
        circuit.reset(i)
    return StatePreparationVariant(
        name=name, circuit=circuit, registers={qreg: data_register_decl(doc)},
        fault_tolerant=False, state=state)


def make_syndrome_measurement_variant(
        doc: QECXDocument, *, name: str = "empty") -> SyndromeMeasurementVariant:
    """Trivial syndrome-measurement variant writing no syndrome bits (cites css.qecx's ``empty`` round)."""
    qreg = _data_qreg(doc)
    circuit = QuantumCircuit(qreg)
    for i in range(qreg.size):
        circuit.id(i)
    return SyndromeMeasurementVariant(
        name=name, circuit=circuit, registers={qreg: data_register_decl(doc)},
        fault_tolerant=False, syndrome_cregs=())


def make_logical_h_variant(
        doc: QECXDocument, *, name: str = "plain",
        block: int = 0) -> LogicalGateVariant:
    """Logical-H variant on logical qubit 0 of one block (cites css.qecx's ``h`` gate)."""
    qreg = _data_qreg(doc)
    circuit = QuantumCircuit(qreg)
    circuit.h(0)
    decl = InheritedRegisterDecl(
        scope=RegisterScope.BLOCK, target=doc.data_qreg, block_index=block)
    return LogicalGateVariant(
        name=name, circuit=circuit, registers={qreg: decl},
        fault_tolerant=False, gate="h",
        operands=(Operand(block=block, logical_qubit=0),))


def ancilla_register_entry(
        *, name: str = "synd", size: int = 1,
        purpose: RegisterPurpose = RegisterPurpose.SYNDROME) -> RegisterTemplateEntry:
    """A syndrome ancilla register-template entry (cites css.qecx's ``synd`` ancilla)."""
    return RegisterTemplateEntry(name, size, purpose)


def assert_engine_flags(
        base_dict: dict, mutation_fn: Callable[[dict], None], rule_id: str) -> None:
    """Assert the dict rule engine emits ``rule_id`` for the mutated document."""
    engine_rule_ids = {t[0] for t in triples(mutate_and_validate(base_dict, mutation_fn))}
    assert rule_id in engine_rule_ids


# ---------------------------------------------------------------------------
# Referrer-chain builders for the edit-engine (replace / remove cascade) tests.
#
# The chain sits on the [[4, 2, 2]] CSS code rather than the trivial [[2, 2, 1]]
# code: the trivial code has zero stabilizers, so it cannot carry a
# count-consistent syndrome classical register, and a decoder override must cite
# one to reference a syndrome-measurement variant. The X-stabilizer extraction
# circuit measures the code's X check on one bare ancilla (Linke 2017 Fig. 2).
# One dependency chain runs through the document: the ancilla template
# entry -> a syndrome-measurement variant inheriting it -> an EC-cycle step
# running that variant -> a decoder override citing that variant and its syndrome
# register, plus a citation the variant carries.
# ---------------------------------------------------------------------------


class ReferrerChain(NamedTuple):
    """Handles into a document whose referrers form a single dependency chain.

    Attributes:
        document: The assembled document.
        ancilla: The registered ancilla template entry the syndrome
            variant inherits.
        syndrome_variant: The registered syndrome-measurement variant.
        syndrome_creg: The variant's syndrome classical register.
        cycle: The EC-cycle variant whose step runs the syndrome
            variant, or ``None`` when omitted.
        decoder: The decoder whose override cites the syndrome variant,
            or ``None`` when omitted.
        reference: The bibliography entry the syndrome variant cites, or
            ``None`` when omitted.
    """
    document: QECXDocument
    ancilla: RegisterTemplateEntry
    syndrome_variant: SyndromeMeasurementVariant
    syndrome_creg: ClassicalRegister
    cycle: ECCycleVariant | None
    decoder: DecoderEntry | None
    reference: Reference | None


def build_referrer_chain_css_code() -> CSSCodeData:
    """The [[4, 2, 2]] CSS code carrying one X- and one Z-stabilizer (cites Knill 2004, see ``chain_reference``)."""
    return CSSCodeData(
        n=4, k=2, d=2,
        H_X=np.array([[1, 1, 1, 1]], dtype=np.uint8),
        H_Z=np.array([[1, 1, 1, 1]], dtype=np.uint8),
        logical_operators_X=(PauliProductOperator.from_big_endian("XXII"),
                             PauliProductOperator.from_big_endian("XIXI")),
        logical_operators_Z=(PauliProductOperator.from_big_endian("ZIZI"),
                             PauliProductOperator.from_big_endian("ZZII")),
    )


def chain_reference() -> Reference:
    """The [[4, 2, 2]] code-defining bibliography entry (cites Knill 2004, arXiv quant-ph/0402171)."""
    return Reference(
        key="knill_2004",
        title="Fault-Tolerant Postselected Quantum Computation: Schemes",
        arxiv="quant-ph/0402171")


def make_chain_syndrome_variant(
        doc: QECXDocument, ancilla: RegisterTemplateEntry, *,
        name: str = "bare_ancilla",
        description: str | None = None,
        reference: Reference | None = None
) -> tuple[SyndromeMeasurementVariant, ClassicalRegister]:
    """X-stabilizer syndrome-extraction variant inheriting ``ancilla`` (cites Linke 2017 Fig. 2).

    Returns the variant together with the syndrome classical register it
    writes, so a decoder override can cite that register. ``description``
    sets the non-key ``description`` field, so a replacement can be made
    value-distinct from the variant it replaces.
    """
    qreg = _data_qreg(doc)
    a_syndrome = QuantumRegister(ancilla.size, ancilla.name)
    creg = ClassicalRegister(1, "c_x_syndrome")
    circuit = QuantumCircuit(qreg, a_syndrome, creg)
    circuit.reset(a_syndrome[0])
    circuit.h(a_syndrome[0])
    for i in range(qreg.size):
        circuit.cx(a_syndrome[0], qreg[i])
    circuit.h(a_syndrome[0])
    circuit.measure(a_syndrome[0], creg[0])
    registers = {
        qreg: InheritedRegisterDecl(
            scope=RegisterScope.BLOCK, target=doc.data_qreg),
        a_syndrome: InheritedRegisterDecl(
            scope=RegisterScope.BLOCK, target=ancilla),
        creg: DynamicRegisterDecl(scope=RegisterScope.OUTPUT, size=creg.size),
    }
    variant = SyndromeMeasurementVariant(
        name=name, circuit=circuit, registers=registers, fault_tolerant=False,
        description=description,
        syndrome_cregs=(SyndromeCregDecl(name=creg.name, source=SyndromeSource.H_X),),
        references=() if reference is None else (reference,))
    return variant, creg


def build_chain_document_with_ancilla() -> tuple[QECXDocument, RegisterTemplateEntry]:
    """A [[4, 2, 2]] document with the syndrome ancilla template entry registered."""
    doc = QECXDocument(build_referrer_chain_css_code(), code_name="css_4_2_2")
    ancilla = RegisterTemplateEntry("ancilla", 1, RegisterPurpose.SYNDROME)
    doc.add_ancilla_register_template(ancilla)
    return doc, ancilla


def build_referrer_chain(
        *, with_cycle: bool = True, with_decoder: bool = True,
        with_reference: bool = True) -> ReferrerChain:
    """Assemble the ancilla -> syndrome variant -> cycle step -> decoder override chain.

    Each stage is optional so a removal test can isolate a single
    referrer of the syndrome variant.
    """
    doc, ancilla = build_chain_document_with_ancilla()
    reference = chain_reference() if with_reference else None
    variant, creg = make_chain_syndrome_variant(doc, ancilla, reference=reference)
    doc.add_operation(variant)
    cycle = None
    if with_cycle:
        cycle = ECCycleVariant(
            name="standard", steps=(ECCycleStep(measurement=variant),),
            fault_tolerant=False)
        doc.add_error_correction_cycle_variant(cycle)
    decoder = None
    if with_decoder:
        decoder = DecoderEntry(
            slug="pymatching",
            tags=(DecoderTag(name="x_detectors", overrides={variant: {creg: [0]}}),))
        doc.add_decoder(decoder)
    return ReferrerChain(
        document=doc, ancilla=ancilla, syndrome_variant=variant,
        syndrome_creg=creg, cycle=cycle, decoder=decoder, reference=reference)


# The directory of the document declaring check readouts on every operation
# kind.
READOUTS_DIR = VALID_DIR


@pytest.fixture(scope="module")
def readouts_qecx_dict() -> dict:
    """Module-scoped parsed dict from ``valid/color_code_666_d3_check_readouts.qecx``."""
    # Module scope amortises the JSON parse; mutating consumers must
    # deep-copy first.
    with (READOUTS_DIR / "color_code_666_d3_check_readouts.qecx").open("r", encoding="utf-8") as f:
        return json.load(f)


def readouts_variant(document: dict, kind: str, key: str | None, name: str) -> dict:
    """The body of variant ``name`` of operation ``kind`` under ``key`` in a parsed readouts document.

    ``key`` is the state, basis, gate or observable the variant is grouped
    under (the first group for a gate or an observable), ``None`` for the
    syndrome measurement.
    """
    section = document["operations"][kind]
    if key is None:
        return section["variants"][name]
    group = section[key][0] if kind in ("logical_gates", "logical_measurement") else section[key]
    return group["variants"][name]
