"""
_parse.py

Reconstruction of a resolved QECX document dict into typed model objects.

Each stage takes one section of a resolved document dict and returns the
frozen model objects the section declares, with every stored reference
resolved to the object it names: register declarations to template entries,
cycle steps and decoder overrides to syndrome-measurement variants, citation
keys to bibliography entries, placements to template entries. Outside the
decoder-config section, whose keys are all meaningful, keys outside the
format's vocabulary are ignored. A section the typed model cannot represent
raises ``AttributeError``, ``KeyError``, ``TypeError``, ``ValueError``, or a
runtime type-check violation; the reader that drives these stages maps those
onto its own error surface.

Contents
--------
- _ParsedVariant: One reconstructed operation variant with its registration context.
- _code_data_from_dict: Return the code-data object a code section declares.
- _register_template_from_dict: Return the register template a register-template
  section declares.
- _register_decl_from_dict: Return the declaration one variant register entry makes.
- _syndrome_creg_from_dict: Return the declaration one syndrome-register entry makes.
- _transversal_readout_creg_from_dict: Return the declaration one transversal-readout
  entry makes.
- _operation_variants: Return the variants an operations section declares.
- _ec_cycle_variants: Return the cycle variants an error-correction-cycle section declares.
- _decoder_entries: Return the decoder declarations a decoder-config section declares.
- _qubit_layout_from_dict: Return the layout a qubit-layout section declares.
- _references_from_dict: Return the bibliography a properties section declares.
- _properties_from_dict: Return the provenance metadata a properties section declares.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, fields as dataclass_fields
from typing import Any

import numpy as np
from numpy.typing import NDArray
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, qasm3
from qiskit.qasm3 import QASM3Error

from .._vocabulary import RESERVED_DATA_QREG_KEY
from ..model import (
    AsymmetricDistance,
    CellComplex,
    CellPlacement,
    CheckFrame,
    CodeData,
    CoordinatePlacement,
    CSSCodeData,
    DataMeasurementSet,
    DataMeasurementVariant,
    DecoderEntry,
    DecoderTag,
    DynamicRegisterDecl,
    ECCycleStep,
    ECCycleVariant,
    Embedding,
    Face,
    GlobalTemplate,
    InheritedRegisterDecl,
    LogicalGateSet,
    LogicalGateVariant,
    LogicalMeasurementSet,
    LogicalMeasurementVariant,
    MeasurementBasis,
    Operand,
    OperationVariant,
    PauliProductOperator,
    PerCodeBlockTemplate,
    Properties,
    QubitLayout,
    Reference,
    RegisterDecl,
    RegisterPurpose,
    RegisterScope,
    RegisterTemplate,
    RegisterTemplateEntry,
    ResetSet,
    ResetVariant,
    ScalarRef,
    SequenceRef,
    StabilizerCodeData,
    StatePreparationSet,
    StatePreparationVariant,
    SubsystemCSSCodeData,
    SubsystemStabilizerCodeData,
    SyndromeCregDecl,
    SyndromeMeasurementSet,
    SyndromeMeasurementVariant,
    SyndromeSource,
    TransversalReadoutCregDecl,
)
from ..model.code import _CODE_DATA_CLASSES
from ..model.metadata import _RESERVED_EXTRA_KEY
from ..model.operations import _retain_source_qasm

# Document key of the operations section, leading the paths its stages carry.
_OPERATIONS_KEY = "operations"

# Document key of the error-correction-cycle section, leading its paths.
_EC_CYCLE_KEY = "error_correction_cycle"

# The decoder-config key holding a decoder's global parameters rather than a
# per-detector tag, and the tag anchor key opening the per-variant overrides.
_DECODER_PARAMETERS_KEY = "parameters"
_DECODER_OVERRIDE_KEY = "syndrome_measurement"

# The properties key holding the document's bibliography rather than an extra.
_BIBLIOGRAPHY_KEY = _RESERVED_EXTRA_KEY

# Constructor fields the bibliography and provenance stages read off the wire.
_REFERENCE_FIELDS = tuple(field.name for field in dataclass_fields(Reference))
_PROPERTIES_FIELDS = tuple(
    field.name for field in dataclass_fields(Properties) if field.name != "extra")

# qasm3.loads reaches the OpenQASM 3 parser package, which raises its own error
# type; the import is defensive so the tuple stays well-formed without it.
_QASM_PARSE_ERRORS: tuple[type[BaseException], ...] = (AttributeError, QASM3Error)
try:
    from openqasm3.parser import QASM3ParsingError as _QASM3ParsingError

    _QASM_PARSE_ERRORS += (_QASM3ParsingError,)
except ImportError:
    pass


@dataclass(frozen=True, slots=True)
class _ParsedVariant:
    """One operation variant reconstructed from a document dict.

    Attributes:
        variant (OperationVariant): The reconstructed variant.
        make_default (bool): Whether the declaring group names the
            variant its default.
        qasm_path (str): Document path of the variant's circuit text.
    """
    variant: OperationVariant
    make_default: bool
    qasm_path: str


# Code section

def _code_section_fields(
        code_class: type[CodeData]) -> tuple[frozenset[str], frozenset[str]]:
    """Return the code fields the serialized form requires and forbids of one code type.

    Args:
        code_class (type[CodeData]): The class carrying the code type's
            algebraic surface.

    Returns:
        tuple[frozenset[str], frozenset[str]]: The required fields and
        the forbidden ones, the latter being every code field of the
        format that the type neither requires nor admits as a seed.
    """
    # A syndrome source is named for the stored code field it reads, so a class's
    # sources are exactly the code fields its type requires.
    required = frozenset(source.value for source in code_class.syndrome_sources)
    universe = frozenset().union(*(
        {source.value for source in candidate.syndrome_sources} | candidate.declared_seed_fields
        for candidate in _CODE_DATA_CLASSES.values()))
    return required, universe - required - code_class.declared_seed_fields


def _binary_matrix(matrix: Any, columns: int) -> NDArray[np.uint8]:
    """Return a binary code matrix as a dense uint8 array.

    Every entry is ``0`` or ``1``. The dense wire form lists those
    entries row by row; the sparse form pairs a ``shape`` with ``rows``
    listing the set columns of each row, so it is binary by
    construction.

    Args:
        matrix (Any): Matrix in the dense row-list form or the sparse
            ``rows``/``shape`` form.
        columns (int): Column count shaping an empty dense matrix, whose
            rows cannot supply one.

    Returns:
        NDArray[np.uint8]: The dense matrix.

    Raises:
        ValueError: If a dense row is not a sequence of entries, or if a
            dense entry is neither ``0`` nor ``1`` (the message names
            the row or the entry).
    """
    if isinstance(matrix, Mapping):
        rows, cols = matrix["shape"]
        dense = np.zeros((rows, cols), dtype=np.uint8)
        for row, set_columns in enumerate(matrix["rows"]):
            for column in set_columns:
                dense[row, column] = 1
        return dense
    if len(matrix) == 0:
        return np.zeros((0, columns), dtype=np.uint8)
    # Checked before the cast, which passes 2 through and wraps 256 to 0.
    for row in matrix:
        if isinstance(row, str) or not isinstance(row, Sequence):
            raise ValueError(f"dense matrix rows must be sequences of entries, got {row!r}")
        for entry in row:
            if entry not in (0, 1):
                raise ValueError(f"matrix entries must be 0 or 1, got {entry!r}")
    return np.array(matrix, dtype=np.uint8)


def _pauli_operators(strings: Sequence[str]) -> tuple[PauliProductOperator, ...]:
    """Return big-endian Pauli strings as operators, in declaration order.

    Args:
        strings (Sequence[str]): Big-endian Pauli strings.

    Returns:
        tuple[PauliProductOperator, ...]: One operator per string.
    """
    return tuple(PauliProductOperator.from_big_endian(string) for string in strings)


def _distance(value: Any) -> int | AsymmetricDistance:
    """Return a code-section distance value as an int or an X/Z pair.

    Args:
        value (Any): Distance in its serialized form.

    Returns:
        int | AsymmetricDistance: The distance.

    Raises:
        ValueError: If ``value`` is neither an integer nor an X/Z pair.
    """
    if isinstance(value, bool) or not isinstance(value, (int, Mapping)):
        raise ValueError(f"distance must be an integer or an X/Z pair, got {value!r}")
    if isinstance(value, int):
        return value
    if set(value) != {"X", "Z"}:
        raise ValueError(f"distance must be an integer or an X/Z pair, got {value!r}")
    return AsymmetricDistance(X=value["X"], Z=value["Z"])


def _code_data_from_dict(code_dict: Mapping[str, Any]) -> CodeData:
    """Return the code-data object a code section dict declares.

    Args:
        code_dict (Mapping[str, Any]): Code section in its dict form.

    Returns:
        CodeData: The code-data object of the declared code type.

    Raises:
        ValueError: If the declared code type is unknown, a field the
            type requires is missing, a field it forbids is present, or
            the distance is neither an integer nor an X/Z pair.
    """
    code_type = code_dict.get("code_type")
    if code_type not in _CODE_DATA_CLASSES:
        raise ValueError(
            f"code_type must be one of {sorted(_CODE_DATA_CLASSES)}, got {code_type!r}")
    required, forbidden = _code_section_fields(_CODE_DATA_CLASSES[code_type])
    absent = sorted(required - set(code_dict))
    if absent:
        raise ValueError(f"code type {code_type!r} requires the fields {absent}")
    present = sorted(forbidden & set(code_dict))
    if present:
        raise ValueError(f"code type {code_type!r} forbids the fields {present}")
    n = code_dict["n"]
    shared = {
        "n": n,
        "k": code_dict["k"],
        "d": _distance(code_dict["d"]),
        "logical_operators_X": _pauli_operators(code_dict["logical_operators"]["X"]),
        "logical_operators_Z": _pauli_operators(code_dict["logical_operators"]["Z"]),
    }
    if code_type == "css":
        return CSSCodeData(
            H_X=_binary_matrix(code_dict["H_X"], n),
            H_Z=_binary_matrix(code_dict["H_Z"], n), **shared)
    if code_type == "stabilizer":
        return StabilizerCodeData(
            stabilizer_generators=_pauli_operators(code_dict["stabilizer_generators"]), **shared)
    if code_type == "subsystem_css":
        declared_H_X, declared_H_Z = code_dict.get("H_X"), code_dict.get("H_Z")
        return SubsystemCSSCodeData(
            gauge_X=_binary_matrix(code_dict["gauge_X"], n),
            gauge_Z=_binary_matrix(code_dict["gauge_Z"], n),
            declared_H_X=None if declared_H_X is None else _binary_matrix(declared_H_X, n),
            declared_H_Z=None if declared_H_Z is None else _binary_matrix(declared_H_Z, n),
            **shared)
    declared_stabilizers = code_dict.get("stabilizer_generators")
    return SubsystemStabilizerCodeData(
        gauge_generators=_pauli_operators(code_dict["gauge_generators"]),
        declared_stabilizer_generators=(
            None if declared_stabilizers is None else _pauli_operators(declared_stabilizers)),
        **shared)


# Register template and declarations

def _purpose(value: str | None) -> RegisterPurpose | None:
    """Return the purpose classification one register entry declares.

    Args:
        value (str | None): Purpose value as declared, or ``None`` when
            the entry leaves the purpose unset.

    Returns:
        RegisterPurpose | None: The classification, or ``None``.

    Raises:
        ValueError: If ``value`` matches no purpose.
    """
    return None if value is None else RegisterPurpose(value)


def _template_entry(name: str, entry: Mapping[str, Any]) -> RegisterTemplateEntry:
    """Return the template entry one register-template entry declares.

    Args:
        name (str): Name the entry is declared under.
        entry (Mapping[str, Any]): The register entry.

    Returns:
        RegisterTemplateEntry: The declared entry.
    """
    return RegisterTemplateEntry(
        name=name, size=entry["size"], purpose=_purpose(entry.get("purpose")),
        purpose_description=entry.get("purpose_description"))


def _template_entries(entries: Mapping[str, Any]) -> dict[str, RegisterTemplateEntry]:
    """Return the template entries one name-keyed register map declares.

    Args:
        entries (Mapping[str, Any]): Register entries keyed by name.

    Returns:
        dict[str, RegisterTemplateEntry]: The declared entries, by name.
    """
    return {name: _template_entry(name, entry) for name, entry in entries.items()}


def _register_template_from_dict(section: Mapping[str, Any]) -> RegisterTemplate:
    """Return the register template a register-template section declares.

    The per-block tier carries the reserved data register together with
    the ancilla and classical register declarations; the global tier is
    empty when the section omits it.

    Args:
        section (Mapping[str, Any]): The register-template section.

    Returns:
        RegisterTemplate: The declared per-block and global tiers.
    """
    per_block = section["per_code_block"]
    tier_globals = section.get("global", {})
    return RegisterTemplate(
        per_code_block=PerCodeBlockTemplate(
            data_qreg=_template_entry(
                RESERVED_DATA_QREG_KEY, per_block[RESERVED_DATA_QREG_KEY]),
            ancilla_qregs=_template_entries(per_block.get("ancilla_qregs", {})),
            cregs=_template_entries(per_block.get("cregs", {}))),
        globals=GlobalTemplate(
            ancilla_qregs=_template_entries(tier_globals.get("ancilla_qregs", {})),
            cregs=_template_entries(tier_globals.get("cregs", {}))))


def _template_entry_index(template: RegisterTemplate) -> dict[str, RegisterTemplateEntry]:
    """Return every entry of a register template by name, the data register included.

    Args:
        template (RegisterTemplate): The template to index.

    Returns:
        dict[str, RegisterTemplateEntry]: The entries of both tiers.
    """
    data_qreg = template.per_code_block.data_qreg
    entries = {data_qreg.name: data_qreg}
    for tier in (template.per_code_block, template.globals):
        entries.update(tier.ancilla_qregs)
        entries.update(tier.cregs)
    return entries


def _inherited_target(
        ref: str, scope: RegisterScope, template: RegisterTemplate, *,
        is_quantum: bool) -> RegisterTemplateEntry:
    """Return the template entry an inherited declaration references.

    Resolution honours the declared scope, block-scoped against the
    per-block tier and global-scoped against the global tier, and the
    register flavor, so a reference resolves to an entry of its own
    flavor.

    Args:
        ref (str): Name of the referenced template entry.
        scope (RegisterScope): Scope the declaration carries.
        template (RegisterTemplate): The document's register template.
        is_quantum (bool): Whether the declaration is quantum
            (``qregs``) or classical (``cregs``).

    Returns:
        RegisterTemplateEntry: The referenced entry.

    Raises:
        KeyError: If the template's matching tier and flavor declare no
            entry named ``ref``.
    """
    if scope is RegisterScope.GLOBAL:
        tier = template.globals
        return tier.ancilla_qregs[ref] if is_quantum else tier.cregs[ref]
    per_code_block = template.per_code_block
    if not is_quantum:
        return per_code_block.cregs[ref]
    if ref == per_code_block.data_qreg.name:
        return per_code_block.data_qreg
    return per_code_block.ancilla_qregs[ref]


def _register_decl_from_dict(
        entry: Mapping[str, Any], *, template: RegisterTemplate,
        is_quantum: bool) -> RegisterDecl:
    """Return the declaration one variant register entry makes.

    The entry's scope selects the declaration kind: block- and
    global-scoped entries reference a template entry, scratch- and
    output-scoped entries declare a register allocated on demand.

    Args:
        entry (Mapping[str, Any]): One entry of a variant body's
            ``qregs`` or ``cregs`` map.
        template (RegisterTemplate): The document's register template,
            against which an inherited reference resolves.
        is_quantum (bool): Whether the entry is quantum (``qregs``) or
            classical (``cregs``).

    Returns:
        RegisterDecl: The declared inherited or dynamic declaration.

    Raises:
        KeyError: If an inherited reference resolves to no template
            entry.
        ValueError: If the scope or the purpose matches no member.
    """
    scope = RegisterScope(entry["scope"])
    if scope in (RegisterScope.BLOCK, RegisterScope.GLOBAL):
        return InheritedRegisterDecl(
            scope=scope,
            target=_inherited_target(entry["ref"], scope, template, is_quantum=is_quantum),
            block_index=entry.get("block_index"))
    return DynamicRegisterDecl(
        scope=scope, size=entry["size"], purpose=_purpose(entry.get("purpose")),
        purpose_description=entry.get("purpose_description"))


def _frame(value: str | None) -> CheckFrame | None:
    """Return the frame one readout entry's stored ``frame`` names.

    Args:
        value (str | None): The stored frame, or ``None`` when the entry
            carries no ``frame`` key.

    Returns:
        CheckFrame | None: The frame, or ``None`` when absent; the
        kind's default is never filled in.

    Raises:
        ValueError: If the value matches no frame.
    """
    return None if value is None else CheckFrame(value)


def _syndrome_creg_from_dict(entry: Mapping[str, Any]) -> SyndromeCregDecl:
    """Return the declaration one syndrome-register entry makes.

    Args:
        entry (Mapping[str, Any]): One entry of a variant's
            ``syndrome_cregs`` list.

    Returns:
        SyndromeCregDecl: The declared syndrome register, each optional
        key ``None`` when the entry omits it.

    Raises:
        ValueError: If the source matches no syndrome source, or the
            frame no frame.
    """
    return SyndromeCregDecl(
        name=entry["name"], source=SyndromeSource(entry["source"]),
        indices=entry.get("indices"), block_index=entry.get("block_index"),
        frame=_frame(entry.get("frame")))


def _transversal_readout_creg_from_dict(entry: Mapping[str, Any]) -> TransversalReadoutCregDecl:
    """Return the declaration one transversal-readout entry makes.

    Args:
        entry (Mapping[str, Any]): One entry of a variant's
            ``transversal_readout_cregs`` list.

    Returns:
        TransversalReadoutCregDecl: The declared readout, each optional
        key ``None`` when the entry omits it.

    Raises:
        ValueError: If the source matches no syndrome source, or the
            frame no frame.
    """
    return TransversalReadoutCregDecl(
        name=entry["name"], source=SyndromeSource(entry["source"]),
        indices=entry.get("indices"), qubits=entry.get("qubits"),
        block_index=entry.get("block_index"), frame=_frame(entry.get("frame")))


# Operation variants

def _circuit(qasm: str) -> QuantumCircuit:
    """Return the circuit one variant's stored OpenQASM text describes.

    Args:
        qasm (str): The variant's OpenQASM 3 text.

    Returns:
        QuantumCircuit: The parsed circuit.

    Raises:
        ValueError: If the text does not parse as OpenQASM 3.
        MissingOptionalLibraryError: If the OpenQASM 3 importer is not installed.
    """
    try:
        return qasm3.loads(qasm)
    except _QASM_PARSE_ERRORS as exc:
        raise ValueError(f"circuit text does not parse as OpenQASM 3: {exc}") from exc


def _registers_by_name(
        registers: Sequence[QuantumRegister | ClassicalRegister],
) -> dict[str, QuantumRegister | ClassicalRegister]:
    """Return a circuit's registers by name.

    Args:
        registers (Sequence[QuantumRegister | ClassicalRegister]): The
            registers to index.

    Returns:
        dict[str, QuantumRegister | ClassicalRegister]: The registers,
        by name.
    """
    return {register.name: register for register in registers}


def _variant_registers(
        body: Mapping[str, Any], circuit: QuantumCircuit, *,
        template: RegisterTemplate,
) -> dict[QuantumRegister | ClassicalRegister, RegisterDecl]:
    """Return one variant body's register declarations, keyed by circuit register.

    Args:
        body (Mapping[str, Any]): The variant body.
        circuit (QuantumCircuit): The variant's parsed circuit,
            supplying the register objects the declarations key on.
        template (RegisterTemplate): The document's register template.

    Returns:
        dict[QuantumRegister | ClassicalRegister, RegisterDecl]: One
        declaration per declared register.

    Raises:
        KeyError: If a declared register is not a register of
            ``circuit``.
    """
    declarations: dict[QuantumRegister | ClassicalRegister, RegisterDecl] = {}
    for registers, key, is_quantum in (
            (circuit.qregs, "qregs", True), (circuit.cregs, "cregs", False)):
        by_name = _registers_by_name(registers)
        for name, entry in body.get(key, {}).items():
            declarations[by_name[name]] = _register_decl_from_dict(
                entry, template=template, is_quantum=is_quantum)
    return declarations


def _syndrome_cregs(body: Mapping[str, Any]) -> tuple[SyndromeCregDecl, ...] | None:
    """Return the syndrome-register declarations one variant body makes.

    Args:
        body (Mapping[str, Any]): The variant body.

    Returns:
        tuple[SyndromeCregDecl, ...] | None: The declarations in
        document order, or ``None`` when the body carries no
        ``syndrome_cregs`` field.

    Raises:
        ValueError: If a source matches no syndrome source, or a frame
            no frame.
    """
    if "syndrome_cregs" not in body:
        return None
    return tuple(_syndrome_creg_from_dict(entry) for entry in body["syndrome_cregs"])


def _transversal_readout_cregs(
        body: Mapping[str, Any]) -> tuple[TransversalReadoutCregDecl, ...] | None:
    """Return the transversal-readout declarations one variant body makes.

    Args:
        body (Mapping[str, Any]): The variant body.

    Returns:
        tuple[TransversalReadoutCregDecl, ...] | None: The declarations
        in document order, or ``None`` when the body carries no
        ``transversal_readout_cregs`` field.

    Raises:
        ValueError: If a source matches no syndrome source, or a frame
            no frame.
    """
    if "transversal_readout_cregs" not in body:
        return None
    return tuple(
        _transversal_readout_creg_from_dict(entry) for entry in body["transversal_readout_cregs"])


def _shared_fields(
        name: str, body: Mapping[str, Any], *, template: RegisterTemplate,
        bibliography: Mapping[str, Reference]) -> dict[str, Any]:
    """Return the constructor arguments every operation-variant kind shares.

    Args:
        name (str): Name the variant is declared under.
        body (Mapping[str, Any]): The variant body.
        template (RegisterTemplate): The document's register template.
        bibliography (Mapping[str, Reference]): The document's
            bibliography entries by citation key.

    Returns:
        dict[str, Any]: The shared arguments, the parsed circuit and the
        readout declarations included.

    Raises:
        KeyError: If a citation resolves to no bibliography entry, or a
            declared register is not a register of the variant's
            circuit.
        ValueError: If the fragment does not parse into a circuit, or a
            readout entry names an unknown source or frame.
    """
    circuit = _circuit(body["qasm"])
    return {
        "name": name,
        "circuit": circuit,
        "registers": _variant_registers(body, circuit, template=template),
        "fault_tolerant": body["fault_tolerant"],
        "description": body.get("description"),
        "references": tuple(bibliography[key] for key in body.get("references", ())),
        "syndrome_cregs": _syndrome_cregs(body),
        "transversal_readout_cregs": _transversal_readout_cregs(body),
    }


def _group_default(container: Mapping[str, Any], path: str) -> str:
    """Return the variant one default/variants container names as its default.

    Args:
        container (Mapping[str, Any]): The container holding the
            group's variants and the name of its default.
        path (str): Document path of the container.

    Returns:
        str: The name of the default variant.

    Raises:
        ValueError: If the container declares no default, or the named
            default is no variant of the group.
    """
    default = container.get("default")
    if default is None:
        raise ValueError(f"{path} declares no default variant")
    if default not in container.get("variants", {}):
        raise ValueError(f"{path}.default {default!r} names no variant")
    return default


def _group_entries(
        container: Mapping[str, Any], path: str,
) -> Iterator[tuple[str, Mapping[str, Any], bool, str]]:
    """Iterate over the variants one default/variants container declares.

    Args:
        container (Mapping[str, Any]): The container holding the
            group's variants and the name of its default.
        path (str): Document path of the container.

    Yields:
        tuple[str, Mapping[str, Any], bool, str]: Each variant's name,
        its body, whether the container names it the default, and the
        document path of its circuit text.

    Raises:
        ValueError: If the container names a default that is no variant
            of the group.
    """
    default = _group_default(container, path)
    for name, body in container.get("variants", {}).items():
        yield name, body, name == default, f"{path}.variants.{name}.qasm"


def _operands(group: Mapping[str, Any]) -> tuple[Operand, ...]:
    """Return the operands one logical-addressing group declares.

    Args:
        group (Mapping[str, Any]): The operand group.

    Returns:
        tuple[Operand, ...]: The operands, in declaration order.
    """
    return tuple(
        Operand(
            block=operand["block"], logical_qubit=operand["logical_qubit"],
            role=operand.get("role"))
        for operand in group["operands"])


def _state_keyed_variants(
        section: Mapping[str, Any], *,
        kind: type[StatePreparationVariant] | type[ResetVariant], path: str,
        template: RegisterTemplate,
        bibliography: Mapping[str, Reference]) -> list[_ParsedVariant]:
    """Return the variants of a section keyed by target logical state.

    Args:
        section (Mapping[str, Any]): The state-preparation or reset
            section.
        kind (type[StatePreparationVariant] | type[ResetVariant]): The
            variant class the section declares.
        path (str): Document path of the section.
        template (RegisterTemplate): The document's register template.
        bibliography (Mapping[str, Reference]): The document's
            bibliography entries by citation key.

    Returns:
        list[_ParsedVariant]: The declared variants, in document order.
    """
    parsed: list[_ParsedVariant] = []
    for state, container in section.items():
        for name, body, make_default, qasm_path in _group_entries(container, f"{path}.{state}"):
            shared = _shared_fields(
                name, body, template=template, bibliography=bibliography)
            variant = kind(**shared, state=state)
            _retain_source_qasm(variant, body["qasm"])
            parsed.append(_ParsedVariant(variant, make_default, qasm_path))
    return parsed


def _data_measurement_variants(
        section: Mapping[str, Any], *, path: str, template: RegisterTemplate,
        bibliography: Mapping[str, Reference]) -> list[_ParsedVariant]:
    """Return the variants a data-measurement section declares.

    Args:
        section (Mapping[str, Any]): The data-measurement section.
        path (str): Document path of the section.
        template (RegisterTemplate): The document's register template.
        bibliography (Mapping[str, Reference]): The document's
            bibliography entries by citation key.

    Returns:
        list[_ParsedVariant]: The declared variants, in document order.

    Raises:
        KeyError: If a result register is not a register of its
            variant's circuit.
    """
    parsed: list[_ParsedVariant] = []
    for basis, container in section.items():
        for name, body, make_default, qasm_path in _group_entries(container, f"{path}.{basis}"):
            shared = _shared_fields(
                name, body, template=template, bibliography=bibliography)
            variant = DataMeasurementVariant(
                **shared, basis=MeasurementBasis(basis),
                result_creg=_registers_by_name(
                    shared["circuit"].cregs)[body["result_creg"]])
            _retain_source_qasm(variant, body["qasm"])
            parsed.append(_ParsedVariant(variant, make_default, qasm_path))
    return parsed


def _syndrome_measurement_variants(
        container: Mapping[str, Any], *, path: str, template: RegisterTemplate,
        bibliography: Mapping[str, Reference]) -> list[_ParsedVariant]:
    """Return the variants a syndrome-measurement section declares.

    Args:
        container (Mapping[str, Any]): The syndrome-measurement
            section, a single default/variants container.
        path (str): Document path of the section.
        template (RegisterTemplate): The document's register template.
        bibliography (Mapping[str, Reference]): The document's
            bibliography entries by citation key.

    Returns:
        list[_ParsedVariant]: The declared variants, in document order.

    Raises:
        ValueError: If a variant declares neither readout field, or a
            syndrome register entry names no output-scoped register of
            its variant's circuit.
    """
    parsed: list[_ParsedVariant] = []
    for name, body, make_default, qasm_path in _group_entries(container, path):
        shared = _shared_fields(name, body, template=template, bibliography=bibliography)
        variant = SyndromeMeasurementVariant(**shared)
        _retain_source_qasm(variant, body["qasm"])
        parsed.append(_ParsedVariant(variant, make_default, qasm_path))
    return parsed


def _logical_gate_variants(
        section: Mapping[str, Any], *, path: str, template: RegisterTemplate,
        bibliography: Mapping[str, Reference]) -> list[_ParsedVariant]:
    """Return the variants a logical-gate section declares.

    Args:
        section (Mapping[str, Any]): The logical-gate section, keyed by
            gate name.
        path (str): Document path of the section.
        template (RegisterTemplate): The document's register template.
        bibliography (Mapping[str, Reference]): The document's
            bibliography entries by citation key.

    Returns:
        list[_ParsedVariant]: The declared variants, in document order.
    """
    parsed: list[_ParsedVariant] = []
    for gate, groups in section.items():
        for index, group in enumerate(groups):
            operands = _operands(group)
            for name, body, make_default, qasm_path in _group_entries(
                    group, f"{path}.{gate}[{index}]"):
                shared = _shared_fields(
                    name, body, template=template, bibliography=bibliography)
                variant = LogicalGateVariant(**shared, gate=gate, operands=operands)
                _retain_source_qasm(variant, body["qasm"])
                parsed.append(_ParsedVariant(variant, make_default, qasm_path))
    return parsed


def _logical_measurement_variants(
        section: Mapping[str, Any], *, path: str, template: RegisterTemplate,
        bibliography: Mapping[str, Reference]) -> list[_ParsedVariant]:
    """Return the variants a logical-measurement section declares.

    Args:
        section (Mapping[str, Any]): The logical-measurement section,
            keyed by big-endian observable.
        path (str): Document path of the section.
        template (RegisterTemplate): The document's register template.
        bibliography (Mapping[str, Reference]): The document's
            bibliography entries by citation key.

    Returns:
        list[_ParsedVariant]: The declared variants, in document order.

    Raises:
        KeyError: If a result register is not a register of its
            variant's circuit.
    """
    parsed: list[_ParsedVariant] = []
    for observable, groups in section.items():
        for index, group in enumerate(groups):
            operands = _operands(group)
            for name, body, make_default, qasm_path in _group_entries(
                    group, f"{path}.{observable}[{index}]"):
                shared = _shared_fields(
                    name, body, template=template, bibliography=bibliography)
                variant = LogicalMeasurementVariant(
                    **shared,
                    observable=PauliProductOperator.from_big_endian(observable),
                    operands=operands,
                    result_creg=_registers_by_name(
                        shared["circuit"].cregs)[body["result_creg"]])
                _retain_source_qasm(variant, body["qasm"])
                parsed.append(_ParsedVariant(variant, make_default, qasm_path))
    return parsed


def _operation_variants(
        section: Mapping[str, Any], *, template: RegisterTemplate,
        bibliography: Mapping[str, Reference]) -> tuple[_ParsedVariant, ...]:
    """Return the operation variants an operations section declares.

    The variants come back in document order, each with the group
    default flag and the document path its circuit text sits at.

    Args:
        section (Mapping[str, Any]): The operations section.
        template (RegisterTemplate): The document's register template,
            against which inherited register declarations resolve.
        bibliography (Mapping[str, Reference]): The document's
            bibliography entries by citation key.

    Returns:
        tuple[_ParsedVariant, ...]: The declared variants.

    Raises:
        KeyError: If a declared register is not a register of its
            variant's circuit, or a citation resolves to no
            bibliography entry.
        ValueError: If a variant's circuit text does not parse, a
            declared value matches no member of its vocabulary, a
            variant fails its construction checks (a syndrome register
            entry naming no output-scoped register of the circuit
            included), or a group names a default that is no variant of
            it.
    """
    context = {"template": template, "bibliography": bibliography}
    prep_key = StatePreparationSet.operations_key
    reset_key = ResetSet.operations_key
    measurement_key = DataMeasurementSet.operations_key
    gate_key = LogicalGateSet.operations_key
    observable_key = LogicalMeasurementSet.operations_key
    syndrome_key = SyndromeMeasurementSet.operations_key
    parsed = (
        *_state_keyed_variants(
            section.get(prep_key, {}), kind=StatePreparationVariant,
            path=f"{_OPERATIONS_KEY}.{prep_key}", **context),
        *_state_keyed_variants(
            section.get(reset_key, {}), kind=ResetVariant,
            path=f"{_OPERATIONS_KEY}.{reset_key}", **context),
        *_data_measurement_variants(
            section.get(measurement_key, {}),
            path=f"{_OPERATIONS_KEY}.{measurement_key}", **context),
        *_logical_gate_variants(
            section.get(gate_key, {}), path=f"{_OPERATIONS_KEY}.{gate_key}", **context),
        *_logical_measurement_variants(
            section.get(observable_key, {}),
            path=f"{_OPERATIONS_KEY}.{observable_key}", **context),
        *_syndrome_measurement_variants(
            section.get(syndrome_key, {}),
            path=f"{_OPERATIONS_KEY}.{syndrome_key}", **context),
    )
    return parsed


# Error-correction cycles

def _is_ref(value: Any) -> bool:
    """Return whether one wire value is a parametric reference node.

    Args:
        value (Any): The value to classify.

    Returns:
        bool: ``True`` for a mapping carrying a string ``ref``.
    """
    return isinstance(value, Mapping) and isinstance(value.get("ref"), str)


def _repeat(value: Any) -> int | ScalarRef:
    """Return one repeat count as a literal or a parametric reference.

    Args:
        value (Any): The repeat count in its serialized form.

    Returns:
        int | ScalarRef: The literal count, or the reference standing
        for it, left unresolved.
    """
    return ScalarRef(value["ref"]) if _is_ref(value) else value


def _ec_cycle_variants(
        section: Mapping[str, Any], *,
        syndrome_variants: Mapping[str, SyndromeMeasurementVariant],
        bibliography: Mapping[str, Reference],
) -> tuple[tuple[ECCycleVariant, bool], ...]:
    """Return the cycle variants an error-correction-cycle section declares.

    Args:
        section (Mapping[str, Any]): The error-correction-cycle section.
        syndrome_variants (Mapping[str, SyndromeMeasurementVariant]):
            The document's syndrome-measurement variants by name,
            against which a step's measurement resolves.
        bibliography (Mapping[str, Reference]): The document's
            bibliography entries by citation key.

    Returns:
        tuple[tuple[ECCycleVariant, bool], ...]: Each declared variant
        with whether the section names it the default, in document
        order.

    Raises:
        KeyError: If a step's measurement resolves to no
            syndrome-measurement variant, or a citation resolves to no
            bibliography entry.
        ValueError: If the section names a default that is no variant
            of it.
    """
    default = _group_default(section, _EC_CYCLE_KEY)
    return tuple(
        (
            ECCycleVariant(
                name=name,
                steps=tuple(
                    ECCycleStep(
                        measurement=syndrome_variants[step["measurement"]],
                        repeat=_repeat(step.get("repeat", 1)))
                    for step in body["steps"]),
                repeat=_repeat(body.get("repeat", 1)),
                fault_tolerant=body.get("fault_tolerant"),
                description=body.get("description"),
                references=tuple(bibliography[key] for key in body.get("references", ()))),
            name == default,
        )
        for name, body in section.get("variants", {}).items())


# Decoders

def _tag_value(value: Any) -> list[Any] | SequenceRef:
    """Return one decoder-tag value as its entry list or a whole-value reference.

    Parametric references are wrapped and left unresolved, whether they
    stand for the whole list or for one of its entries.

    Args:
        value (Any): The tag value in its serialized form.

    Returns:
        list[Any] | SequenceRef: The entries, or the reference standing
        for the whole list.

    Raises:
        ValueError: If the value is neither a list of entries nor a
            reference.
    """
    if _is_ref(value):
        return SequenceRef(value["ref"])
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise ValueError(f"decoder tag values must be a list or a reference, got {value!r}")
    return [ScalarRef(entry["ref"]) if _is_ref(entry) else entry for entry in value]


def _decoder_tag(
        name: str, anchors: Mapping[str, Any], *,
        syndrome_variants: Mapping[str, SyndromeMeasurementVariant]) -> DecoderTag:
    """Return the tag one decoder-tag anchor map declares.

    Args:
        name (str): Name the tag is declared under.
        anchors (Mapping[str, Any]): The tag's source-anchored values
            and its per-variant override table.
        syndrome_variants (Mapping[str, SyndromeMeasurementVariant]):
            The document's syndrome-measurement variants by name.

    Returns:
        DecoderTag: The declared tag.

    Raises:
        KeyError: If an override resolves to no syndrome-measurement
            variant, or names a register that variant does not declare.
        ValueError: If a source anchor matches no syndrome source.
    """
    overrides: dict[
        SyndromeMeasurementVariant, dict[ClassicalRegister, list[Any] | SequenceRef]] = {}
    for variant_name, by_register in anchors.get(_DECODER_OVERRIDE_KEY, {}).items():
        variant = syndrome_variants[variant_name]
        cregs = _registers_by_name(
            [register for register in variant.registers if isinstance(register, ClassicalRegister)])
        overrides[variant] = {
            cregs[register]: _tag_value(value) for register, value in by_register.items()}
    return DecoderTag(
        name=name,
        by_source={
            SyndromeSource(source): _tag_value(value)
            for source, value in anchors.items() if source != _DECODER_OVERRIDE_KEY
        },
        overrides=overrides)


def _decoder_entries(
        section: Mapping[str, Any], *,
        syndrome_variants: Mapping[str, SyndromeMeasurementVariant],
) -> tuple[DecoderEntry, ...]:
    """Return the decoder declarations a decoder-config section declares.

    Args:
        section (Mapping[str, Any]): The decoder-config section, keyed
            by decoder slug.
        syndrome_variants (Mapping[str, SyndromeMeasurementVariant]):
            The document's syndrome-measurement variants by name,
            against which a tag override resolves.

    Returns:
        tuple[DecoderEntry, ...]: The declared decoders, in document
        order.

    Raises:
        KeyError: If a tag override resolves to no syndrome-measurement
            variant, or names a register that variant does not declare.
        ValueError: If a source anchor matches no syndrome source.
    """
    return tuple(
        DecoderEntry(
            slug=slug,
            parameters=body.get(_DECODER_PARAMETERS_KEY, {}),
            tags=tuple(
                _decoder_tag(name, anchors, syndrome_variants=syndrome_variants)
                for name, anchors in body.items() if name != _DECODER_PARAMETERS_KEY))
        for slug, body in section.items())


# Qubit layout

def _cell_complex(section: Mapping[str, Any]) -> CellComplex:
    """Return the cell complex one layout section declares.

    Args:
        section (Mapping[str, Any]): The cell-complex section.

    Returns:
        CellComplex: The declared complex.
    """
    return CellComplex(
        num_vertices=section["num_vertices"], edges=section["edges"],
        faces=tuple(
            Face(vertices=face["vertices"], color=face.get("color"))
            for face in section.get("faces", ())))


def _embedding(section: Mapping[str, Any]) -> Embedding:
    """Return the embedding one layout section declares.

    Args:
        section (Mapping[str, Any]): The embedding section.

    Returns:
        Embedding: The declared embedding.
    """
    return Embedding(
        dimension=section["dimension"], coordinate_type=section["coordinate_type"],
        vertex_coordinates=section["vertex_coordinates"])


def _placement(entry: Mapping[str, Any]) -> CellPlacement | CoordinatePlacement:
    """Return the placement one qubit-placement entry declares.

    Args:
        entry (Mapping[str, Any]): One entry of the layout's
            ``qubit_placement`` map.

    Returns:
        CellPlacement | CoordinatePlacement: The placement on the cell
        complex, or the one at explicit coordinates.

    Raises:
        ValueError: If a cell placement names no cell type.
    """
    if "cell" in entry:
        return CellPlacement(cell=entry["cell"], mapping=entry["mapping"])
    return CoordinatePlacement(coordinates=entry["coordinates"])


def _qubit_layout_from_dict(
        section: Mapping[str, Any], *, template: RegisterTemplate) -> QubitLayout:
    """Return the layout a qubit-layout section declares.

    Placements are keyed by the template entry they place, so a layout
    tracks the registers it positions by object.

    Args:
        section (Mapping[str, Any]): The qubit-layout section.
        template (RegisterTemplate): The document's register template,
            against which a placement's register name resolves.

    Returns:
        QubitLayout: The declared layout.

    Raises:
        KeyError: If a placement names no template entry.
        ValueError: If the layout's geometry and placements disagree.
    """
    entries = _template_entry_index(template)
    cell_complex = section.get("cell_complex")
    embedding = section.get("embedding")
    return QubitLayout(
        tiling_type=section.get("tiling_type"),
        topology=section.get("topology"),
        cell_complex=None if cell_complex is None else _cell_complex(cell_complex),
        embedding=None if embedding is None else _embedding(embedding),
        qubit_placement={
            entries[name]: _placement(entry)
            for name, entry in section.get("qubit_placement", {}).items()
        })


# Bibliography and provenance

def _references_from_dict(section: Mapping[str, Any]) -> tuple[Reference, ...]:
    """Return the bibliography a properties section declares.

    Args:
        section (Mapping[str, Any]): The properties section.

    Returns:
        tuple[Reference, ...]: The declared entries, in declaration
        order.

    Raises:
        ValueError: If an entry carries no citation key or no locator.
    """
    return tuple(
        Reference(**{name: entry[name] for name in _REFERENCE_FIELDS if name in entry})
        for entry in section.get(_BIBLIOGRAPHY_KEY, ()))


def _properties_from_dict(section: Mapping[str, Any]) -> Properties:
    """Return the provenance metadata a properties section declares.

    Keys outside the named metadata fields are kept verbatim as extras;
    the bibliography is not one of them, being the document's own
    section.

    Args:
        section (Mapping[str, Any]): The properties section.

    Returns:
        Properties: The declared metadata.

    Raises:
        ValueError: If an extra value is not JSON-native.
    """
    fields = {name: section[name] for name in _PROPERTIES_FIELDS if name in section}
    if isinstance(fields.get("author"), list):
        fields["author"] = tuple(fields["author"])
    return Properties(
        **fields,
        extra={
            key: value for key, value in section.items()
            if key not in _PROPERTIES_FIELDS and key != _BIBLIOGRAPHY_KEY
        })
