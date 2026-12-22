"""
document.py

The mutable QECX document object with its authoring, editing, and
persistence surface.

Contents
--------
- qecx_creator: Return the creator stamp for saved documents (producing tool
  and version), resolved lazily at call time.
- QECXDocument: Single mutable, typed representation of a QECX document:
  reader classmethods, frozen-graph accessors, registration and editing
  methods, document-validation points, and persistence.
"""
from __future__ import annotations

import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, fields as dataclass_fields, replace
from importlib import metadata
from io import BufferedIOBase
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, BinaryIO, Literal, overload

from beartype import beartype
from beartype.roar import BeartypeCallHintViolation
from qiskit import ClassicalRegister, QuantumRegister

from ._vocabulary import (
    RESERVED_DATA_QREG_KEY,
    TEMPLATE_ANCILLA_PURPOSES,
    TEMPLATE_CREG_PURPOSES,
)
from .exceptions import QECXAuthoringError, QECXLoadError, QECXValidationFailedError
from .io._load_pipeline import (
    _CONTAINER_INLINE,
    _inline_content,
    _LoadFinding,
    _read_and_resolve_source,
)
from .io._parse import (
    _BIBLIOGRAPHY_KEY,
    _code_data_from_dict,
    _decoder_entries,
    _ec_cycle_variants,
    _operation_variants,
    _properties_from_dict,
    _qubit_layout_from_dict,
    _references_from_dict,
    _register_template_from_dict,
)
from .io._serialize import (
    _QASM_PAYLOAD,
    _WHOLE_ELEMENT,
    _code_to_dict,
    _decoder_config_to_dict,
    _disturbed_payloads,
    _ec_cycles_to_dict,
    _encloses,
    _operations_to_dict,
    _payload_dispositions,
    _payload_names,
    _properties_to_dict,
    _qubit_layout_to_dict,
    _register_template_to_dict,
    _variant_paths,
)
from .io._write_pipeline import _AUTO_THRESHOLD_BYTES, _inline_text, _write_document
from .io.data import QECXData
from .model import (
    CellComplex,
    CellPlacement,
    CellType,
    CodeData,
    CoordinatePlacement,
    DataMeasurementSet,
    DataMeasurementVariant,
    DecoderEntry,
    DecoderTag,
    ECCycleStep,
    ECCycleVariant,
    GlobalTemplate,
    InheritedRegisterDecl,
    LogicalGateSet,
    LogicalGateVariant,
    LogicalMeasurementSet,
    LogicalMeasurementVariant,
    Operand,
    OperationSet,
    OperationVariant,
    ParametricRef,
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
    StatePreparationSet,
    StatePreparationVariant,
    SyndromeCregDecl,
    SyndromeMeasurementSet,
    SyndromeMeasurementVariant,
    SyndromeSource,
    TransversalReadoutCregDecl,
    VariantGroup,
)
from .model.operations import (
    _canonical_operand_signature,
    _KeyedOperationSet,
    _LogicalAddressingSet,
)
from .qecx_file import QECXFile
from .validation import rules
from .validation.features import _unknown_required_features, minimum_version, required_features
from .validation.validator import ValidationError, validate_qecx

if TYPE_CHECKING:
    from .viewer import QECXViewer, ViewerConfig


def qecx_creator() -> str:
    """Return the creator stamp for saved documents: the producing tool and its version.

    The installed ``python-qecx`` version is resolved lazily on each call,
    so importing this module never touches distribution metadata; a
    version-less stamp is returned when the distribution metadata is
    unavailable (e.g. a vendored copy).

    Returns:
        str: ``"python-qecx <version>"`` when the distribution is installed,
        otherwise ``"python-qecx"``.
    """
    try:
        return f"python-qecx {metadata.version('python-qecx')}"
    except metadata.PackageNotFoundError:
        return "python-qecx"


# Operation kinds acting on a whole code block, which every variant must inherit.
_DATA_REGISTER_BOUND_KINDS: tuple[type, ...] = (
    StatePreparationVariant, ResetVariant, DataMeasurementVariant)

# Variant class -> the operation set its variants register under, in the order
# the sets occupy the document's operations mapping.
_VARIANT_SET_CLASSES: tuple[tuple[type, type], ...] = (
    (StatePreparationVariant, StatePreparationSet),
    (ResetVariant, ResetSet),
    (DataMeasurementVariant, DataMeasurementSet),
    (LogicalGateVariant, LogicalGateSet),
    (LogicalMeasurementVariant, LogicalMeasurementSet),
    (SyndromeMeasurementVariant, SyndromeMeasurementSet),
)

# Node kinds a cascade rebuilds. A recorded placement also references a
# template entry, but it holds no reference of its own: the state projection
# re-keys it instead of rebuilding it.
_REBUILDABLE_NODES: tuple[type, ...] = (OperationVariant, ECCycleVariant, DecoderEntry)

# Elements whose payloads carry an externalization hint.
_ExternalizableElement = (
    OperationVariant | CodeData | QubitLayout | ECCycleVariant | DecoderEntry | Properties
    | Reference)

# Origin labels of the loading entry points that read no file.
_TEXT_SOURCE = "<text>"
_DICT_SOURCE = "<dict>"

# Failures of the typed reconstruction, all reported as one load failure.
_RECONSTRUCTION_ERRORS: tuple[type[BaseException], ...] = (
    AttributeError, KeyError, TypeError, ValueError, BeartypeCallHintViolation)


class _Unset:
    """Sentinel default for a keyword-form field parameter.

    Distinguishes an omitted field from an explicit value, including an
    explicit ``None``.
    """


_UNSET = _Unset()

# Value shapes of a decoder tag's source-anchored and per-variant override maps.
_TagSourceValues = Mapping[SyndromeSource, Sequence[object | ScalarRef] | SequenceRef]
_TagOverrides = Mapping[
    SyndromeMeasurementVariant,
    Mapping[ClassicalRegister, Sequence[object | ScalarRef] | SequenceRef]]


def _raise_for_findings(findings: Sequence[_LoadFinding], source: str) -> None:
    """Raise the load failure the first io-level finding reports.

    Args:
        findings (Sequence[_LoadFinding]): The findings reading and
            resolving produced, in document order.
        source (str): Origin label of the document, named in the
            failure message.

    Raises:
        FileNotFoundError: If the first finding reports a path that
            names no file.
        QECXLoadError: For every other finding.
    """
    if not findings:
        return
    first = findings[0]
    if first.kind == rules.FILE_NOT_FOUND:
        raise FileNotFoundError(first.message)
    raise QECXLoadError(f"{source}: {first.message}")


def _finding_lines(findings: Sequence[ValidationError]) -> str:
    """Return the lines a failure message lists validation findings on.

    Args:
        findings (Sequence[ValidationError]): The findings to list, in
            report order.

    Returns:
        str: One line per finding, naming its severity, path, message,
        and rule.
    """
    return "\n".join(
        f"[{finding.severity}] {finding.path}: {finding.message} ({finding.rule_id})"
        for finding in findings)


def _run_validation(data: QECXData) -> None:
    """Run the full rule engine over one transport record's content.

    Error-severity findings abort the load; each warning-severity
    finding is emitted as a Python warning.

    Args:
        data (QECXData): The transport record carrying the resolved
            document and its container form.

    Raises:
        QECXValidationFailedError: If the run produced one or more
            error-severity findings.
    """
    findings = validate_qecx(data.content, container=data.container)
    errors = [finding for finding in findings if finding.severity == "error"]
    if errors:
        raise QECXValidationFailedError(
            f"Validation failed for {data.source}:\n{_finding_lines(errors)}", errors)
    for finding in findings:
        warnings.warn(f"{finding.path}: {finding.message} ({finding.rule_id})")


def _refuse_unreadable_required_features(content: dict[str, Any]) -> None:
    """Refuse a document whose ``required_features`` is malformed or names an unknown format feature.

    Args:
        content (dict[str, Any]): The resolved document.

    Raises:
        ValueError: If ``required_features`` names a format feature this
            package does not know; the message names each of them.
        TypeError: If ``required_features`` is present but not a list of
            strings.
    """
    unknown = _unknown_required_features(content)
    if unknown:
        raise ValueError(
            f"it requires format features this package does not know: {', '.join(map(repr, unknown))}")
    listed = content.get("required_features", [])
    if not isinstance(listed, list) or not all(isinstance(name, str) for name in listed):
        raise TypeError("required_features is not a list of strings")


def _node_path(path: str, payload: str) -> str:
    """Return the document path one payload of an element sits at.

    Args:
        path (str): Document path of the element.
        payload (str): Name of the element's payload.

    Returns:
        str: The path the payload's value sits at.
    """
    return path if payload == _WHOLE_ELEMENT else f"{path}.{payload}"


def _record_dispositions(
        document: QECXDocument, content: dict[str, Any],
        externalized: Mapping[str, str]) -> None:
    """Record where each payload of the loaded document sat.

    Every payload of the vocabulary the loaded content carries is
    recorded, whatever the origin: the archive member it was read
    from, or ``False`` for a payload the document carried inline. A
    payload read from one member is recorded as a whole, the payloads
    inside it not being placed separately; an element carried inline
    is recorded together with the elements it holds, the two
    dispositions agreeing.

    Args:
        document (QECXDocument): The reconstructed document, whose
            hints the dispositions are recorded in.
        content (dict[str, Any]): The resolved document dict.
        externalized (Mapping[str, str]): The archive member each
            resolved reference was read from, by document path.
    """
    dispositions = _payload_dispositions(content, externalized)
    for node, (element, payload) in document._payload_paths().items():
        if node in dispositions:
            document._externalization.record(element, payload, dispositions[node])


def _stamped_content(content: dict[str, Any]) -> dict[str, Any]:
    """Return one document dict in its written form, with the save-time creator stamp applied.

    Args:
        content (dict[str, Any]): The document dict to stamp.

    Returns:
        dict[str, Any]: A copy of ``content`` whose properties
        section carries a creator from ``qecx_creator()`` when it
        sets none.
    """
    stamped: dict[str, Any] = dict(content)
    properties = stamped.get("properties", {})
    if properties.get("creator") is None:
        stamped["properties"] = {**properties, "creator": qecx_creator()}
    return stamped


def _unknown_operation_set(operation_set: OperationSet) -> TypeError:
    """Return the error an operation set of no known archetype raises.

    Args:
        operation_set (OperationSet): The unrecognized set.

    Returns:
        TypeError: The error to raise.
    """
    return TypeError(
        f"{type(operation_set).__name__} matches no operation-set archetype "
        f"(flat variant group, keyed, or logical-addressing)"
    )


def _variant_group_key(group: VariantGroup) -> tuple:
    """Return an order-sensitive comparison key for one variant group.

    Args:
        group (VariantGroup): The group to project.

    Returns:
        tuple: The group's variants in registration order, with its
        default.
    """
    return (tuple(group.variants.items()), group.default)


def _operation_set_key(operation_set: OperationSet) -> tuple:
    """Return an order-sensitive comparison key for one operation set.

    Args:
        operation_set (OperationSet): The set to project.

    Returns:
        tuple: The set's groups in registration order.

    Raises:
        TypeError: If ``operation_set`` matches no archetype.
    """
    if isinstance(operation_set, VariantGroup):
        return _variant_group_key(operation_set)
    if isinstance(operation_set, _KeyedOperationSet):
        return tuple(
            (key, _variant_group_key(group)) for key, group in operation_set.items())
    if isinstance(operation_set, _LogicalAddressingSet):
        return tuple(
            (address, tuple(
                (signature, _variant_group_key(group))
                for signature, group in by_signature.items()))
            for address, by_signature in operation_set.items())
    raise _unknown_operation_set(operation_set)


def _operation_kind(variant: OperationVariant) -> str:
    """Return the ``operations_key`` of the set a variant registers under.

    Args:
        variant (OperationVariant): The variant to classify.

    Returns:
        str: The set's ``operations_key``.

    Raises:
        ValueError: If ``variant`` is of no registrable operation kind.
    """
    for kind, operation_set in _VARIANT_SET_CLASSES:
        if isinstance(variant, kind):
            return operation_set.operations_key
    raise ValueError(f"{type(variant).__name__} is of no registrable operation kind")


def _group_address(variant: OperationVariant) -> Any:
    """Return the grouping key or logical address a variant registers under.

    Args:
        variant (OperationVariant): The variant to address.

    Returns:
        Any: The target state, measurement basis, gate name, or
        observable of ``variant``; ``None`` for the flat
        syndrome-measurement group.

    Raises:
        ValueError: If ``variant`` is of no registrable operation kind.
    """
    if isinstance(variant, (StatePreparationVariant, ResetVariant)):
        return variant.state
    if isinstance(variant, DataMeasurementVariant):
        return variant.basis
    if isinstance(variant, LogicalGateVariant):
        return variant.gate
    if isinstance(variant, LogicalMeasurementVariant):
        return variant.observable
    if isinstance(variant, SyndromeMeasurementVariant):
        return None
    raise ValueError(f"{type(variant).__name__} is of no registrable operation kind")


def _extended_group[V](
        group: VariantGroup[V] | None, variant: V, *, make_default: bool) -> VariantGroup[V]:
    """Return ``group`` with ``variant`` registered under its name.

    The group's own class is preserved, so the flat syndrome-measurement
    set stays one. An empty or absent group takes ``variant`` as its
    default.

    Args:
        group (VariantGroup[V] | None): The group to extend, or ``None``
            when the variant opens a new one.
        variant (V): The variant to register.
        make_default (bool): Make ``variant`` the group default.

    Returns:
        VariantGroup[V]: The extended group.
    """
    factory = VariantGroup if group is None else type(group)
    variants = {} if group is None else dict(group.variants)
    default = None if group is None else group.default
    variants[variant.name] = variant
    return factory(
        variants=variants,
        default=variant if make_default or default is None else default)


def _group_without[V](group: VariantGroup[V], variant: V) -> VariantGroup[V] | None:
    """Return ``group`` without ``variant``, or ``None`` when it holds no other variant.

    The group's own class is preserved. A group losing its default
    promotes its first remaining variant.

    Args:
        group (VariantGroup[V]): The group to shrink.
        variant (V): The variant to drop, matched by identity.

    Returns:
        VariantGroup[V] | None: The shrunk group, or ``None`` when
        ``variant`` was its only member.
    """
    variants = {
        name: registered for name, registered in group.variants.items()
        if registered is not variant
    }
    if not variants:
        return None
    default = group.default
    if default is variant:
        default = next(iter(variants.values()))
    return type(group)(variants=variants, default=default)


def _substituted_group[V](
        group: VariantGroup[V], substitute: Callable[[object], Any]) -> VariantGroup[V]:
    """Return ``group`` with every variant passed through ``substitute``.

    Registration order and the group's own class are preserved; the
    group itself is returned when no variant was substituted, so
    untouched paths keep their identity.

    Args:
        group (VariantGroup[V]): The group to project.
        substitute (Callable[[object], Any]): Maps a node to its
            rebuilt counterpart, or to itself.

    Returns:
        VariantGroup[V]: The projected group.
    """
    variants: dict[str, V] = {}
    changed = False
    for registered in group.variants.values():
        rebuilt = substitute(registered)
        changed = changed or rebuilt is not registered
        variants[rebuilt.name] = rebuilt
    if not changed:
        return group
    default = None if group.default is None else substitute(group.default)
    return type(group)(variants=variants, default=default)


def _substituted_operation_set(
        operation_set: OperationSet, substitute: Callable[[object], Any]) -> OperationSet:
    """Return one operation set with every variant passed through ``substitute``.

    The set is returned unchanged when no variant was substituted, so
    the five sets an edit does not touch keep their identity.

    Args:
        operation_set (OperationSet): The set to project.
        substitute (Callable[[object], Any]): Maps a node to its
            rebuilt counterpart, or to itself.

    Returns:
        OperationSet: The projected set.

    Raises:
        TypeError: If ``operation_set`` matches no archetype.
    """
    if isinstance(operation_set, VariantGroup):
        return _substituted_group(operation_set, substitute)
    if isinstance(operation_set, _KeyedOperationSet):
        entries = {
            key: _substituted_group(group, substitute)
            for key, group in operation_set.items()
        }
        if all(entries[key] is group for key, group in operation_set.items()):
            return operation_set
        return type(operation_set)(entries=entries)
    if isinstance(operation_set, _LogicalAddressingSet):
        entries = {
            address: {
                signature: _substituted_group(group, substitute)
                for signature, group in by_signature.items()
            }
            for address, by_signature in operation_set.items()
        }
        if all(
            entries[address][signature] is group
            for address, by_signature in operation_set.items()
            for signature, group in by_signature.items()
        ):
            return operation_set
        return type(operation_set)(entries=entries)
    raise _unknown_operation_set(operation_set)


def _operation_slot(variant: OperationVariant) -> tuple:
    """Return the group slot a variant registers under.

    Args:
        variant (OperationVariant): The variant to place.

    Returns:
        tuple: Its operation kind, grouping key, and, for the
        logical-addressing kinds, its operand signature.

    Raises:
        ValueError: If ``variant`` is of no registrable operation kind.
    """
    operands = (
        tuple(variant.operands)
        if isinstance(variant, (LogicalGateVariant, LogicalMeasurementVariant)) else ()
    )
    return (_operation_kind(variant), _group_address(variant), operands)


def _node_label(node: object) -> str:
    """Return the phrase a message identifies one registered node by.

    Args:
        node (object): The node to name.

    Returns:
        str: Its class name with its registered name, slug, or citation
        key when it carries one.
    """
    for attribute in ("name", "slug", "key"):
        label = getattr(node, attribute, None)
        if isinstance(label, str):
            return f"{type(node).__name__} {label!r}"
    return type(node).__name__


def _template_entry_blocker_rule(blocker: object) -> str:
    """Return the dangling-reference rule one blocker of a template entry mirrors.

    Args:
        blocker (object): The blocking referrer whose rule the removal
            reports.

    Returns:
        str: The rule the reference it holds would leave dangling.

    Raises:
        TypeError: If ``blocker`` is of no kind that references a
            template entry.
    """
    if isinstance(blocker, OperationVariant):
        return rules.REG_INHERITED_REF
    if isinstance(blocker, (CellPlacement, CoordinatePlacement)):
        return rules.LAYOUT_PLACEMENT_REG_NAME
    raise TypeError(
        f"{type(blocker).__name__} holds no reference to a template entry")


def _operation_blocker_rule(blocker: object) -> str:
    """Return the dangling-reference rule one blocker of an operation variant mirrors.

    Args:
        blocker (object): The blocking referrer whose rule the removal
            reports.

    Returns:
        str: The rule the reference it holds would leave dangling.

    Raises:
        TypeError: If ``blocker`` is of no kind that references an
            operation variant.
    """
    if isinstance(blocker, ECCycleVariant):
        return rules.ECC_MEASUREMENT_REF
    if isinstance(blocker, DecoderEntry):
        return rules.DECODER_SYNDROME_VARIANT
    raise TypeError(
        f"{type(blocker).__name__} holds no reference to an operation variant")


def _node_labels(nodes: Sequence[object]) -> str:
    """Return the phrase a message lists several registered nodes by.

    Args:
        nodes (Sequence[object]): The nodes to name, in report order.

    Returns:
        str: The nodes' labels, comma-separated.
    """
    return ", ".join(_node_label(node) for node in nodes)


def _reject_unknown_fields(target: type, patch: Mapping[str, object]) -> None:
    """Reject a patch naming something other than a field of the class being rebuilt.

    Mirrors no engine rule; the offenders tuple is empty, an unknown
    keyword naming no object of the document graph.

    Args:
        target (type): Dataclass the patch rebuilds an instance of.
        patch (Mapping[str, object]): Field names mapped to their new
            values.

    Raises:
        QECXAuthoringError: If a name in ``patch`` is not a field of
            ``target``.
    """
    known = {field.name for field in dataclass_fields(target)}
    unknown = sorted(name for name in patch if name not in known)
    if unknown:
        names = ", ".join(repr(name) for name in unknown)
        raise QECXAuthoringError(f"{names} name no field of {target.__name__}")


def _rebuilt_section[T](base: T, patch: Mapping[str, object]) -> T:
    """Return ``base`` rebuilt with the patched fields set.

    Args:
        base (T): The object the patch starts from.
        patch (Mapping[str, object]): Field names mapped to their new
            values.

    Returns:
        T: The rebuilt object.

    Raises:
        QECXAuthoringError: If the rebuilt object fails its
            construction checks; the construction error is chained as
            the cause, and the offenders tuple is empty because the
            candidate never came into existence.
    """
    try:
        return replace(base, **patch)
    except ValueError as exc:
        raise QECXAuthoringError(
            f"the rebuilt {type(base).__name__} fails its construction checks: {exc}"
        ) from exc


def _object_or_fields[T](target: type[T], obj: T | None, fields: Mapping[str, object]) -> T:
    """Return ``obj``, or a ``target`` built from the supplied fields, rejecting both.

    Args:
        target (type[T]): The dataclass the keyword form constructs.
        obj (T | None): The pre-built instance, or ``None`` in the
            keyword form.
        fields (Mapping[str, object]): Every field keyword of the verb
            mapped to its value; the fields left at the ``_UNSET``
            sentinel are dropped, and the rest are the fields the caller
            supplied.

    Returns:
        T: ``obj`` when it is given, otherwise a ``target`` built from
        the supplied fields; the dataclass's own checks enforce its
        required fields and invariants.

    Raises:
        ValueError: If ``obj`` is given alongside any supplied field.
    """
    supplied = {name: value for name, value in fields.items() if value is not _UNSET}
    if obj is not None and supplied:
        raise ValueError(
            f"pass either a {target.__name__} instance or its fields, not both")
    return obj if obj is not None else target(**supplied)


def _walk_path(value: object, segments: Sequence[str]) -> tuple[Any, bool]:
    """Return the value a path tail addresses from ``value``, and whether it resolved.

    A ``*`` segment projects the remaining tail over a sequence, one
    resolved value per element.

    Args:
        value (object): Object the remaining segments walk from.
        segments (Sequence[str]): Remaining path segments.

    Returns:
        tuple[Any, bool]: The addressed value and whether the walk
        reached it.
    """
    if not segments:
        return value, True
    head, tail = segments[0], segments[1:]
    if head == "*":
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            return None, False
        projected = []
        for item in value:
            resolved, found = _walk_path(item, tail)
            if not found:
                return None, False
            projected.append(resolved)
        return projected, True
    if not hasattr(value, head):
        return None, False
    return _walk_path(getattr(value, head), tail)


def _syndrome_operator_supports(code_data: CodeData, source: SyndromeSource) -> tuple[frozenset[int], ...]:
    """Return the support of each syndrome operator of one source, in row order.

    An operator's support is the set of qubits where it acts: the columns
    holding a nonzero entry of a binary-matrix row, the positions other
    than ``I`` of a Pauli product.

    Args:
        code_data (CodeData): The code carrying the source.
        source (SyndromeSource): A source the code type carries.

    Returns:
        tuple[frozenset[int], ...]: One support per syndrome operator.
    """
    # The source's value is the name of the code field its checks come from.
    operators = getattr(code_data, source.value)
    return tuple(
        frozenset(j for j, pauli in enumerate(operator) if pauli != "I")
        if isinstance(operator, PauliProductOperator)
        else frozenset(j for j, bit in enumerate(operator) if bit)
        for operator in operators
    )


class _ReferrerIndex:
    """Reverse-reference index over the document's object graph.

    Maps each registered model object to the set of objects referencing
    it, maintained incrementally at registration and by the cascade
    engine; powers cascade-closure computation and the referrer checks
    that make removal raise while a node is still referenced.
    """

    def __init__(self) -> None:
        """Start an empty index."""
        # Model objects compare by value, so the index keys on identity and
        # holds the referent itself to keep that identity alive.
        self._referents: dict[int, object] = {}
        self._referrers: dict[int, list[object]] = {}

    def record(self, referent: object, referrer: object) -> None:
        """Record that ``referrer`` references ``referent``.

        Args:
            referent (object): The referenced object.
            referrer (object): The object holding the reference.
        """
        key = id(referent)
        self._referents.setdefault(key, referent)
        held = self._referrers.setdefault(key, [])
        if not any(existing is referrer for existing in held):
            held.append(referrer)

    def referrers(self, referent: object) -> tuple[object, ...]:
        """Return the objects referencing ``referent``, in record order.

        Args:
            referent (object): The referenced object.

        Returns:
            tuple[object, ...]: Its referrers; empty when nothing
            references it.
        """
        return tuple(self._referrers.get(id(referent), ()))

    def unrecord(self, referrer: object) -> None:
        """Drop every edge ``referrer`` holds, forgetting referents it leaves unreferenced.

        A referent whose last referrer goes is dropped from the index
        altogether, so the index stops holding it alive and a later
        removal no longer finds it referenced.

        Args:
            referrer (object): The object whose references are dropped.
        """
        for key in list(self._referrers):
            held = [
                existing for existing in self._referrers[key] if existing is not referrer
            ]
            if held:
                self._referrers[key] = held
            else:
                del self._referrers[key]
                self._referents.pop(key, None)

    def rewrite(self, replacements: Mapping[int, object]) -> None:
        """Rewrite every recorded referent and referrer a cascade replaced.

        Args:
            replacements (Mapping[int, object]): Rebuilt nodes keyed by
                the identity of the node they replace.
        """
        referents: dict[int, object] = {}
        referrers: dict[int, list[object]] = {}
        for key, referent in self._referents.items():
            rebuilt = replacements.get(key, referent)
            rebuilt_key = id(rebuilt)
            referents[rebuilt_key] = rebuilt
            held = referrers.setdefault(rebuilt_key, [])
            for referrer in self._referrers.get(key, ()):
                rebuilt_referrer = replacements.get(id(referrer), referrer)
                if not any(existing is rebuilt_referrer for existing in held):
                    held.append(rebuilt_referrer)
        self._referents = referents
        self._referrers = referrers

    def copy(self) -> _ReferrerIndex:
        """Return an independent index over the same referents and referrers.

        Returns:
            _ReferrerIndex: The independent copy.
        """
        clone = _ReferrerIndex()
        clone._referents = dict(self._referents)
        clone._referrers = {key: list(held) for key, held in self._referrers.items()}
        return clone


@dataclass(frozen=True, slots=True)
class _CascadeFailure:
    """One registered node an edit's re-checks reject.

    Attributes:
        node (object): The node as the candidate state holds it, which
            fixes the rejection's place in document order.
        blocker (object): The same node under its pre-rebuild identity,
            which is what the exception reports.
        rule (str | None): Identifier of the rule the failing check
            mirrors; ``None`` when it mirrors none.
        reason (str): Message of the failing check.
    """
    node: object
    blocker: object
    rule: str | None
    reason: str


class _CascadeEngine:
    """Atomic rebuild machinery behind the replace, update, and remove methods.

    Computes the referrer closure of an edited node, rebuilds the
    closure bottom-up rewriting references only (content is never
    rewritten), swaps the candidate state in atomically on success,
    migrates externalization hints from replaced nodes to their rebuilt
    counterparts, and reports the rebuilt nodes.
    """

    def __init__(self, document: QECXDocument) -> None:
        """Start an engine over one candidate document.

        Args:
            document (QECXDocument): The candidate document the engine
                rewrites in place; the caller adopts it once every
                check has passed.
        """
        self._document = document
        # Pre-rebuild identity keys the whole cascade: a rebuilt candidate that
        # fails its checks is discarded, so only the node as it stood before the
        # rewrite is reportable.
        self._rebuilt: dict[int, object] = {}
        self._origins: dict[int, object] = {}
        self._closure_rebuilt: list[object] = []
        self._failures: list[_CascadeFailure] = []

    def rewrite(self, old: object, new: object) -> None:
        """Replace one node throughout the document, rebuilding its referrer closure.

        The closure is rebuilt bottom-up, referents before referrers, so
        every referrer sees the rebuilt form of what it references. The
        rebuilt state is swapped into the document in one step, the
        referrer index and the externalization hints included. A
        referrer the rewrite invalidates is collected rather than raised
        on, so :meth:`raise_if_blocked` reports it beside every other
        blocker.

        Args:
            old (object): The registered node being replaced.
            new (object): Its replacement.
        """
        self._record(old, new)
        for referrer in self._closure(old):
            rebuilt = self._rebuild(referrer)
            self._record(referrer, rebuilt)
            if rebuilt is not referrer:
                self._closure_rebuilt.append(rebuilt)
        self._apply()

    def origin(self, node: object) -> object:
        """Return the pre-rebuild identity of a node the cascade may have rebuilt.

        Args:
            node (object): A node of the candidate document.

        Returns:
            object: The node it replaced, or ``node`` itself when the
            cascade left it alone.
        """
        return self._origins.get(id(node), node)

    def rebuilt_nodes(self) -> tuple[object, ...]:
        """Return the referrers the cascade rebuilt, referents before referrers.

        Returns:
            tuple[object, ...]: The rebuilt closure members; empty when
            nothing referenced the replaced node.
        """
        return tuple(self._closure_rebuilt)

    def record_failure(
            self, node: object, blocker: object, rule: str | None, reason: str) -> None:
        """Collect one registered node the edit's re-checks reject.

        The first rejection of a node stands; a later check of the same
        node adds nothing, one node being one offender.

        Args:
            node (object): The node as the candidate state holds it.
            blocker (object): The same node under its pre-rebuild
                identity.
            rule (str | None): Identifier of the rule the failing check
                mirrors.
            reason (str): Message of the failing check.
        """
        if any(recorded.node is node for recorded in self._failures):
            return
        self._failures.append(
            _CascadeFailure(node=node, blocker=blocker, rule=rule, reason=reason))

    def raise_if_blocked(self) -> None:
        """Report every registered node the edit's re-checks rejected, in one exception.

        The re-check is one check of the offenders taxonomy, so all of
        its offenders travel together, in serialized document-section
        then registration order, under the rule the first of them
        mirrors.

        Raises:
            QECXAuthoringError: If any re-check rejected a node.
        """
        if not self._failures:
            return
        order = self._document._document_order()
        blocked = sorted(
            self._failures,
            key=lambda failure: order.get(id(failure.node), len(order)))
        details = "; ".join(
            f"{_node_label(failure.blocker)}: {failure.reason}" for failure in blocked)
        raise QECXAuthoringError(
            f"registered content no longer passes its checks after the edit: {details}",
            rule=blocked[0].rule,
            offenders=tuple(failure.blocker for failure in blocked))

    def _record(self, old: object, new: object) -> None:
        """Record one node's replacement, in both directions.

        Args:
            old (object): The node as it stood before the rewrite.
            new (object): Its rebuilt counterpart.
        """
        if new is old:
            return
        self._rebuilt[id(old)] = new
        self._origins[id(new)] = old

    def _substitute(self, node: object) -> Any:
        """Return the rebuilt counterpart of one node, or the node itself.

        Args:
            node (object): The node to look up.

        Returns:
            Any: Its rebuilt counterpart, or ``node``.
        """
        return self._rebuilt.get(id(node), node)

    def _closure(self, root: object) -> tuple[object, ...]:
        """Return the rebuildable referrer closure of one node, referents before referrers.

        Args:
            root (object): The node being replaced.

        Returns:
            tuple[object, ...]: The referrers to rebuild, each after
            every closure member it references.
        """
        index = self._document._referrer_index
        discovered: dict[int, object] = {id(root): root}
        discovery: dict[int, int] = {id(root): 0}
        depth: dict[int, int] = {id(root): 0}
        edges: list[tuple[int, int]] = []
        queue: list[object] = [root]
        while queue:
            node = queue.pop(0)
            for referrer in index.referrers(node):
                if not isinstance(referrer, _REBUILDABLE_NODES):
                    continue
                key = id(referrer)
                edges.append((id(node), key))
                if key not in discovered:
                    discovered[key] = referrer
                    discovery[key] = len(discovery)
                    depth[key] = 0
                    queue.append(referrer)
        # Relaxing the edges settles each node one past the deepest node it
        # references, which is the order the rebuild needs.
        for _ in range(len(discovered)):
            settled = True
            for referent_key, referrer_key in edges:
                deeper = depth[referent_key] + 1
                if deeper > depth[referrer_key]:
                    depth[referrer_key] = deeper
                    settled = False
            if settled:
                break
        members = [node for key, node in discovered.items() if key != id(root)]
        return tuple(sorted(members, key=lambda node: (depth[id(node)], discovery[id(node)])))

    def _rebuild(self, node: object) -> object:
        """Return one closure member rebuilt with its rewritten references.

        Args:
            node (object): The closure member to rebuild.

        Returns:
            object: Its rebuilt counterpart, or ``node`` when none of
            its references was replaced.

        Raises:
            TypeError: If ``node`` is of no rebuildable node kind.
        """
        if isinstance(node, OperationVariant):
            return self._rebuilt_variant(node)
        if isinstance(node, ECCycleVariant):
            return self._rebuilt_cycle(node)
        if isinstance(node, DecoderEntry):
            return self._rebuilt_decoder(node)
        raise TypeError(f"{type(node).__name__} is of no rebuildable node kind")

    def _rebuilt_variant(self, variant: OperationVariant) -> OperationVariant:
        """Return one operation variant with its declaration targets and citations rewritten.

        Args:
            variant (OperationVariant): The variant to rebuild.

        Returns:
            OperationVariant: The rebuilt variant, or ``variant`` when
            it references nothing replaced or a retargeted declaration
            no longer fits its register, which is collected instead.
        """
        registers: dict[QuantumRegister | ClassicalRegister, RegisterDecl] = {}
        changed = False
        for register, decl in variant.registers.items():
            if isinstance(decl, InheritedRegisterDecl):
                target = self._substitute(decl.target)
                if target is not decl.target:
                    decl = replace(decl, target=target)
                    changed = True
            registers[register] = decl
        references, citations_changed = self._substituted_tuple(variant.references)
        if not (changed or citations_changed):
            return variant
        try:
            self._document._check_retargeted_register_sizes(registers, blocker=variant)
        except QECXAuthoringError as exc:
            # The candidate would not construct, so the variant stays as it is and
            # the edit reports it beside the closure's other blockers.
            self.record_failure(variant, variant, exc.rule, str(exc))
            return variant
        return replace(variant, registers=registers, references=references)

    def _rebuilt_cycle(self, cycle: ECCycleVariant) -> ECCycleVariant:
        """Return one cycle variant with its step measurements and citations rewritten.

        Args:
            cycle (ECCycleVariant): The cycle variant to rebuild.

        Returns:
            ECCycleVariant: The rebuilt variant, or ``cycle`` when it
            references nothing replaced.
        """
        steps: list[Any] = []
        changed = False
        for step in cycle.steps:
            measurement = self._substitute(step.measurement)
            if measurement is not step.measurement:
                step = replace(step, measurement=measurement)
                changed = True
            steps.append(step)
        references, citations_changed = self._substituted_tuple(cycle.references)
        if not (changed or citations_changed):
            return cycle
        return replace(cycle, steps=tuple(steps), references=references)

    def _rebuilt_decoder(self, entry: DecoderEntry) -> DecoderEntry:
        """Return one decoder entry with its override variants rewritten.

        Args:
            entry (DecoderEntry): The decoder entry to rebuild.

        Returns:
            DecoderEntry: The rebuilt entry, or ``entry`` when its
            overrides cite nothing replaced.
        """
        tags: list[DecoderTag] = []
        changed = False
        for tag in entry.tags:
            overrides: dict[Any, Any] = {}
            tag_changed = False
            for variant, by_register in tag.overrides.items():
                rebuilt = self._substitute(variant)
                tag_changed = tag_changed or rebuilt is not variant
                overrides[rebuilt] = by_register
            if tag_changed:
                tag = replace(tag, overrides=overrides)
                changed = True
            tags.append(tag)
        return replace(entry, tags=tuple(tags)) if changed else entry

    def _substituted_tuple(self, items: Sequence[object]) -> tuple[tuple, bool]:
        """Return a sequence with its replaced nodes substituted, and whether any was.

        Args:
            items (Sequence[object]): The sequence to project.

        Returns:
            tuple[tuple, bool]: The projected tuple and whether it
            differs from the input.
        """
        rebuilt = tuple(self._substitute(item) for item in items)
        changed = any(new is not old for new, old in zip(rebuilt, items))
        return rebuilt, changed

    def _apply(self) -> None:
        """Swap the rebuilt state into the document: every section, the index, and the hints.

        Raises:
            QECXAuthoringError: If a placement of a replaced template
                entry no longer fits it.
        """
        document = self._document
        substitute = self._substitute
        document._register_template = self._substituted_template(document._register_template)
        document._operations = MappingProxyType({
            kind: _substituted_operation_set(operation_set, substitute)
            for kind, operation_set in document._operations.items()
        })
        document._error_correction_cycles = _substituted_group(
            document._error_correction_cycles, substitute)
        document._decoder_config = MappingProxyType({
            entry.slug: entry
            for entry in (substitute(stored) for stored in document._decoder_config.values())
        })
        document._qubit_layout = self._substituted_layout(document._qubit_layout)
        document._references = tuple(
            substitute(reference) for reference in document._references)
        document._referrer_index.rewrite(self._rebuilt)
        document._externalization.rewrite(self._rebuilt)

    def _substituted_template(self, template: RegisterTemplate) -> RegisterTemplate:
        """Return the register template with every replaced entry swapped into its tier.

        Args:
            template (RegisterTemplate): The template to project.

        Returns:
            RegisterTemplate: The projected template, or ``template``
            when no entry was replaced.
        """
        per_code_block, tier_globals = template.per_code_block, template.globals
        data_qreg = self._substitute(per_code_block.data_qreg)
        block_ancillas, block_ancillas_changed = self._substituted_entries(
            per_code_block.ancilla_qregs)
        block_cregs, block_cregs_changed = self._substituted_entries(per_code_block.cregs)
        global_ancillas, global_ancillas_changed = self._substituted_entries(
            tier_globals.ancilla_qregs)
        global_cregs, global_cregs_changed = self._substituted_entries(tier_globals.cregs)
        if not (data_qreg is not per_code_block.data_qreg
                or block_ancillas_changed or block_cregs_changed
                or global_ancillas_changed or global_cregs_changed):
            return template
        return RegisterTemplate(
            per_code_block=PerCodeBlockTemplate(
                data_qreg=data_qreg, ancilla_qregs=block_ancillas, cregs=block_cregs),
            globals=GlobalTemplate(ancilla_qregs=global_ancillas, cregs=global_cregs))

    def _substituted_entries(
            self, entries: Mapping[str, RegisterTemplateEntry]
    ) -> tuple[dict[str, RegisterTemplateEntry], bool]:
        """Return one template tier mapping with replaced entries swapped in.

        Args:
            entries (Mapping[str, RegisterTemplateEntry]): The tier
                mapping to project.

        Returns:
            tuple[dict[str, RegisterTemplateEntry], bool]: The
            projected mapping, keyed by each entry's own name, and
            whether it differs from the input.
        """
        rebuilt: dict[str, RegisterTemplateEntry] = {}
        changed = False
        for entry in entries.values():
            replacement = self._substitute(entry)
            changed = changed or replacement is not entry
            rebuilt[replacement.name] = replacement
        return rebuilt, changed

    def _substituted_layout(self, layout: QubitLayout | None) -> QubitLayout | None:
        """Return the layout section re-keyed onto the replaced template entries.

        Args:
            layout (QubitLayout | None): The layout section to project.

        Returns:
            QubitLayout | None: The projected section, or ``layout``
            when no placed entry was replaced or a placement no longer
            fits the entry that replaced its key, which is collected
            instead.
        """
        if layout is None:
            return None
        placements: dict[RegisterTemplateEntry, Any] = {}
        changed = False
        blocked = False
        for entry, placement in layout.qubit_placement.items():
            rebuilt = self._substitute(entry)
            if rebuilt is not entry:
                changed = True
                try:
                    # A placement is not itself rebuilt, so it is both the blocker
                    # and its own pre-rebuild identity.
                    self._document._check_placement_length(rebuilt, placement)
                except QECXAuthoringError as exc:
                    self.record_failure(placement, placement, exc.rule, str(exc))
                    blocked = True
            placements[rebuilt] = placement
        if blocked or not changed:
            # A rejected re-key would not construct, and the edit raises regardless.
            return layout
        return replace(layout, qubit_placement=placements)


class _HintView(Mapping[_ExternalizableElement, Mapping[str, str | bool]]):
    """Read-only mapping of hinted elements to their payload hints, addressed by identity.

    Model objects compare by value, and the sections holding mapping
    fields are unhashable, so the view looks its keys up by identity
    rather than by hash.
    """

    def __init__(
            self,
            entries: Sequence[tuple[_ExternalizableElement, Mapping[str, str | bool]]],
    ) -> None:
        """Hold the hinted elements with their payload hints, in record order.

        Args:
            entries (Sequence[tuple[_ExternalizableElement, Mapping[str, str | bool]]]):
                Each hinted element with its payload hints.
        """
        self._entries = tuple(entries)

    def __getitem__(self, key: object) -> Mapping[str, str | bool]:
        """Return the payload hints recorded for one element.

        Args:
            key (object): The element to look up.

        Returns:
            Mapping[str, str | bool]: Its hints, by payload name.

        Raises:
            KeyError: If the view holds no hints for ``key``.
        """
        for element, payloads in self._entries:
            if element is key:
                return payloads
        raise KeyError(key)

    def __iter__(self) -> Iterator[_ExternalizableElement]:
        """Iterate over the hinted elements, in record order.

        Returns:
            Iterator[_ExternalizableElement]: The hinted elements.
        """
        return (element for element, _ in self._entries)

    def __len__(self) -> int:
        """Return the number of hinted elements.

        Returns:
            int: The element count.
        """
        return len(self._entries)

    def __repr__(self) -> str:
        """Return the view's elements with their hints.

        Returns:
            str: The representation string.
        """
        pairs = ", ".join(
            f"{element!r}: {dict(payloads)!r}" for element, payloads in self._entries)
        return f"{type(self).__name__}({{{pairs}}})"


class _ExternalizationRegistry:
    """Externalization hints of the document's externalizable elements.

    Maps each hinted element to the hints of its payloads: per payload,
    the archive member path it was loaded from, or the boolean an
    author supplied. Preserve-mode saving keeps hinted layouts; the
    document's ``externalized`` accessor is the registry's read-only
    view.
    """

    def __init__(self) -> None:
        """Start an empty registry."""
        # Model objects compare by value, so the registry keys on identity and
        # holds the element itself to keep that identity alive.
        self._hints: dict[int, tuple[object, dict[str, str | bool]]] = {}

    def record(self, element: object, payload: str, hint: str | bool) -> None:
        """Record ``hint`` for one payload of ``element``, replacing any previous hint.

        Args:
            element (object): The externalizable element.
            payload (str): Name of the element's payload.
            hint (str | bool): Archive member path, or the author's
                boolean.
        """
        _, payloads = self._hints.setdefault(id(element), (element, {}))
        payloads[payload] = hint

    def clear(self, element: object, payload: str) -> None:
        """Drop the hint recorded for one payload of an element, if it carries one.

        Args:
            element (object): The hinted element.
            payload (str): Name of the element's payload.
        """
        entry = self._hints.get(id(element))
        if entry is None:
            return
        entry[1].pop(payload, None)
        if not entry[1]:
            self.forget(element)

    def forget(self, element: object) -> None:
        """Drop every hint recorded for one element.

        Args:
            element (object): The element leaving the document.
        """
        self._hints.pop(id(element), None)

    def payloads(self, element: object) -> Mapping[str, str | bool]:
        """Return the hints recorded for one element, in record order.

        Args:
            element (object): The element to look up.

        Returns:
            Mapping[str, str | bool]: A read-only view of the element's
            hints, by payload name; empty for an unhinted element.
        """
        entry = self._hints.get(id(element))
        return MappingProxyType({} if entry is None else dict(entry[1]))

    def rewrite(self, replacements: Mapping[int, object]) -> None:
        """Move the hints of replaced elements onto their rebuilt counterparts.

        Args:
            replacements (Mapping[int, object]): Rebuilt nodes keyed by
                the identity of the node they replace.
        """
        self._hints = {
            id(replacements.get(key, element)): (replacements.get(key, element), payloads)
            for key, (element, payloads) in self._hints.items()
        }

    def entries(self) -> _HintView:
        """Return the hinted elements mapped to their payload hints, in record order.

        Returns:
            _HintView: A read-only view of the recorded hints,
            read-only at both levels.
        """
        return _HintView([
            (element, MappingProxyType(dict(payloads)))
            for element, payloads in self._hints.values()
        ])

    def copy(self) -> _ExternalizationRegistry:
        """Return an independent registry holding the same hints.

        Returns:
            _ExternalizationRegistry: The independent copy.
        """
        clone = _ExternalizationRegistry()
        clone._hints = {
            key: (element, dict(payloads))
            for key, (element, payloads) in self._hints.items()
        }
        return clone


class QECXDocument:
    """Single mutable, typed representation of a QECX document.

    The document is the one mutable object of the model: every model
    object it stores (code data, template entries, operation variants,
    cycles, decoders, references, layout, properties) is frozen, valid
    by construction, and registered and returned by identity. Accessors
    return the stored objects themselves, mapping-valued accessors as
    read-only views; only circuits are returned as copies. Authoring
    follows the document's dependency order: anything a registration
    references (template entries, syndrome-measurement variants,
    decoder slugs, citation keys) must already be registered, and every
    registration and edit rejects atomically, so the document is
    reference-consistent after every call.

    Validation runs in three tiers. Construction checks live on the
    model classes; every registration and editing method runs targeted
    context checks over exactly the objects it touches (its cascade
    closure) and raises :class:`QECXAuthoringError` at the offending
    call, leaving the document untouched; and the full document-level
    rule engine runs at the three document-validation points
    (:meth:`load`, :meth:`validate`, :meth:`save`), where it is
    authoritative over every typed check. Completeness requirements
    run only at the document-validation points, so a mid-authoring
    document accepts edits freely; :meth:`missing` previews them.

    The ``replace_`` methods cascade-rewrite the closure of referrers
    of the replaced node (references only, never content: a variant's
    internals are content and changing them means replacing the
    variant) and return the new node. After a replace, author-held
    variables for the replaced node and its rebuilt referrers are stale
    by design; re-read them from the document. The ``remove_`` methods
    raise while the removed node is still referenced.

    Examples:
        ::

            code = CSSCodeData(n=7, k=1, d=3, H_X=..., H_Z=...,
                               logical_operators_X=..., logical_operators_Z=...)
            doc = QECXDocument(code, code_name="steane_7_1_3")
            # The data-register entry (size 7) is auto-seeded from code.n.

            syn_entry = RegisterTemplateEntry(
                "syndrome", 3, purpose=RegisterPurpose.SYNDROME)
            doc.add_ancilla_register_template(syn_entry)

            synd = SyndromeMeasurementVariant(name="x_only", circuit=..., ...)
            doc.add_operation(synd)             # first in its group: the default
            doc.add_error_correction_cycle_variant(ECCycleVariant(
                name="standard",
                steps=(ECCycleStep(measurement=synd, repeat=ref(code).d),),
                fault_tolerant=True,
            ))

            doc.syndrome_measurements.variants  # {"x_only": synd}
            synd2 = doc.replace_operation(
                synd, replace(synd, description="weight-3 X checks"))
            # synd and the cycle step referencing it are stale; re-read from doc.

            doc.missing()                       # previews any unmet completeness requirements
            # register the operations and decoder the preview still lists, then:
            doc.save("steane_7_1_3.qecx", layout="auto")
    """

    # Construction and loading

    @beartype
    def __init__(self, code_data: CodeData, *, code_name: str | None = None) -> None:
        """Start a document whose code section is ``code_data``.

        The data-register entry is seeded into the register
        template automatically with size ``code_data.n``; it needs no
        declaration. :meth:`replace_code_data` and
        :meth:`update_code_data` change the code section later.

        Args:
            code_data (CodeData): Code definition anchoring the
                document.
            code_name (str | None): Human-readable code name stamped
                into the code section; ``None`` leaves it unnamed.
        """
        self._code_data: CodeData = code_data
        self._code_name: str | None = code_name
        self._register_template: RegisterTemplate = RegisterTemplate(
            per_code_block=PerCodeBlockTemplate(
                data_qreg=RegisterTemplateEntry(
                    RESERVED_DATA_QREG_KEY, self._code_data.n, RegisterPurpose.LOGICAL_DATA),
                ancilla_qregs={}, cregs={}),
            globals=GlobalTemplate())
        self._operations: Mapping[str, OperationSet] = MappingProxyType({
            operation_set.operations_key: (
                SyndromeMeasurementSet(variants={}, default=None)
                if operation_set is SyndromeMeasurementSet else operation_set(entries={})
            )
            for _, operation_set in _VARIANT_SET_CLASSES
        })
        self._error_correction_cycles: VariantGroup[ECCycleVariant] = VariantGroup(
            variants={}, default=None)
        self._decoder_config: Mapping[str, DecoderEntry] = MappingProxyType({})
        self._qubit_layout: QubitLayout | None = None
        self._properties: Properties | None = None
        self._references: tuple[Reference, ...] = ()
        self._referrer_index = _ReferrerIndex()
        self._externalization = _ExternalizationRegistry()

    @classmethod
    @beartype
    def load(cls, source: str | Path | BinaryIO | BufferedIOBase, *, validate: bool = True) -> QECXDocument:
        """Load a QECX document and return its typed representation.

        Loading validates first and parses second: the resolved
        document dict runs through the full rule engine, then a
        two-pass graph reconstruction builds the typed object graph,
        so every stored reference resolves to a registered object.
        Error-severity findings abort the load; each warning-severity
        finding is emitted as a Python warning. Variants created by
        loading retain their stored circuit text (``source_qasm``) and
        re-save it byte for byte, while a copy of one made with
        ``dataclasses.replace`` saves its own circuit; every payload of the loaded content records
        where it sat, so a later :meth:`save` reproduces the layout.
        The container form is detected from content.

        A document whose top-level ``required_features`` is present but
        not a list of strings, or names a format feature this package
        does not know, fails to load whatever ``validate`` says; the
        exception class depends on ``validate``, as listed below.
        :func:`load_qecx` with ``validate=False`` reads such a document
        into a dict-level :class:`QECXFile`, for display.

        Args:
            source (str | Path | BinaryIO | BufferedIOBase): Path to the file, or a
                readable binary stream such as an open file or an
                ``io.BytesIO``; an anonymous stream is recorded
                under a placeholder source label.
            validate (bool): If ``True`` (default), run the full rule
                engine on the resolved document and raise
                :class:`QECXValidationFailedError` on any error-severity
                findings. If ``False``, skip that document-level check,
                loading a document that breaks cross-object or semantic
                rules so it can be inspected and repaired. Per-object
                construction, reference resolution and the check of
                ``required_features`` always apply, so a document that
                is not structurally constructible, that carries an
                unresolvable reference, or whose ``required_features``
                is present but not a list of strings or names a format
                feature this package does not know, still fails to load;
                inspect those through the dict-level ``validate_qecx``
                path. An unresolvable reference is repaired by a
                dict-level edit: correct the reference
                :func:`validate_qecx` names, then re-enter through
                :meth:`from_dict`.

        Returns:
            QECXDocument: The loaded document.

        Raises:
            FileNotFoundError: If ``source`` names a file that does not
                exist.
            QECXLoadError: If the bytes cannot be parsed, an archive
                reference cannot be resolved, or the resolved document
                cannot be reconstructed into typed objects (a field of
                the wrong type or an invalid value, or a reference that
                does not resolve). Also if ``validate`` is ``False`` and
                ``required_features`` is present but not a list of
                strings or names a format feature this package does not
                know; the message names each unknown feature.
            QECXValidationFailedError: If ``validate`` is ``True`` and
                validation produced one or more error-severity
                findings. A ``required_features`` entry naming a format
                feature this package does not know is a
                ``REQUIRED_FEATURES_KNOWN`` finding, and a
                ``required_features`` that is not a list of strings is
                a schema finding.
        """
        content, findings, container, externalized, label = _read_and_resolve_source(source)
        if content is None:
            _raise_for_findings(findings, label)
        return cls._from_data(
            QECXData(
                content=content, source=label, container=container,
                findings=tuple(findings), externalized=externalized),
            validate=validate)

    @classmethod
    @beartype
    def loads(cls, text: str, *, validate: bool = True) -> QECXDocument:
        """Load a QECX document from inline JSON text.

        The text form of :meth:`load`: ``text`` is the inline-container
        JSON of a complete document. Validation, graph reconstruction
        and the check of ``required_features`` behave exactly as in
        :meth:`load`.

        Args:
            text (str): Inline JSON text of a complete document.
            validate (bool): As in :meth:`load`. ``False`` skips the
                document-level rule engine for repair, but per-object
                construction, reference resolution and the check of
                ``required_features`` still apply.

        Returns:
            QECXDocument: The loaded document.

        Raises:
            QECXLoadError: If ``text`` is not parseable JSON, or the
                resolved document cannot be reconstructed into typed
                objects. Also if ``validate`` is ``False`` and
                ``required_features`` is present but not a list of
                strings or names a format feature this package does not
                know; the message names each unknown feature.
            QECXValidationFailedError: If ``validate`` is ``True`` and
                validation produced one or more error-severity
                findings, as in :meth:`load`.
        """
        content, findings = _inline_content(text)
        if content is None:
            _raise_for_findings(findings, _TEXT_SOURCE)
        return cls._from_data(
            QECXData(
                content=content, source=_TEXT_SOURCE, container=_CONTAINER_INLINE,
                findings=(), externalized={}),
            validate=validate)

    @classmethod
    @beartype
    def from_dict(cls, data: dict[str, Any], *, validate: bool = True) -> QECXDocument:
        """Build a typed document from an already-parsed document dict.

        The in-memory entry of the loader family: ``data`` is a fully
        resolved document dict, shaped as :meth:`to_dict` returns it.
        Validation, graph reconstruction and the check of
        ``required_features`` behave exactly as in :meth:`load`;
        ``data`` is never mutated.

        Args:
            data (dict[str, Any]): Fully resolved document dict.
            validate (bool): As in :meth:`load`. ``False`` skips the
                document-level rule engine for repair, but per-object
                construction, reference resolution and the check of
                ``required_features`` still apply.

        Returns:
            QECXDocument: The reconstructed document.

        Raises:
            QECXLoadError: If ``data`` cannot be reconstructed into
                typed objects (a field of the wrong type or an invalid
                value, or a reference that does not resolve). Also if
                ``validate`` is ``False`` and ``required_features`` is
                present but not a list of strings or names a format
                feature this package does not know; the message names
                each unknown feature.
            QECXValidationFailedError: If ``validate`` is ``True`` and
                validation produced one or more error-severity
                findings, as in :meth:`load`.
        """
        return cls._from_data(
            QECXData(
                content=data, source=_DICT_SOURCE, container=_CONTAINER_INLINE,
                findings=(), externalized={}),
            validate=validate)

    @classmethod
    def _from_data(cls, data: QECXData, *, validate: bool) -> QECXDocument:
        """Return the typed document one io transport record carries.

        The shared body of the loading family: reading and resolving
        problems abort the load, the full rule engine runs unless the
        caller opted out, and the resolved content is reconstructed
        into the typed graph.

        Args:
            data (QECXData): The transport record carrying the resolved
                document, its origin, and its container form.
            validate (bool): Run the full rule engine over the resolved
                document before reconstructing it.

        Returns:
            QECXDocument: The loaded document.

        Raises:
            QECXLoadError: If resolving the document reported a
                problem, or the resolved document cannot be
                reconstructed into typed objects.
            QECXValidationFailedError: If ``validate`` is ``True`` and
                validation produced one or more error-severity
                findings.
        """
        _raise_for_findings(data.findings, data.source)
        if validate:
            _run_validation(data)
        try:
            return cls._reconstruct(data)
        except _RECONSTRUCTION_ERRORS as exc:
            raise QECXLoadError(
                f"{data.source}: the document does not reconstruct into typed objects: {exc}"
            ) from exc

    @classmethod
    def _reconstruct(cls, data: QECXData) -> QECXDocument:
        """Return the typed document a resolved document dict describes.

        Every stored reference is resolved to the object it names, so
        the returned document holds the same object graph an authored
        one does, and every payload of the loaded content records
        where it sat. A document whose ``required_features`` is malformed
        or names an unknown format feature is refused.

        Args:
            data (QECXData): The transport record carrying the resolved
                document and its externalization layout.

        Returns:
            QECXDocument: The reconstructed document.

        Raises:
            KeyError: If a stored reference resolves to no object.
            AttributeError: If a stored section carries a value whose
                shape supports no field access.
            TypeError: If a stored field carries a value of a type the
                typed model does not admit.
            ValueError: If a stored field carries an invalid value.
            BeartypeCallHintViolation: If a stored field fails a model
                constructor's runtime type check.
        """
        content = data.content
        _refuse_unreadable_required_features(content)
        code_dict = content["code"]
        document = cls(_code_data_from_dict(code_dict), code_name=code_dict.get("name"))
        template = _register_template_from_dict(content["register_template"])
        document._register_template = template
        document._references = _references_from_dict(content.get("properties", {}))
        bibliography = {reference.key: reference for reference in document._references}
        variants = _operation_variants(
            content.get("operations", {}), template=template, bibliography=bibliography)
        for parsed in variants:
            document._register_operation(parsed.variant, make_default=parsed.make_default)
            document._register_citations(parsed.variant.references, citer=parsed.variant)
            document._record_variant_referrers(parsed.variant)
        syndrome_variants = {
            parsed.variant.name: parsed.variant for parsed in variants
            if isinstance(parsed.variant, SyndromeMeasurementVariant)
        }
        for cycle, make_default in _ec_cycle_variants(
                content.get("error_correction_cycle", {}),
                syndrome_variants=syndrome_variants, bibliography=bibliography):
            document._error_correction_cycles = _extended_group(
                document._error_correction_cycles, cycle, make_default=make_default)
            document._register_citations(cycle.references, citer=cycle)
            document._record_cycle_referrers(cycle)
        for decoder in _decoder_entries(
                content.get("decoder_config", {}), syndrome_variants=syndrome_variants):
            document._decoder_config = MappingProxyType(
                {**document._decoder_config, decoder.slug: decoder})
            document._record_decoder_referrers(decoder)
        layout = content.get("qubit_layout")
        if layout is not None:
            document._qubit_layout = _qubit_layout_from_dict(layout, template=template)
            for entry, placement in document._qubit_layout.qubit_placement.items():
                document._referrer_index.record(entry, placement)
        properties = content.get("properties")
        if properties is not None:
            document._properties = _properties_from_dict(properties)
        _record_dispositions(document, content, data.externalized)
        return document

    def copy(self) -> QECXDocument:
        """Return an independent document holding the same content.

        The branching entry point: the copy shares the frozen model
        objects with the original (structural sharing), but
        registrations and edits on either never affect the other.
        Externalization hints and retained circuit text carry over, so
        both documents preserve their loaded layout at save time.

        Returns:
            QECXDocument: An independent document with equal content.
        """
        clone = QECXDocument(self._code_data, code_name=self._code_name)
        clone._register_template = self._register_template
        clone._operations = self._operations
        clone._error_correction_cycles = self._error_correction_cycles
        clone._decoder_config = self._decoder_config
        clone._qubit_layout = self._qubit_layout
        clone._properties = self._properties
        clone._references = self._references
        clone._referrer_index = self._referrer_index.copy()
        clone._externalization = self._externalization.copy()
        return clone

    def __eq__(self, other: object) -> bool:
        """Compare two documents by content, independent of container.

        Two documents are equal when their code sections (the code
        name included), register templates, operation groups (their
        keys, group defaults, and registration order included),
        error-correction cycles, decoders, bibliographies (order
        included), layouts, and properties are equal. Externalization
        hints and retained circuit text (``source_qasm``) take no part
        in the comparison, so a document and its re-saved form compare
        equal across container forms.

        Args:
            other (object): The object to compare against.

        Returns:
            bool: ``True`` when ``other`` is a document with equal
            content; ``NotImplemented`` when ``other`` is not a
            document, deferring to the reflected comparison.
        """
        if not isinstance(other, QECXDocument):
            return NotImplemented
        return self._content_key() == other._content_key()

    # The document is mutable; hashing it would be unsound.
    __hash__ = None

    def __repr__(self) -> str:
        """Return a concise developer representation of the document.

        Names the class, the code name, and headline counts of the
        registered content.

        Returns:
            str: The representation string.
        """
        variants = sum(
            len(group) for group in self._registered_groups()
        )
        return (
            f"{type(self).__name__}(code_name={self._code_name!r}, "
            f"template_entries={len(self._template_entries())}, "
            f"operation_variants={variants}, "
            f"error_correction_cycles={len(self._error_correction_cycles)}, "
            f"decoders={len(self._decoder_config)}, "
            f"references={len(self._references)})"
        )

    # Accessors

    @property
    def code_name(self) -> str | None:
        """The code name, or ``None`` if no name is set."""
        return self._code_name

    @property
    def code_data(self) -> CodeData:
        """The algebraic code data."""
        return self._code_data

    @property
    def code_type(self) -> str:
        """The declared code type."""
        return type(self._code_data).code_type

    @property
    def register_template(self) -> RegisterTemplate:
        """The register template composed of the per-block and global tiers."""
        return self._register_template

    @property
    def data_qreg(self) -> RegisterTemplateEntry:
        """The auto-seeded data-register template entry.

        Shortcut for the per-code-block tier's data-register entry; its
        size tracks the code's physical-qubit count.
        """
        return self._register_template.per_code_block.data_qreg

    @beartype
    def template_entry(self, name: str) -> RegisterTemplateEntry:
        """Return the template entry registered under ``name``.

        Looks across both template tiers, the auto-seeded data-register
        entry included; template names are unique across tiers, so the
        name identifies the entry.

        Args:
            name (str): Register name of the entry.

        Returns:
            RegisterTemplateEntry: The registered entry.

        Raises:
            KeyError: If no template entry is named ``name``.
        """
        entries = self._template_entries()
        if name not in entries:
            raise KeyError(f"no template entry is named {name!r}")
        return entries[name]

    @beartype
    def emit_data_register(self) -> QuantumRegister:
        """Return the data quantum register built from its template entry.

        The document holds exactly one data register; its ``size`` and
        ``name`` come from the auto-seeded data-register template entry.

        Returns:
            QuantumRegister: The data register built from the entry's
                ``size`` and ``name``.
        """
        return QuantumRegister(self.data_qreg.size, self.data_qreg.name)

    @beartype
    def emit_ancilla_register(self, register: str | RegisterTemplateEntry) -> QuantumRegister:
        """Return the ancilla quantum register identified by ``register``.

        Resolves the register's name (``register`` when a ``str``, else its
        ``name``), looks it up among the ancilla register templates across
        both tiers, and builds the qiskit register from the registered entry.

        Args:
            register (str | RegisterTemplateEntry): The register's name, or
                its template entry.

        Returns:
            QuantumRegister: The register built from the registered entry's
                ``size`` and ``name``.

        Raises:
            KeyError: If no ancilla register template carries the resolved
                name, including when it names a register of another kind (the
                entry form resolves via its name, so the same ``KeyError``
                applies).
            ValueError: If the supplied ``RegisterTemplateEntry``'s name is
                registered but the entry does not equal the registered one (a
                stale or foreign entry is not silently accepted).
        """
        name = register if isinstance(register, str) else register.name
        entry = self._registered_entry(name, classical=False)
        if isinstance(register, RegisterTemplateEntry) and register != entry:
            raise ValueError(
                f"ancilla register {name!r} does not equal the registered entry")
        return QuantumRegister(entry.size, entry.name)

    @beartype
    def emit_classical_register(self, register: str | RegisterTemplateEntry) -> ClassicalRegister:
        """Return the classical register identified by ``register``.

        Resolves the register's name (``register`` when a ``str``, else its
        ``name``), looks it up among the classical register templates across
        both tiers, and builds the qiskit register from the registered entry.

        Args:
            register (str | RegisterTemplateEntry): The register's name, or
                its template entry.

        Returns:
            ClassicalRegister: The register built from the registered entry's
                ``size`` and ``name``.

        Raises:
            KeyError: If no classical register template carries the resolved
                name, including when it names a register of another kind (the
                entry form resolves via its name, so the same ``KeyError``
                applies).
            ValueError: If the supplied ``RegisterTemplateEntry``'s name is
                registered but the entry does not equal the registered one (a
                stale or foreign entry is not silently accepted).
        """
        name = register if isinstance(register, str) else register.name
        entry = self._registered_entry(name, classical=True)
        if isinstance(register, RegisterTemplateEntry) and register != entry:
            raise ValueError(
                f"classical register {name!r} does not equal the registered entry")
        return ClassicalRegister(entry.size, entry.name)

    def _registered_entry(self, name: str, *, classical: bool) -> RegisterTemplateEntry:
        """Return the registered ancilla or classical entry named ``name``.

        Searches the per-code-block tier before the global tier for an entry
        of the requested kind, so only a register of that kind resolves.

        Args:
            name (str): Register name of the entry.
            classical (bool): Search the classical ``cregs`` mappings when
                true, the ancilla ``ancilla_qregs`` mappings otherwise.

        Returns:
            RegisterTemplateEntry: The registered entry of that kind.

        Raises:
            KeyError: If no entry of the requested kind carries ``name``.
        """
        template = self._register_template
        for tier in (template.per_code_block, template.globals):
            mapping = tier.cregs if classical else tier.ancilla_qregs
            if name in mapping:
                return mapping[name]
        kind = "classical" if classical else "ancilla"
        raise KeyError(f"no {kind} register template named {name!r}")

    @property
    def operations(self) -> Mapping[str, OperationSet]:
        """The operation sets, keyed by each set's ``operations_key``.

        One entry per operation type, each an
        :class:`~qecx.model.operations.OperationSet` holding that type's
        variants.
        """
        return self._operations

    @property
    def state_preparations(self) -> StatePreparationSet:
        """State-preparation variants grouped by target logical state."""
        return self._operations[StatePreparationSet.operations_key]

    @property
    def resets(self) -> ResetSet:
        """Reset variants grouped by target logical state."""
        return self._operations[ResetSet.operations_key]

    @property
    def data_measurements(self) -> DataMeasurementSet:
        """Data-measurement variants grouped by measurement basis."""
        return self._operations[DataMeasurementSet.operations_key]

    @property
    def syndrome_measurements(self) -> SyndromeMeasurementSet:
        """The single group of syndrome-measurement variants."""
        return self._operations[SyndromeMeasurementSet.operations_key]

    @property
    def logical_gates(self) -> LogicalGateSet:
        """Logical-gate variants addressed by gate name and operand signature.

        Resolve a gate name and operand signature to a single variant
        with :meth:`LogicalGateSet.find <qecx.model.operations.LogicalGateSet.find>`.
        """
        return self._operations[LogicalGateSet.operations_key]

    @property
    def logical_measurements(self) -> LogicalMeasurementSet:
        """Logical-measurement variants addressed by observable and operand signature.

        Resolve an observable and operand signature to a single variant
        with :meth:`LogicalMeasurementSet.find <qecx.model.operations.LogicalMeasurementSet.find>`.
        """
        return self._operations[LogicalMeasurementSet.operations_key]

    @property
    def error_correction_cycles(self) -> VariantGroup[ECCycleVariant]:
        """The error-correction-cycle variants."""
        return self._error_correction_cycles

    @property
    def decoder_config(self) -> Mapping[str, DecoderEntry]:
        """Decoder configuration declarations keyed by slug, in registration order."""
        return self._decoder_config

    @property
    def qubit_layout(self) -> QubitLayout | None:
        """The layout section, or ``None`` while unset."""
        return self._qubit_layout

    @property
    def properties(self) -> Properties | None:
        """The provenance-metadata section, or ``None`` while unset."""
        return self._properties

    @property
    def references(self) -> tuple[Reference, ...]:
        """The bibliography, in registration order."""
        return self._references

    # Registration

    @overload
    def add_ancilla_register_template(
            self, entry: RegisterTemplateEntry, *,
            scope: Literal["block", "global"] = "block") -> RegisterTemplateEntry:
        ...

    @overload
    def add_ancilla_register_template(
            self, *, name: str, size: int, purpose: RegisterPurpose | None = None,
            purpose_description: str | None = None,
            scope: Literal["block", "global"] = "block") -> RegisterTemplateEntry:
        ...

    @beartype
    def add_ancilla_register_template(
            self, entry: RegisterTemplateEntry | None = None, *,
            name: str | _Unset = _UNSET, size: int | _Unset = _UNSET,
            purpose: RegisterPurpose | None | _Unset = _UNSET,
            purpose_description: str | None | _Unset = _UNSET,
            scope: Literal["block", "global"] = "block") -> RegisterTemplateEntry:
        """Register a persistent ancilla quantum-register declaration.

        Accepts either a pre-built :class:`RegisterTemplateEntry` or its
        fields as keywords. The registered entry becomes available for
        operation variants to inherit as a declaration target. A
        block-scoped entry is instantiated once per code block; a global
        entry exists once, shared across blocks.

        Args:
            entry (RegisterTemplateEntry | None): Entry to register, or
                ``None`` when the fields are passed as keywords.
            name (str): Register name, in the keyword form.
            size (int): Number of qubits, in the keyword form.
            purpose (RegisterPurpose | None): Purpose classification, in
                the keyword form.
            purpose_description (str | None): Free-form purpose
                description, in the keyword form.
            scope (Literal["block", "global"]): The template tier the
                entry joins.

        Returns:
            RegisterTemplateEntry: The registered entry.

        Raises:
            ValueError: If ``entry`` is given alongside any field
                keyword.
            QECXAuthoringError: If the entry's name is already declared
                anywhere in the template (the automatically seeded data
                register included); or if the entry's purpose is not
                valid for an ancilla register.
        """
        entry = _object_or_fields(RegisterTemplateEntry, entry, {
            "name": name, "size": size, "purpose": purpose,
            "purpose_description": purpose_description})
        self._check_template_name_unique(entry)
        self._check_template_purpose(entry, TEMPLATE_ANCILLA_PURPOSES, "an ancilla register")
        self._register_template = self._template_with(entry, scope=scope, classical=False)
        return self.template_entry(entry.name)

    @overload
    def add_classical_register_template(
            self, entry: RegisterTemplateEntry, *,
            scope: Literal["block", "global"] = "block") -> RegisterTemplateEntry:
        ...

    @overload
    def add_classical_register_template(
            self, *, name: str, size: int, purpose: RegisterPurpose | None = None,
            purpose_description: str | None = None,
            scope: Literal["block", "global"] = "block") -> RegisterTemplateEntry:
        ...

    @beartype
    def add_classical_register_template(
            self, entry: RegisterTemplateEntry | None = None, *,
            name: str | _Unset = _UNSET, size: int | _Unset = _UNSET,
            purpose: RegisterPurpose | None | _Unset = _UNSET,
            purpose_description: str | None | _Unset = _UNSET,
            scope: Literal["block", "global"] = "block") -> RegisterTemplateEntry:
        """Register a persistent classical-register declaration.

        Accepts either a pre-built :class:`RegisterTemplateEntry` or its
        fields as keywords. The registered entry declares classical
        state retained and reused across operation invocations. A
        block-scoped entry is instantiated once per code block; a global
        entry exists once, shared across blocks.

        Args:
            entry (RegisterTemplateEntry | None): Entry to register, or
                ``None`` when the fields are passed as keywords.
            name (str): Register name, in the keyword form.
            size (int): Number of classical bits, in the keyword form.
            purpose (RegisterPurpose | None): Purpose classification, in
                the keyword form.
            purpose_description (str | None): Free-form purpose
                description, in the keyword form.
            scope (Literal["block", "global"]): The template tier the
                entry joins.

        Returns:
            RegisterTemplateEntry: The registered entry.

        Raises:
            ValueError: If ``entry`` is given alongside any field
                keyword.
            QECXAuthoringError: If the entry's name is already declared
                anywhere in the template (the automatically seeded data
                register included); or if the entry's purpose is not
                valid for a classical register.
        """
        entry = _object_or_fields(RegisterTemplateEntry, entry, {
            "name": name, "size": size, "purpose": purpose,
            "purpose_description": purpose_description})
        self._check_template_name_unique(entry)
        self._check_template_purpose(entry, TEMPLATE_CREG_PURPOSES, "a classical register")
        self._register_template = self._template_with(entry, scope=scope, classical=True)
        return self.template_entry(entry.name)

    @beartype
    def add_operation(
            self, variant: OperationVariant, *,
            make_default: bool = False,
            externalize: bool | None = None) -> OperationVariant:
        """Register an operation variant under its derived group.

        One method for all operation kinds: the variant's own key
        fields (target state, measurement basis, gate or observable
        with operand tuple, or membership in the single
        syndrome-measurement group) derive the group it registers
        under. The first variant registered in a group becomes the
        group default. Citations follow the register-if-new,
        verify-if-known rule: a cited reference with a new key joins
        the bibliography, one with a known key must equal the stored
        entry.

        Args:
            variant (OperationVariant): The variant to register: an
                instance of one of the kind classes.
            make_default (bool): Make this variant the group default;
                ``False`` never unsets an existing default.
            externalize (bool | None): Hint deciding whether the
                variant's stored circuit text becomes a separate
                archive member when the document is saved;
                ``None`` defers to the save-time layout mode.

        Returns:
            OperationVariant: ``variant``, now the registered variant of
            its group.

        Raises:
            QECXAuthoringError: If the variant's group already holds a
                variant with its name; if an inherited declaration's
                target is not a registered template entry; if a
                state-preparation, reset, or data-measurement variant
                declares no inherited data register; if a state
                key's length does not equal the code's logical-qubit
                count; if an
                operand addresses a logical qubit at or beyond the
                code's logical-qubit count, or an all-wildcard block's
                operands do not number exactly that count; if a
                data-measurement result register's size does not equal
                the code's physical-qubit count; if a readout
                declaration's source is not valid for the document's
                code type; if a syndrome register's size does not equal
                the number of addressed syndrome operators, or one of
                its indices reaches past its source; if a transversal
                readout register's size does not equal the number of
                qubits it reads, a qubit it reads lies outside the code's
                physical qubits, one of its indices reaches past its
                source, or a declared operator acts on a qubit it does
                not read; if a
                logical-gate or logical-measurement variant resolves to
                the same gate name or observable and the same canonical
                operand signature (operand block ranks and pinned
                logical qubits, operand roles ignored) as a distinct
                already-registered group; or if a citation carries a key
                already registered with different content.
        """
        self._check_variant_name_conflict(variant)
        self._check_variant_content(variant)
        self._check_signature_collision(variant)
        self._check_citation_conflicts(variant.references)
        self._register_operation(variant, make_default=make_default)
        self._register_citations(variant.references, citer=variant)
        self._record_variant_referrers(variant)
        if externalize is not None:
            self._externalization.record(variant, _QASM_PAYLOAD, externalize)
        return variant

    @overload
    def add_error_correction_cycle_variant(
            self, variant: ECCycleVariant, *,
            make_default: bool = False) -> ECCycleVariant:
        ...

    @overload
    def add_error_correction_cycle_variant(
            self, *, name: str, steps: Sequence[ECCycleStep], repeat: int | ScalarRef = 1,
            fault_tolerant: bool | None = None, description: str | None = None,
            references: Sequence[Reference] = (),
            make_default: bool = False) -> ECCycleVariant:
        ...

    @beartype
    def add_error_correction_cycle_variant(
            self, variant: ECCycleVariant | None = None, *,
            name: str | _Unset = _UNSET, steps: Sequence[ECCycleStep] | _Unset = _UNSET,
            repeat: int | ScalarRef | _Unset = _UNSET,
            fault_tolerant: bool | None | _Unset = _UNSET,
            description: str | None | _Unset = _UNSET,
            references: Sequence[Reference] | _Unset = _UNSET,
            make_default: bool = False) -> ECCycleVariant:
        """Register an error-correction-cycle variant.

        Accepts either a pre-built :class:`ECCycleVariant` or its fields
        as keywords. The first variant registered becomes the section
        default. Every step's measurement must be a registered
        syndrome-measurement variant (by identity). Citations follow the
        register-if-new, verify-if-known rule of :meth:`add_operation`.

        Args:
            variant (ECCycleVariant | None): The cycle variant to
                register, or ``None`` when the fields are passed as
                keywords.
            name (str): Variant name, in the keyword form.
            steps (Sequence[ECCycleStep]): Ordered measurement steps, in
                the keyword form.
            repeat (int | ScalarRef): Number of times the step sequence
                repeats, in the keyword form.
            fault_tolerant (bool | None): Fault-tolerance claim, in the
                keyword form.
            description (str | None): Human-readable summary, in the
                keyword form.
            references (Sequence[Reference]): Citations attached to the
                variant, in the keyword form.
            make_default (bool): Make this variant the section default;
                ``False`` never unsets an existing default.

        Returns:
            ECCycleVariant: The registered cycle variant.

        Raises:
            ValueError: If ``variant`` is given alongside any field
                keyword.
            QECXAuthoringError: If a cycle variant with the variant's
                name is already registered; if a step's measurement is
                not a registered syndrome-measurement variant; if a
                parametric repeat does not address a positive-integer
                field of the document; or if a citation carries a key
                already registered with different content.
        """
        variant = _object_or_fields(ECCycleVariant, variant, {
            "name": name, "steps": steps, "repeat": repeat,
            "fault_tolerant": fault_tolerant, "description": description,
            "references": references})
        self._check_cycle_name_conflict(variant)
        self._check_cycle_content(variant)
        self._check_citation_conflicts(variant.references)
        self._error_correction_cycles = _extended_group(
            self._error_correction_cycles, variant, make_default=make_default)
        self._register_citations(variant.references, citer=variant)
        self._record_cycle_referrers(variant)
        return self._error_correction_cycles.variants[variant.name]

    @overload
    def add_decoder(self, entry: DecoderEntry) -> DecoderEntry:
        ...

    @overload
    def add_decoder(
            self, *, slug: str, parameters: Mapping[str, object] = ...,
            tags: Sequence[DecoderTag] = ...) -> DecoderEntry:
        ...

    @beartype
    def add_decoder(
            self, entry: DecoderEntry | None = None, *,
            slug: str | _Unset = _UNSET,
            parameters: Mapping[str, object] | _Unset = _UNSET,
            tags: Sequence[DecoderTag] | _Unset = _UNSET) -> DecoderEntry:
        """Register a syndrome-decoder declaration.

        Accepts either a pre-built :class:`DecoderEntry` or its fields
        as keywords. The entry's presence in the document is itself the
        capability declaration. A slug the validator does not recognize
        is accepted; decoder-specific checks then cannot run for it. Tag
        references into the document (override variants and their
        syndrome registers) must already be registered.

        Args:
            entry (DecoderEntry | None): The decoder declaration to
                register, or ``None`` when the fields are passed as
                keywords.
            slug (str): Short decoder name, in the keyword form.
            parameters (Mapping[str, object]): Global decoder settings,
                in the keyword form.
            tags (Sequence[DecoderTag]): Per-detector tags, in the
                keyword form.

        Returns:
            DecoderEntry: The registered decoder entry.

        Raises:
            ValueError: If ``entry`` is given alongside any field
                keyword.
            QECXAuthoringError: If a decoder with the entry's slug is
                already registered; if a tag's source is not a valid
                syndrome source for the document's code type; if a
                tag's literal value list does not match its source's
                syndrome-operator count or its register's size; or if
                an override references a syndrome-measurement variant
                that is not registered, or a classical register that
                variant's ``syndrome_cregs`` does not list.
        """
        entry = _object_or_fields(DecoderEntry, entry, {
            "slug": slug, "parameters": parameters, "tags": tags})
        self._check_decoder_slug_conflict(entry)
        self._check_decoder_tags(entry.tags)
        self._decoder_config = MappingProxyType({**self._decoder_config, entry.slug: entry})
        self._record_decoder_referrers(entry)
        return self._decoder_config[entry.slug]

    @overload
    def add_decoder_tag(self, slug: str, tag: DecoderTag) -> DecoderEntry:
        ...

    @overload
    def add_decoder_tag(
            self, slug: str, *, name: str, by_source: _TagSourceValues = ...,
            overrides: _TagOverrides = ...) -> DecoderEntry:
        ...

    @beartype
    def add_decoder_tag(
            self, slug: str, tag: DecoderTag | None = None, *,
            name: str | _Unset = _UNSET,
            by_source: _TagSourceValues | _Unset = _UNSET,
            overrides: _TagOverrides | _Unset = _UNSET) -> DecoderEntry:
        """Register one per-detector tag on an already-declared decoder.

        Accepts either a pre-built :class:`DecoderTag` or its fields as
        keywords, after the required ``slug``. Convenience form of
        rebuilding the decoder entry: the stored entry is replaced by
        one additionally carrying the tag, which becomes the entry
        registered under ``slug``.

        Args:
            slug (str): Slug of the decoder receiving the tag.
            tag (DecoderTag | None): The tag to attach, or ``None`` when
                the tag's fields are passed as keywords.
            name (str): Tag name, in the keyword form.
            by_source (Mapping[SyndromeSource, ...]): Source-anchored
                values, in the keyword form (see :class:`DecoderTag`).
            overrides (Mapping[SyndromeMeasurementVariant, ...]):
                Per-variant refinements, in the keyword form (see
                :class:`DecoderTag`).

        Returns:
            DecoderEntry: The rebuilt entry, now registered under
            ``slug``.

        Raises:
            ValueError: If ``tag`` is given alongside any field keyword.
            QECXAuthoringError: If ``slug`` is not a registered
                decoder; if the decoder already carries a tag with the
                tag's name; or on any violation of the tag reference
                and length checks of :meth:`add_decoder`.
        """
        tag = _object_or_fields(DecoderTag, tag, {
            "name": name, "by_source": by_source, "overrides": overrides})
        entry = self._decoder_config.get(slug)
        if entry is None:
            raise QECXAuthoringError(f"no decoder is registered under the slug {slug!r}")
        for registered in entry.tags:
            if registered.name == tag.name:
                raise QECXAuthoringError(
                    f"decoder {slug!r} already carries a tag named {tag.name!r}",
                    offenders=(registered,))
        self._check_decoder_tags((tag,))
        rebuilt = DecoderEntry(
            slug=entry.slug, parameters=entry.parameters, tags=(*entry.tags, tag))
        self._decoder_config = MappingProxyType({**self._decoder_config, slug: rebuilt})
        self._referrer_index.unrecord(entry)
        self._record_decoder_referrers(rebuilt)
        return rebuilt

    @overload
    def add_reference(self, ref: Reference) -> Reference:
        ...

    @overload
    def add_reference(
            self, *, key: str, title: str | None = None, doi: str | None = None,
            arxiv: str | None = None, url: str | None = None, note: str | None = None,
            authors: str | None = None, year: int | None = None) -> Reference:
        ...

    @beartype
    def add_reference(
            self, ref: Reference | None = None, *,
            key: str | _Unset = _UNSET, title: str | None | _Unset = _UNSET,
            doi: str | None | _Unset = _UNSET, arxiv: str | None | _Unset = _UNSET,
            url: str | None | _Unset = _UNSET, note: str | None | _Unset = _UNSET,
            authors: str | None | _Unset = _UNSET,
            year: int | None | _Unset = _UNSET) -> Reference:
        """Register a bibliography entry.

        Accepts either a pre-built :class:`Reference` or its fields as
        keywords. Registration order is the document's bibliography
        order; by convention the first registered entry is the primary,
        code-defining reference. Entries may also be registered
        implicitly by the citation-carrying registration methods; use
        this method to control ordering or to register entries no
        variant cites. Registering an entry equal to an already
        registered one is accepted and leaves the bibliography
        unchanged. An equal resubmission is a no-op because a reference
        is identified by its citation key alone under the
        register-if-new, verify-if-known rule; a decoder slug and an
        operation's ``(kind, keys, name)`` are instead unique
        identifiers, so re-registering under one already taken is a
        conflict.

        Args:
            ref (Reference | None): Bibliography entry to register, or
                ``None`` when the fields are passed as keywords.
            key (str): Citation key, in the keyword form.
            title (str | None): Title, in the keyword form.
            doi (str | None): DOI, in the keyword form.
            arxiv (str | None): arXiv identifier, in the keyword form.
            url (str | None): Direct URL, in the keyword form.
            note (str | None): Short note, in the keyword form.
            authors (str | None): Author list, in the keyword form.
            year (int | None): Publication year, in the keyword form.

        Returns:
            Reference: The registered entry; the pre-existing equal one
            on an idempotent resubmission.

        Raises:
            ValueError: If ``ref`` is given alongside any field keyword.
            QECXAuthoringError: If a differing entry with the same key
                is already registered (the message names the key).
        """
        ref = _object_or_fields(Reference, ref, {
            "key": key, "title": title, "doi": doi, "arxiv": arxiv,
            "url": url, "note": note, "authors": authors, "year": year})
        self._check_citation_conflicts((ref,))
        self._register_citations((ref,))
        return next(stored for stored in self._references if stored.key == ref.key)

    # Editing

    @beartype
    def set_qubit_layout(self, layout: QubitLayout | None) -> None:
        """Set the layout section, replacing any previous layout.

        The edit is atomic: on failure the document is untouched.
        ``None`` clears the layout section. The replaced section leaves
        the document, its externalization hints with it;
        :meth:`update_qubit_layout` carries same-named hints over.

        Args:
            layout (QubitLayout | None): The layout section to store;
                ``None`` clears it.

        Raises:
            QECXAuthoringError: If a placement of ``layout`` is keyed
                by a template entry that is not registered.
        """
        if layout is not None:
            self._check_placement_keys(layout)
        previous = self._qubit_layout
        self._qubit_layout = layout
        if previous is not None:
            self._externalization.forget(previous)
            for placement in previous.qubit_placement.values():
                self._referrer_index.unrecord(placement)
        if layout is not None:
            for entry, placement in layout.qubit_placement.items():
                self._referrer_index.record(entry, placement)

    @beartype
    def update_qubit_layout(self, **fields: object) -> QubitLayout:
        """Rewrite named fields of the layout section.

        Convenience patch over :meth:`set_qubit_layout`: unnamed
        fields keep their stored values, and the rebuilt section
        replaces the stored one atomically. Externalization hints of
        payloads the rebuilt section also carries follow it.

        Args:
            **fields (object): ``QubitLayout`` field names mapped to
                their new values.

        Returns:
            QubitLayout: The new layout section object.

        Raises:
            QECXAuthoringError: If a name in ``fields`` is not a
                ``QubitLayout`` field, or on any violation of the
                construction or context checks by the rebuilt section.
        """
        _reject_unknown_fields(QubitLayout, fields)
        base = QubitLayout() if self._qubit_layout is None else self._qubit_layout
        rebuilt = _rebuilt_section(base, fields)
        retired = self._externalization.payloads(base)
        self.set_qubit_layout(rebuilt)
        self._migrate_hints(retired, rebuilt)
        return rebuilt

    @beartype
    def set_qubit_placement(
            self, entry: RegisterTemplateEntry,
            placement: CellPlacement | CoordinatePlacement) -> None:
        """Record where one template entry's qubits or bits sit in the layout.

        Convenience form of rebuilding the layout section: placements
        accumulate per entry, and calling again for the same entry
        replaces that entry's placement only.

        Args:
            entry (RegisterTemplateEntry): Registered template entry
                the placement belongs to.
            placement (CellPlacement | CoordinatePlacement): Where each
                qubit or bit of the entry's register sits.

        Raises:
            QECXAuthoringError: If ``entry`` is not a registered
                template entry; if a cell placement is recorded without
                a stored cell complex; if the placement's number of
                entries does not equal the entry's size; if a cell
                placement addresses an element index out of range for
                its cell type; or if a
                coordinate placement's tuple arity disagrees with the
                stored embedding's dimension.
        """
        self._check_placement_entry_registered(entry)
        self._check_placement_requires_cell_complex(placement)
        self._check_placement_length(entry, placement)
        self._check_placement_cell_range(placement)
        self._check_placement_coordinate_dimension(placement)
        layout = QubitLayout() if self._qubit_layout is None else self._qubit_layout
        previous = self._recorded_placement(entry)
        retired = self._retire_hints(layout)
        self._qubit_layout = replace(
            layout, qubit_placement={**layout.qubit_placement, entry: placement})
        self._migrate_hints(retired, self._qubit_layout)
        if previous is not None and previous is not placement:
            self._referrer_index.unrecord(previous)
        self._referrer_index.record(entry, placement)

    @beartype
    def set_properties(self, props: Properties | None) -> None:
        """Set the properties section, replacing any previous properties.

        ``None`` clears the properties section. The replaced section
        leaves the document, its externalization hints with it;
        :meth:`update_properties` carries same-named hints over.

        Args:
            props (Properties | None): The provenance metadata to
                store; ``None`` clears it.
        """
        if self._properties is not None:
            self._externalization.forget(self._properties)
        self._properties = props

    @beartype
    def update_properties(self, **fields: object) -> Properties:
        """Rewrite named fields of the properties section.

        Convenience patch over :meth:`set_properties`: unnamed
        fields keep their stored values, and the rebuilt section
        replaces the stored one atomically. An unset properties section
        is patched from an empty one. Externalization hints of payloads
        the rebuilt section also carries follow it.

        Args:
            **fields (object): ``Properties`` field names mapped to
                their new values.

        Returns:
            Properties: The new properties section object.

        Raises:
            QECXAuthoringError: If a name in ``fields`` is not a
                ``Properties`` field, or the rebuilt section fails its
                construction checks.
        """
        _reject_unknown_fields(Properties, fields)
        base = Properties() if self._properties is None else self._properties
        rebuilt = _rebuilt_section(base, fields)
        retired = self._externalization.payloads(base)
        self.set_properties(rebuilt)
        self._migrate_hints(retired, rebuilt)
        return rebuilt

    @beartype
    def set_code_name(self, code_name: str | None) -> None:
        """Set the code name, replacing any previous name.

        Args:
            code_name (str | None): The code name to stamp into the
                code section; ``None`` leaves the code unnamed.
        """
        self._code_name = code_name

    @beartype
    def update_code_data(self, **fields: object) -> CodeData:
        """Rewrite named fields of the code-data section within its code class.

        Convenience patch over :meth:`replace_code_data` for same-class
        changes: unnamed fields keep their stored values, and the
        rebuilt code object replaces the stored one atomically. Optional
        authored fields such as the subsystem codes'
        ``declared_H_X`` / ``declared_H_Z`` /
        ``declared_stabilizer_generators`` are ordinary fields, so they
        too are preserved unless named in ``fields``.

        Args:
            **fields (object): Field names of the stored code class
                mapped to their new values.

        Returns:
            CodeData: The new code data object.

        Raises:
            QECXAuthoringError: If a name in ``fields`` is not a field
                of the stored code class, or on any failure of
                :meth:`replace_code_data` for the rebuilt object.
        """
        _reject_unknown_fields(type(self._code_data), fields)
        return self.replace_code_data(_rebuilt_section(self._code_data, fields))

    @beartype
    def replace_code_data(self, new_code_data: CodeData) -> CodeData:
        """Replace the algebraic code data, revalidating its dependents.

        The replacement may change the code class. The auto-seeded
        data-register entry is rebuilt when the physical-qubit count
        changes, cascading into its referrers; everything sized or
        keyed by the code (state keys, operand indices, readout
        sources, readout register sizes, qubits and indices, parametric
        references into the code section)
        is re-checked against the new object. The edit is atomic: on
        failure the document is untouched. The previous code object and
        author-held variables for it go stale. The code name is
        preserved across the replacement; :meth:`set_code_name` changes it.

        Args:
            new_code_data (CodeData): The new code section.

        Returns:
            CodeData: ``new_code_data``, now the stored code section.

        Raises:
            QECXAuthoringError: If registered content is inconsistent
                with ``new_code_data``: a state key length, operand index,
                result-register size, readout source, or readout
                register size, qubit, index or coverage disagrees with
                it, or a parametric
                reference addresses a code field it does not have.
        """
        candidate = self.copy()
        candidate._code_data = new_code_data
        engine = _CascadeEngine(candidate)
        data_qreg = candidate.data_qreg
        if data_qreg.size != new_code_data.n:
            engine.rewrite(data_qreg, replace(data_qreg, size=new_code_data.n))
        candidate._recheck_context(engine, candidate._registered_content())
        engine.raise_if_blocked()
        candidate._migrate_hints(candidate._retire_hints(self._code_data), new_code_data)
        self._adopt(candidate)
        return new_code_data

    @beartype
    def replace_template_entry(
            self, old: RegisterTemplateEntry,
            new: RegisterTemplateEntry) -> RegisterTemplateEntry:
        """Replace a template entry, cascade-rewriting its referrers.

        Every referrer of ``old`` is rebuilt to reference ``new``:
        inherited declarations targeting the entry, the variants
        holding those declarations, the cycle steps and decoder
        overrides referencing those variants, and the entry's recorded
        placement. References are rewritten, content never. The edit is
        atomic: on failure the document is untouched. ``old``, its
        rebuilt referrers, and author-held variables for them go stale;
        re-read them from the document.

        Args:
            old (RegisterTemplateEntry): The registered entry to
                replace.
            new (RegisterTemplateEntry): Its replacement.

        Returns:
            RegisterTemplateEntry: ``new``, now the registered entry.

        Raises:
            QECXAuthoringError: If ``old`` is not a registered template
                entry; if ``old`` is the auto-seeded data-register
                entry, which only :meth:`replace_code_data` rebuilds; or on
                any violation of the registration checks by ``new`` or
                by a rebuilt referrer.
        """
        if self._template_entries().get(old.name) is not old:
            raise QECXAuthoringError(
                f"template entry {old.name!r} is not registered", offenders=(old,))
        if old is self.data_qreg:
            raise QECXAuthoringError(
                f"the automatically seeded {old.name!r} entry is rebuilt only by "
                f"replace_code_data",
                offenders=(old,))
        self._check_template_name_unique(new, exclude=old)
        self._check_template_purpose(new, *self._template_flavor(old))
        candidate = self.copy()
        engine = _CascadeEngine(candidate)
        engine.rewrite(old, new)
        candidate._recheck_context(engine, engine.rebuilt_nodes())
        engine.raise_if_blocked()
        self._adopt(candidate)
        return new

    @beartype
    def replace_operation(
            self, old: OperationVariant, new: OperationVariant) -> OperationVariant:
        """Replace an operation variant, cascade-rewriting its referrers.

        ``new`` passes the same checks as :meth:`add_operation`, and
        its own key fields decide the group it registers under.
        Referrers of ``old`` (cycle steps and decoder overrides, for a
        syndrome-measurement variant) are rebuilt to reference ``new``;
        references are rewritten, content never: the variant's
        internals are exactly what ``new`` supplies. The edit is
        atomic: on failure the document is untouched. ``old``, its
        rebuilt referrers, and author-held variables for them go stale;
        re-read them from the document.

        Args:
            old (OperationVariant): The registered variant to replace.
            new (OperationVariant): Its replacement.

        Returns:
            OperationVariant: ``new``, now the registered variant.

        Raises:
            QECXAuthoringError: If ``old`` is not a registered variant,
                or on any violation of the :meth:`add_operation` checks
                by ``new`` or of the registration checks by a rebuilt
                referrer.
        """
        group = self._group_for(old)
        if group is None or group.variants.get(old.name) is not old:
            raise QECXAuthoringError(
                f"variant {old.name!r} is not the registered variant of its group",
                offenders=(old,))
        self._check_variant_name_conflict(new, exclude=old)
        self._check_variant_content(new)
        self._check_signature_collision(new)
        self._check_citation_conflicts(new.references)
        candidate = self.copy()
        # The cascade transplants the edges into old onto new; the edges out of it
        # go first, because new declares its own targets and citations.
        candidate._referrer_index.unrecord(old)
        # A replacement whose key fields moved leaves old's slot rather than taking it.
        if _operation_slot(new) != _operation_slot(old):
            candidate._evict_operation(old)
            candidate._register_operation(new, make_default=group.default is old)
        engine = _CascadeEngine(candidate)
        engine.rewrite(old, new)
        candidate._recheck_context(engine, engine.rebuilt_nodes())
        engine.raise_if_blocked()
        candidate._record_variant_referrers(new)
        candidate._register_citations(new.references, citer=new)
        self._adopt(candidate)
        return new

    @beartype
    def replace_error_correction_cycle_variant(
            self, old: ECCycleVariant, new: ECCycleVariant) -> ECCycleVariant:
        """Replace an error-correction-cycle variant.

        ``new`` passes the same checks as :meth:`add_error_correction_cycle_variant`.
        The edit is atomic: on failure the document is untouched.
        ``old`` and author-held variables for it go stale; re-read the
        variant from the document.

        Args:
            old (ECCycleVariant): The registered variant to replace.
            new (ECCycleVariant): Its replacement.

        Returns:
            ECCycleVariant: ``new``, now the registered variant.

        Raises:
            QECXAuthoringError: If ``old`` is not a registered cycle
                variant, or on any violation of the
                :meth:`add_error_correction_cycle_variant` checks by ``new``.
        """
        if self._error_correction_cycles.variants.get(old.name) is not old:
            raise QECXAuthoringError(
                f"cycle variant {old.name!r} is not registered", offenders=(old,))
        self._check_cycle_name_conflict(new, exclude=old)
        self._check_cycle_content(new)
        self._check_citation_conflicts(new.references)
        candidate = self.copy()
        # new runs its own steps and carries its own citations, so old's outgoing
        # edges are dropped rather than transplanted.
        candidate._referrer_index.unrecord(old)
        engine = _CascadeEngine(candidate)
        engine.rewrite(old, new)
        engine.raise_if_blocked()
        candidate._record_cycle_referrers(new)
        candidate._register_citations(new.references, citer=new)
        self._adopt(candidate)
        return new

    @beartype
    def replace_decoder(self, slug: str, new: DecoderEntry) -> DecoderEntry:
        """Replace the decoder entry registered under ``slug``.

        ``new`` passes the same checks as :meth:`add_decoder`. The edit
        is atomic: on failure the document is untouched.

        Args:
            slug (str): Slug of the registered entry to replace.
            new (DecoderEntry): Its replacement.

        Returns:
            DecoderEntry: ``new``, now the registered entry.

        Raises:
            QECXAuthoringError: If ``slug`` is not a registered
                decoder; if ``new.slug`` differs from ``slug``; or on
                any violation of the :meth:`add_decoder` checks by
                ``new``.
        """
        registered = self._decoder_config.get(slug)
        if registered is None:
            raise QECXAuthoringError(f"no decoder is registered under the slug {slug!r}")
        if new.slug != slug:
            raise QECXAuthoringError(
                f"the replacement's slug {new.slug!r} differs from the replaced slug "
                f"{slug!r}",
                offenders=(new,))
        self._check_decoder_tags(new.tags)
        self._decoder_config = MappingProxyType({**self._decoder_config, slug: new})
        self._referrer_index.unrecord(registered)
        self._record_decoder_referrers(new)
        return new

    @beartype
    def replace_reference(self, old: Reference, new: Reference) -> Reference:
        """Replace a bibliography entry, cascade-rewriting its citers.

        Every variant citing ``old`` is rebuilt to cite ``new`` in its
        place; the bibliography position is retained. The edit is
        atomic: on failure the document is untouched. ``old``, its
        rebuilt citers, and author-held variables for them go stale;
        re-read them from the document.

        Args:
            old (Reference): The registered entry to replace.
            new (Reference): Its replacement.

        Returns:
            Reference: ``new``, now the registered entry.

        Raises:
            QECXAuthoringError: If ``old`` is not a registered
                bibliography entry, or the key of ``new`` collides with
                an already registered entry other than ``old``.
        """
        if not any(entry is old for entry in self._references):
            raise QECXAuthoringError(
                f"reference {old.key!r} is not a registered bibliography entry",
                offenders=(old,))
        for entry in self._references:
            if entry is not old and entry.key == new.key:
                raise QECXAuthoringError(
                    f"the citation key {new.key!r} is already registered",
                    rule=rules.REF_KEY_UNIQUE, offenders=(entry,))
        candidate = self.copy()
        engine = _CascadeEngine(candidate)
        engine.rewrite(old, new)
        candidate._recheck_context(engine, engine.rebuilt_nodes())
        engine.raise_if_blocked()
        self._adopt(candidate)
        return new

    @beartype
    def remove_template_entry(self, entry: RegisterTemplateEntry) -> None:
        """Remove a template entry that nothing references.

        Removal raises while the entry is referenced by an inherited
        declaration or a recorded placement. The auto-seeded
        data-register entry is structurally required and cannot be
        removed.

        Args:
            entry (RegisterTemplateEntry): The registered entry to
                remove.

        Raises:
            QECXAuthoringError: If ``entry`` is not a registered
                template entry; if it is the auto-seeded data-register
                entry; or if it is still referenced (the message names
                the referrers).
        """
        if self._template_entries().get(entry.name) is not entry:
            raise QECXAuthoringError(
                f"template entry {entry.name!r} is not registered", offenders=(entry,))
        if entry is self.data_qreg:
            raise QECXAuthoringError(
                f"the automatically seeded {entry.name!r} entry is structurally required",
                offenders=(entry,))
        blockers = self._ordered_referrers(entry)
        if blockers:
            raise QECXAuthoringError(
                f"template entry {entry.name!r} is still referenced by "
                f"{_node_labels(blockers)}",
                rule=_template_entry_blocker_rule(blockers[0]), offenders=blockers)
        self._register_template = self._template_without(entry)

    @beartype
    def remove_operation(self, variant: OperationVariant) -> None:
        """Remove an operation variant that nothing references.

        Removal raises while the variant is referenced (cycle steps and
        decoder overrides, for a syndrome-measurement variant).

        Args:
            variant (OperationVariant): The registered variant to
                remove.

        Raises:
            QECXAuthoringError: If ``variant`` is not a registered
                variant, or it is still referenced (the message names
                the referrers).
        """
        group = self._group_for(variant)
        if group is None or group.variants.get(variant.name) is not variant:
            raise QECXAuthoringError(
                f"variant {variant.name!r} is not the registered variant of its group",
                offenders=(variant,))
        blockers = self._ordered_referrers(variant)
        if blockers:
            raise QECXAuthoringError(
                f"variant {variant.name!r} is still referenced by {_node_labels(blockers)}",
                rule=_operation_blocker_rule(blockers[0]), offenders=blockers)
        self._evict_operation(variant)
        self._referrer_index.unrecord(variant)
        self._externalization.forget(variant)

    @beartype
    def remove_error_correction_cycle_variant(self, variant: ECCycleVariant) -> None:
        """Remove an error-correction-cycle variant.

        Args:
            variant (ECCycleVariant): The registered variant to remove.

        Raises:
            QECXAuthoringError: If ``variant`` is not a registered
                cycle variant.
        """
        if self._error_correction_cycles.variants.get(variant.name) is not variant:
            raise QECXAuthoringError(
                f"cycle variant {variant.name!r} is not registered", offenders=(variant,))
        remaining = _group_without(self._error_correction_cycles, variant)
        self._error_correction_cycles = (
            VariantGroup(variants={}, default=None) if remaining is None else remaining)
        self._referrer_index.unrecord(variant)

    @beartype
    def remove_decoder(self, slug: str) -> None:
        """Remove the decoder entry registered under ``slug``.

        Args:
            slug (str): Slug of the registered entry to remove.

        Raises:
            QECXAuthoringError: If ``slug`` is not a registered
                decoder.
        """
        entry = self._decoder_config.get(slug)
        if entry is None:
            raise QECXAuthoringError(f"no decoder is registered under the slug {slug!r}")
        self._decoder_config = MappingProxyType({
            registered: stored for registered, stored in self._decoder_config.items()
            if registered != slug
        })
        self._referrer_index.unrecord(entry)

    @beartype
    def remove_reference(self, ref: Reference) -> None:
        """Remove a bibliography entry that nothing cites.

        Removal raises while the entry is cited by a registered variant.

        Args:
            ref (Reference): The registered entry to remove.

        Raises:
            QECXAuthoringError: If ``ref`` is not a registered
                bibliography entry, or it is still cited (the message
                names the citing variants).
        """
        if not any(entry is ref for entry in self._references):
            raise QECXAuthoringError(
                f"reference {ref.key!r} is not a registered bibliography entry",
                offenders=(ref,))
        blockers = self._ordered_referrers(ref)
        if blockers:
            raise QECXAuthoringError(
                f"reference {ref.key!r} is still cited by {_node_labels(blockers)}",
                rule=rules.REF_KEY_RESOLVE, offenders=blockers)
        self._references = tuple(entry for entry in self._references if entry is not ref)

    @beartype
    def remove_qubit_placement(self, entry: RegisterTemplateEntry) -> None:
        """Remove one template entry's recorded placement.

        Convenience form of rebuilding the layout section without that
        placement.

        Args:
            entry (RegisterTemplateEntry): Entry whose placement is
                removed.

        Raises:
            QECXAuthoringError: If no placement is recorded for
                ``entry``.
        """
        placement = self._recorded_placement(entry)
        if placement is None:
            raise QECXAuthoringError(
                f"no placement is recorded for template entry {entry.name!r}",
                offenders=(entry,))
        layout = self._qubit_layout
        retired = self._retire_hints(layout)
        self._qubit_layout = replace(layout, qubit_placement={
            placed: recorded for placed, recorded in layout.qubit_placement.items()
            if placed is not entry
        })
        self._migrate_hints(retired, self._qubit_layout)
        self._referrer_index.unrecord(placement)

    @beartype
    def set_default(self, variant: OperationVariant | ECCycleVariant) -> None:
        """Make a registered variant its group's default.

        The group is inferred from the variant object: its kind and key
        fields identify the group, and the variant must be the
        registered object of that group (identity, not name equality).

        Args:
            variant (OperationVariant | ECCycleVariant): The registered
                variant to promote.

        Raises:
            QECXAuthoringError: If ``variant`` is not a registered
                variant of its group.
        """
        if isinstance(variant, ECCycleVariant):
            group = self._error_correction_cycles
        else:
            group = self._group_for(variant)
        if group is None or group.variants.get(variant.name) is not variant:
            raise QECXAuthoringError(
                f"variant {variant.name!r} is not the registered variant of its group",
                offenders=(variant,))
        if isinstance(variant, ECCycleVariant):
            self._error_correction_cycles = _extended_group(group, variant, make_default=True)
        else:
            # Re-registering the same object under its own name only moves the default.
            self._register_operation(variant, make_default=True)

    # Inspection and persistence

    def missing(self) -> tuple[ValidationError, ...]:
        """Return the document's unmet completeness requirements.

        Completeness rules run only at the document-validation points;
        this method is their preview while authoring.

        Returns:
            tuple[ValidationError, ...]: One finding per unmet
            completeness requirement, in document order; empty exactly
            when save-time validation's completeness check passes.
        """
        required = (
            (f"operations.{StatePreparationSet.operations_key}", self.state_preparations),
            (f"operations.{SyndromeMeasurementSet.operations_key}", self.syndrome_measurements),
            (f"operations.{LogicalGateSet.operations_key}", self.logical_gates),
            (f"operations.{DataMeasurementSet.operations_key}", self.data_measurements),
            ("error_correction_cycle", self._error_correction_cycles),
        )
        return tuple(
            ValidationError(
                path, rules.JSON_SCHEMA,
                f"{path} is required but the document holds none.", "error")
            for path, section in required if not section
        )

    def validate(self) -> tuple[ValidationError, ...]:
        """Run the full document-level rule engine and return every finding.

        One of the three document-validation points: the document's
        dict form runs through the complete rule set, completeness
        included. The engine is authoritative: its findings outrank
        every construction-time and per-method check. Findings are
        returned, not raised.

        Returns:
            tuple[ValidationError, ...]: All findings in document
            order; empty for a valid, complete document.
        """
        # The run sees the document as a write emits it, creator stamp included, in
        # inline container form: the projection resolves every archive reference.
        return tuple(validate_qecx(
            _stamped_content(self.to_dict()), container=_CONTAINER_INLINE))

    @beartype
    def view(self, config: ViewerConfig | None = None, **overrides: Any) -> QECXViewer:
        """Return a viewer over the document for display methods.

        Renders through the dict-level bridge of :meth:`to_qecx_file`,
        which runs no validation, so partial documents render. The
        viewer's settings start from ``config`` when given, otherwise
        from ``DEFAULT_VIEWER_CONFIG`` as currently set, with
        ``overrides`` applied on top. The viewer holds a new
        :class:`ViewerConfig`: neither ``config`` nor
        ``DEFAULT_VIEWER_CONFIG`` is modified, and later changes to
        either do not reach the returned viewer.

        Args:
            config (ViewerConfig | None): Base settings for the viewer.
                ``None`` (default) uses ``DEFAULT_VIEWER_CONFIG``.
            **overrides (Any): Viewer settings for this call, keyed by
                :class:`ViewerConfig` field name (for example
                ``circuit_mode="text"``).

        Returns:
            QECXViewer: Viewer over the document's current content.

        Raises:
            TypeError: If a key of ``overrides`` is not a
                :class:`ViewerConfig` field.
        """
        return self.to_qecx_file().view(config, **overrides)

    def _repr_html_(self) -> str:
        """Return the document's HTML summary for Jupyter display.

        Returns:
            str: HTML rendering, as the viewer produces it.
        """
        return self.to_qecx_file()._repr_html_()

    def to_qecx_file(self) -> QECXFile:
        """Return the document's dict-level view.

        The viewer bridge; it runs no validation, so partial documents
        convert and mid-authoring content can be rendered. The returned
        object holds an independent dict; mutating it never affects
        this document.

        Returns:
            QECXFile: Dict-level view of the document.
        """
        return QECXFile(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        """Return the document as a fully resolved document dict.

        The dict is JSON-shaped and independent: mutating it never
        affects the document. Its first key, ``qec_version``, is the
        lowest format version that covers every format feature the
        content uses, as :func:`~qecx.minimum_version` returns it,
        whatever version a loaded source declared. Its top-level
        ``required_features`` lists the must-understand format features
        the content uses, as :func:`~qecx.required_features` returns
        them, whatever list a loaded source carried, and is present
        only when the content uses at least one.
        For a document whose :meth:`validate` run finds no
        error, :meth:`from_dict` reconstructs the dict into an equal
        document. Parametric references serialize raw, and the creator
        stamp applied at save time is absent.

        Returns:
            dict[str, Any]: The document's dict form.
        """
        content: dict[str, Any] = {
            "code": _code_to_dict(self._code_data, self._code_name),
            "register_template": _register_template_to_dict(self._register_template),
            "operations": _operations_to_dict(self._operations),
            "error_correction_cycle": _ec_cycles_to_dict(self._error_correction_cycles),
        }
        if self._decoder_config:
            content["decoder_config"] = _decoder_config_to_dict(self._decoder_config)
        if self._qubit_layout is not None:
            content["qubit_layout"] = _qubit_layout_to_dict(self._qubit_layout)
        properties = _properties_to_dict(self._properties, self._references)
        if properties:
            content["properties"] = properties
        header: dict[str, Any] = {"qec_version": minimum_version(content)}
        must_understand = required_features(content)
        if must_understand:
            header["required_features"] = list(must_understand)
        return {**header, **content}

    def dumps(self) -> str:
        """Return the document as inline JSON text.

        Serializes the complete document after the same validation and
        stamping as :meth:`save`: completeness plus the full rule
        engine run first, error findings raise, each warning finding
        is emitted as a Python warning, and the creator stamp is
        applied. The text carries the ``qec_version`` and
        ``required_features`` of :meth:`to_dict`: the lowest format
        version that covers every format feature the content uses,
        whatever version a loaded source declared, and the
        must-understand format features the content uses, listed only
        when the content uses at least one. Every payload is written
        inline, whatever its disposition; :func:`dump_qecx` with
        ``layout="inline"`` is the corresponding module-level writer.

        Returns:
            str: Inline JSON text of the complete document.

        Raises:
            QECXValidationFailedError: If the document is incomplete, or
                validation produced one or more error-severity findings;
                the completeness findings match those :meth:`missing`
                returns.
        """
        content, _ = self._emission(validate=True)
        return _inline_text(content)

    @beartype
    def set_externalization(
            self,
            element: (OperationVariant | CodeData | QubitLayout | ECCycleVariant | DecoderEntry
                      | Properties | Reference),
            payload: str, externalize: bool | None) -> None:
        """Hint whether one payload of an element becomes its own archive member.

        The hint decides where the payload sits when the document is
        saved under ``layout="preserve"``; the layout mode decides for
        a payload carrying no hint. :meth:`add_operation` records the
        same hint for a variant's circuit text at registration.

        One payload holds another wherever the document places the
        other's value inside its own, across elements as well: a
        bibliography entry sits inside the properties section. Hints
        that disagree never stand inside each other, and a call
        maintains that: hinting a payload drops the hints of the
        payloads it holds, and hinting one payload inside a hinted
        wider one, or clearing that payload's hint, first carries the
        wider hint's value onto the payloads it stops covering (a
        member path carries as ``True``). Content of the wider payload
        that is no payload of its own takes no value over: it stays
        inline while a hint stands inside it.

        Args:
            element (OperationVariant | CodeData | QubitLayout | ECCycleVariant | DecoderEntry | Properties | Reference):
                The document's element carrying the payload.
            payload (str): Name of the payload: a field of ``element``,
                the fields reaching a nested one joined by dots, or
                ``"."`` for the element as a whole.
            externalize (bool | None): ``True`` to place the payload in
                its own archive member, ``False`` to keep it inline,
                ``None`` to clear the hint and leave the payload to the
                save-time layout mode.

        Raises:
            QECXAuthoringError: If ``element`` is not part of this
                document, or ``payload`` is not one of ``element``'s
                payloads.
        """
        self._check_hinted_element(element)
        self._check_payload_name(element, payload)
        target = self._payload_path(element, payload)
        self._dissolve_enclosing_hint(target)
        if externalize is None:
            # A clearing call leaves the granularity to the next call to decide.
            self._externalization.clear(element, payload)
            return
        self._drop_enclosed_hints(target)
        self._externalization.record(element, payload, externalize)

    @property
    def externalized(self) -> Mapping[
            OperationVariant | CodeData | QubitLayout | ECCycleVariant | DecoderEntry | Properties
            | Reference, Mapping[str, str | bool]]:
        """Read-only view of the document's externalization hints.

        Keys are the document's hinted externalizable elements, looked
        up by identity: an equal but distinct object is not found. Each
        value maps the element's hinted payload names to the archive
        member path the payload was read from, ``False`` for a payload
        the loaded document carried inline, or the boolean an author
        supplied. Saving under ``layout="preserve"`` reproduces that
        layout.
        """
        return self._externalization.entries()

    @beartype
    def save(self, target: str | Path | BinaryIO | BufferedIOBase, *,
             layout: Literal["preserve", "inline", "auto", "external"] = "preserve",
             auto_threshold_bytes: int = _AUTO_THRESHOLD_BYTES,
             force_archive: bool = False) -> None:
        """Validate, stamp, and write the document.

        Every save validates: completeness plus the full rule engine
        run first, error findings raise, and each warning finding is
        emitted as a Python warning. The written document carries the
        ``qec_version`` and ``required_features`` of :meth:`to_dict`:
        the lowest format version that covers every format feature the
        content uses, whatever version a loaded source declared, and
        the must-understand format features the content uses, listed
        only when the content uses at least one. When the properties
        section sets no creator, the written document carries a
        creator stamped from ``qecx_creator()``; ``uuid`` and
        ``created_date`` are never generated automatically, so saving
        identical content twice yields identical documents. A variant
        created by :meth:`load` re-saves its circuit fragment byte for
        byte. :func:`dump_qecx` is the corresponding module-level
        writer.

        Args:
            target (str | Path | BinaryIO | BufferedIOBase): Destination path, or a
                writable binary stream such as an open file or an
                ``io.BytesIO``; an existing file is overwritten.
            layout (Literal["preserve", "inline", "auto", "external"]):
                Where the document's externalizable payloads go.
                ``"preserve"`` writes each payload where it sat, an
                undecided one following the document's prevailing
                style: inline for a document whose payloads all record
                as inline, the automatic decision otherwise. ``"inline"``
                writes every payload into the document. ``"auto"``
                decides every payload on its size, externalizing the
                ones above ``auto_threshold_bytes``. ``"external"``
                writes every payload holding content to a member of its
                own. The payloads are the fields holding unbounded
                collection content, an element the format gives no such
                field being one payload as a whole; a payload the
                document records or hints at a wider granularity is
                written at that granularity under every mode, the
                payloads inside it riding along. A payload with no
                content never becomes a member, and a payload staying
                external keeps the member path it was read from. The
                envelope follows the outcome: a ZIP archive when at
                least one payload becomes a member, inline JSON text
                otherwise.
            auto_threshold_bytes (int): Payload size from which an
                automatic decision externalizes, in bytes of the
                serialized payload.
            force_archive (bool): Write the ZIP envelope even when no
                payload becomes a member; with ``layout="inline"`` that
                writes an archive carrying the manifest alone.

        Raises:
            QECXValidationFailedError: If the document is incomplete, or
                validation produced one or more error-severity findings;
                the completeness findings match those :meth:`missing`
                returns.
        """
        content, hints = self._emission(validate=True)
        _write_document(
            content, target, layout=layout, hints=hints,
            auto_threshold_bytes=auto_threshold_bytes, force_archive=force_archive)

    # Document state helpers

    def _adopt(self, candidate: QECXDocument) -> None:
        """Take over a candidate document's state, committing one edit in a single step.

        The commit point of every cascading edit: the candidate is
        built and checked in full first, so an edit that fails leaves
        this document untouched.

        Args:
            candidate (QECXDocument): The checked candidate state.
        """
        self._code_data = candidate._code_data
        self._code_name = candidate._code_name
        self._register_template = candidate._register_template
        self._operations = candidate._operations
        self._error_correction_cycles = candidate._error_correction_cycles
        self._decoder_config = candidate._decoder_config
        self._qubit_layout = candidate._qubit_layout
        self._properties = candidate._properties
        self._references = candidate._references
        self._referrer_index = candidate._referrer_index
        self._externalization = candidate._externalization

    def _retire_hints(self, element: object) -> Mapping[str, str | bool]:
        """Drop the externalization hints of an element leaving the document.

        Args:
            element (object): The element leaving the document.

        Returns:
            Mapping[str, str | bool]: The dropped hints, by payload
            name.
        """
        retired = self._externalization.payloads(element)
        self._externalization.forget(element)
        return retired

    def _migrate_hints(self, retired: Mapping[str, str | bool], element: object) -> None:
        """Record a retired element's externalization hints on the element taking its place.

        Hints of payloads the new element also carries keep their
        placement, so an archive rewrites those members where they sit;
        the remaining hints are dropped with the retired element.

        Args:
            retired (Mapping[str, str | bool]): The retired element's
                hints, by payload name.
            element (object): The element taking its place.
        """
        vocabulary = _payload_names(element)
        for payload, hint in retired.items():
            if payload in vocabulary:
                self._externalization.record(element, payload, hint)

    def _drop_enclosed_hints(self, target: str) -> None:
        """Drop the hints of the payloads one payload being hinted holds.

        Args:
            target (str): Document path of the payload being hinted.
        """
        for path, (element, payload) in self._payload_paths().items():
            if _encloses(target, path):
                self._externalization.clear(element, payload)

    def _dissolve_enclosing_hint(self, target: str) -> None:
        """Dissolve the hint of a payload holding the one being hinted, carrying its value on.

        A member path carries as ``True``, a boolean as itself, so the
        wider intent survives on the payloads the call does not touch.
        Leaves ``target`` to the call asking for the dissolution, and a
        payload no hinted wider one holds untouched.

        Args:
            target (str): Document path of the payload the call hints.
        """
        paths = self._payload_paths()
        hints = self._hint_layout()
        enclosing = max(
            (path for path in hints if _encloses(path, target)), key=len, default=None)
        if enclosing is None:
            return
        carried = hints[enclosing]
        value = carried if isinstance(carried, bool) else True
        enclosing_element, enclosing_payload = paths[enclosing]
        self._externalization.clear(enclosing_element, enclosing_payload)
        for path in _disturbed_payloads(tuple(paths), enclosing, target):
            element, payload = paths[path]
            self._externalization.record(element, payload, value)

    def _run_save_gate(self) -> None:
        """Run the document-validation point every write passes.

        Raises:
            QECXValidationFailedError: If the document is incomplete, or
                the run produced one or more error-severity findings.
        """
        unmet = self.missing()
        if unmet:
            raise QECXValidationFailedError(
                f"The document is incomplete:\n{_finding_lines(unmet)}", unmet)
        findings = self.validate()
        errors = [finding for finding in findings if finding.severity == "error"]
        if errors:
            raise QECXValidationFailedError(
                f"Validation failed for the document:\n{_finding_lines(errors)}", errors)
        for finding in findings:
            warnings.warn(f"{finding.path}: {finding.message} ({finding.rule_id})")

    def _emission(self, *, validate: bool) -> tuple[dict[str, Any], dict[str, str | bool]]:
        """Return the document's written form: its stamped dict projection with its hint layout.

        The writers' single entry into the document.

        Args:
            validate (bool): Run the save-time validation before
                projecting the document.

        Returns:
            tuple[dict[str, Any], dict[str, str | bool]]: The stamped
            document dict, and the hint of each hinted payload under
            the document path the payload's value sits at.

        Raises:
            QECXValidationFailedError: If ``validate`` is ``True`` and
                the document is incomplete, or validation produced one
                or more error-severity findings.
        """
        if validate:
            self._run_save_gate()
        return _stamped_content(self.to_dict()), self._hint_layout()

    def _hint_layout(self) -> dict[str, str | bool]:
        """Return the document's externalization hints, keyed by payload path.

        Returns:
            dict[str, str | bool]: The hint of each hinted payload,
            under the document path the payload's value sits at; a
            hinted element the document no longer holds is left out.
        """
        paths = {id(element): path for element, path in self._element_paths()}
        layout: dict[str, str | bool] = {}
        for element, payloads in self._externalization.entries().items():
            path = paths.get(id(element))
            if path is None:
                continue
            for payload, hint in payloads.items():
                layout[_node_path(path, payload)] = hint
        return layout

    def _element_paths(self) -> list[tuple[_ExternalizableElement, str]]:
        """Return every externalizable element the document holds, with its document path.

        Returns:
            list[tuple[_ExternalizableElement, str]]: Each element and
            the document path its value sits at, in document order.
        """
        variant_paths = _variant_paths(self._operations)
        paths: list[tuple[_ExternalizableElement, str]] = [(self._code_data, "code")]
        for group in self._registered_groups():
            for variant in group.variants.values():
                path = variant_paths.get(id(variant))
                if path is not None:
                    paths.append((variant, path))
        for name, cycle in self._error_correction_cycles.variants.items():
            paths.append((cycle, f"error_correction_cycle.variants.{name}"))
        for slug, decoder in self._decoder_config.items():
            paths.append((decoder, f"decoder_config.{slug}"))
        if self._qubit_layout is not None:
            paths.append((self._qubit_layout, "qubit_layout"))
        if self._properties is not None:
            paths.append((self._properties, "properties"))
        for index, reference in enumerate(self._references):
            paths.append((reference, f"properties.{_BIBLIOGRAPHY_KEY}[{index}]"))
        return paths

    def _payload_paths(self) -> dict[str, tuple[_ExternalizableElement, str]]:
        """Return the payload every externalizable document path addresses, in document order.

        Returns:
            dict[str, tuple[_ExternalizableElement, str]]: The element
            and the payload name behind each path a payload of the
            document's elements sits at.
        """
        return {
            _node_path(path, payload): (element, payload)
            for element, path in self._element_paths()
            for payload in _payload_names(element)
        }

    def _payload_path(self, element: object, payload: str) -> str:
        """Return the document path one payload of an element the document holds sits at.

        Args:
            element (object): The element carrying the payload.
            payload (str): Name of the element's payload.

        Returns:
            str: The path the payload's value sits at.
        """
        paths = {id(held): path for held, path in self._element_paths()}
        return _node_path(paths[id(element)], payload)

    def _registered_content(self) -> tuple[object, ...]:
        """Return every registered variant, cycle, and decoder, in document order.

        Returns:
            tuple[object, ...]: The nodes a code replacement
            re-validates, section then registration order.
        """
        nodes: list[object] = []
        for group in self._registered_groups():
            nodes.extend(group.variants.values())
        nodes.extend(self._error_correction_cycles.variants.values())
        nodes.extend(self._decoder_config.values())
        return tuple(nodes)

    def _document_order(self) -> dict[int, int]:
        """Return the position of every registered node, by identity.

        Returns:
            dict[int, int]: Node identity mapped to its position in
            serialized document-section order, then registration order
            within a section.
        """
        nodes: list[object] = list(self._template_entries().values())
        nodes.extend(self._registered_content())
        if self._qubit_layout is not None:
            nodes.extend(self._qubit_layout.qubit_placement.values())
        nodes.extend(self._references)
        return {id(node): position for position, node in enumerate(nodes)}

    def _ordered_referrers(self, node: object) -> tuple[object, ...]:
        """Return the registered objects referencing one node, in document order.

        Referrers the document no longer registers are left out, so a
        node the index has not caught up with never blocks a removal.

        Args:
            node (object): The referenced node.

        Returns:
            tuple[object, ...]: Its registered referrers; empty when
            nothing references it.
        """
        order = self._document_order()
        registered = [
            referrer for referrer in self._referrer_index.referrers(node)
            if id(referrer) in order
        ]
        return tuple(sorted(registered, key=lambda referrer: order[id(referrer)]))

    def _recorded_placement(
            self, entry: RegisterTemplateEntry) -> CellPlacement | CoordinatePlacement | None:
        """Return the placement recorded for one template entry, matched by identity.

        Args:
            entry (RegisterTemplateEntry): The entry to look up.

        Returns:
            CellPlacement | CoordinatePlacement | None: Its recorded
            placement, or ``None`` when the layout records none.
        """
        if self._qubit_layout is None:
            return None
        for placed, placement in self._qubit_layout.qubit_placement.items():
            if placed is entry:
                return placement
        return None

    def _template_flavor(self, entry: RegisterTemplateEntry) -> tuple[frozenset[str], str]:
        """Return the purposes and label of the register flavor one entry is registered under.

        Args:
            entry (RegisterTemplateEntry): The registered entry.

        Returns:
            tuple[frozenset[str], str]: The purposes the flavor admits
            and the label a message names it by.
        """
        template = self._register_template
        for tier in (template.per_code_block, template.globals):
            if any(stored is entry for stored in tier.cregs.values()):
                return TEMPLATE_CREG_PURPOSES, "a classical register"
        return TEMPLATE_ANCILLA_PURPOSES, "an ancilla register"

    def _template_without(self, entry: RegisterTemplateEntry) -> RegisterTemplate:
        """Return the register template with one entry dropped from its tier.

        Args:
            entry (RegisterTemplateEntry): The entry to drop, matched
                by identity.

        Returns:
            RegisterTemplate: The rebuilt template.
        """
        template = self._register_template
        per_code_block, tier_globals = template.per_code_block, template.globals
        for tier in (per_code_block, tier_globals):
            ancilla_qregs = {
                name: stored for name, stored in tier.ancilla_qregs.items()
                if stored is not entry
            }
            cregs = {
                name: stored for name, stored in tier.cregs.items() if stored is not entry
            }
            if (len(ancilla_qregs) == len(tier.ancilla_qregs)
                    and len(cregs) == len(tier.cregs)):
                continue
            if tier is tier_globals:
                tier_globals = GlobalTemplate(ancilla_qregs=ancilla_qregs, cregs=cregs)
            else:
                per_code_block = PerCodeBlockTemplate(
                    data_qreg=tier.data_qreg, ancilla_qregs=ancilla_qregs, cregs=cregs)
        return RegisterTemplate(per_code_block=per_code_block, globals=tier_globals)

    def _evict_operation(self, variant: OperationVariant) -> None:
        """Drop one registered variant from its operation set, swapping in the rebuilt state.

        A grouping key or operand signature losing its last variant is
        dropped with it; the flat syndrome-measurement set stays in
        place, emptied.

        Args:
            variant (OperationVariant): The variant to drop.

        Raises:
            TypeError: If the variant's set matches no archetype.
        """
        kind = _operation_kind(variant)
        operation_set = self._operations[kind]
        if isinstance(operation_set, VariantGroup):
            remaining = _group_without(operation_set, variant)
            rebuilt = (
                type(operation_set)(variants={}, default=None)
                if remaining is None else remaining
            )
        elif isinstance(operation_set, _KeyedOperationSet):
            address = _group_address(variant)
            remaining = _group_without(operation_set[address], variant)
            entries = dict(operation_set.entries)
            if remaining is None:
                del entries[address]
            else:
                entries[address] = remaining
            rebuilt = type(operation_set)(entries=entries)
        elif isinstance(operation_set, _LogicalAddressingSet):
            address = _group_address(variant)
            signature = tuple(variant.operands)
            by_signature = dict(operation_set[address])
            remaining = _group_without(by_signature[signature], variant)
            if remaining is None:
                del by_signature[signature]
            else:
                by_signature[signature] = remaining
            entries = dict(operation_set.entries)
            if by_signature:
                entries[address] = by_signature
            else:
                del entries[address]
            rebuilt = type(operation_set)(entries=entries)
        else:
            raise _unknown_operation_set(operation_set)
        self._operations = MappingProxyType({**self._operations, kind: rebuilt})

    def _record_variant_referrers(self, variant: OperationVariant) -> None:
        """Record the template entries one variant's inherited declarations target.

        Args:
            variant (OperationVariant): The registered variant.
        """
        for decl in variant.registers.values():
            if isinstance(decl, InheritedRegisterDecl):
                self._referrer_index.record(decl.target, variant)

    def _record_cycle_referrers(self, variant: ECCycleVariant) -> None:
        """Record the syndrome-measurement variants one cycle variant's steps run.

        Args:
            variant (ECCycleVariant): The registered cycle variant.
        """
        for step in variant.steps:
            self._referrer_index.record(step.measurement, variant)

    def _recheck_context(
            self, engine: _CascadeEngine, nodes: Sequence[object]) -> None:
        """Re-run the context checks of registered nodes an edit may have invalidated.

        Every rejected node is collected on ``engine`` rather than
        raised on, so one edit reports all of its blockers at once;
        each is collected under its pre-rebuild identity, which is the
        only form of it the author holds, a rebuilt candidate that
        fails being discarded.

        Args:
            engine (_CascadeEngine): The engine that rebuilt the
                candidate state.
            nodes (Sequence[object]): The candidate's nodes to
                re-check.
        """
        for node in nodes:
            try:
                if isinstance(node, OperationVariant):
                    self._check_variant_content(node)
                elif isinstance(node, ECCycleVariant):
                    self._check_cycle_content(node)
                elif isinstance(node, DecoderEntry):
                    self._check_decoder_tags(node.tags)
            except QECXAuthoringError as exc:
                engine.record_failure(node, engine.origin(node), exc.rule, str(exc))

    def _content_key(self) -> tuple:
        """Return the content projection two documents compare on.

        Returns:
            tuple: Code section and name, register template, operation
            groups, cycles, decoders, layout, properties, and
            bibliography, with the registration order of every group
            preserved.
        """
        return (
            self._code_data,
            self._code_name,
            self._register_template,
            tuple((key, _operation_set_key(operation_set))
                  for key, operation_set in self._operations.items()),
            _variant_group_key(self._error_correction_cycles),
            tuple(self._decoder_config.items()),
            self._qubit_layout,
            self._properties,
            self._references,
        )

    def _template_entries(self) -> dict[str, RegisterTemplateEntry]:
        """Return every registered template entry by name, the data register included.

        Returns:
            dict[str, RegisterTemplateEntry]: The entries of both tiers.
        """
        template = self._register_template
        data_qreg = template.per_code_block.data_qreg
        entries = {data_qreg.name: data_qreg}
        for tier in (template.per_code_block, template.globals):
            entries.update(tier.ancilla_qregs)
            entries.update(tier.cregs)
        return entries

    def _registered_groups(self) -> tuple[VariantGroup, ...]:
        """Return every registered operation group, in document order.

        Returns:
            tuple[VariantGroup, ...]: One group per registered grouping
            key or operand signature.

        Raises:
            TypeError: If a stored set matches no archetype.
        """
        groups: list[VariantGroup] = []
        for operation_set in self._operations.values():
            if isinstance(operation_set, VariantGroup):
                groups.append(operation_set)
            elif isinstance(operation_set, _KeyedOperationSet):
                groups.extend(operation_set.values())
            elif isinstance(operation_set, _LogicalAddressingSet):
                for by_signature in operation_set.values():
                    groups.extend(by_signature.values())
            else:
                raise _unknown_operation_set(operation_set)
        return tuple(groups)

    def _group_for(self, variant: OperationVariant) -> VariantGroup | None:
        """Return the registered group a variant registers under.

        Args:
            variant (OperationVariant): The variant to place.

        Returns:
            VariantGroup | None: The group holding the variant's
            grouping key and operand signature, or ``None`` when no
            group holds them yet.

        Raises:
            TypeError: If the variant's set matches no archetype.
        """
        operation_set = self._operations[_operation_kind(variant)]
        if isinstance(operation_set, VariantGroup):
            return operation_set
        if isinstance(operation_set, _KeyedOperationSet):
            return operation_set.get(_group_address(variant))
        if isinstance(operation_set, _LogicalAddressingSet):
            by_signature = operation_set.get(_group_address(variant))
            return None if by_signature is None else by_signature.get(tuple(variant.operands))
        raise _unknown_operation_set(operation_set)

    def _template_with(
            self, entry: RegisterTemplateEntry, *, scope: str,
            classical: bool) -> RegisterTemplate:
        """Return the register template with one entry added to a tier's mapping.

        Args:
            entry (RegisterTemplateEntry): Entry to add.
            scope (str): Template tier the entry joins.
            classical (bool): Whether the entry declares a classical
                register.

        Returns:
            RegisterTemplate: The rebuilt template.
        """
        template = self._register_template
        per_code_block, tier_globals = template.per_code_block, template.globals
        source = tier_globals if scope == "global" else per_code_block
        ancilla_qregs = dict(source.ancilla_qregs)
        cregs = dict(source.cregs)
        (cregs if classical else ancilla_qregs)[entry.name] = entry
        if scope == "global":
            tier_globals = GlobalTemplate(ancilla_qregs=ancilla_qregs, cregs=cregs)
        else:
            per_code_block = PerCodeBlockTemplate(
                data_qreg=per_code_block.data_qreg,
                ancilla_qregs=ancilla_qregs, cregs=cregs)
        return RegisterTemplate(per_code_block=per_code_block, globals=tier_globals)

    def _register_operation(self, variant: OperationVariant, *, make_default: bool) -> None:
        """Register a variant into its operation set, swapping in the rebuilt state.

        Args:
            variant (OperationVariant): The variant to register.
            make_default (bool): Make the variant its group's default.

        Raises:
            TypeError: If the variant's set matches no archetype.
        """
        kind = _operation_kind(variant)
        operation_set = self._operations[kind]
        if isinstance(operation_set, VariantGroup):
            rebuilt = _extended_group(operation_set, variant, make_default=make_default)
        elif isinstance(operation_set, _KeyedOperationSet):
            address = _group_address(variant)
            entry = _extended_group(
                operation_set.get(address), variant, make_default=make_default)
            rebuilt = type(operation_set)(entries={**operation_set.entries, address: entry})
        elif isinstance(operation_set, _LogicalAddressingSet):
            address = _group_address(variant)
            signature = tuple(variant.operands)
            by_signature = dict(operation_set.get(address) or {})
            by_signature[signature] = _extended_group(
                by_signature.get(signature), variant, make_default=make_default)
            rebuilt = type(operation_set)(
                entries={**operation_set.entries, address: by_signature})
        else:
            raise _unknown_operation_set(operation_set)
        self._operations = MappingProxyType({**self._operations, kind: rebuilt})

    def _register_citations(
            self, references: Sequence[Reference], *, citer: object | None = None) -> None:
        """Register the citations a call carries under the register-if-new rule.

        Args:
            references (Sequence[Reference]): The citations to register.
            citer (object | None): The citing object recorded as the
                references' referrer; ``None`` for a direct
                registration.
        """
        registered = {reference.key for reference in self._references}
        added: list[Reference] = []
        for reference in references:
            if reference.key not in registered:
                registered.add(reference.key)
                added.append(reference)
            if citer is not None:
                self._referrer_index.record(reference, citer)
        self._references = (*self._references, *added)

    def _record_decoder_referrers(self, entry: DecoderEntry) -> None:
        """Record the syndrome-measurement variants a decoder entry's overrides cite.

        Args:
            entry (DecoderEntry): The registered decoder entry.
        """
        for tag in entry.tags:
            for variant in tag.overrides:
                self._referrer_index.record(variant, entry)

    def _resolve_path(self, path: str) -> tuple[Any, bool]:
        """Return the value a parametric path addresses, and whether it resolved.

        Args:
            path (str): Canonical dot-notation path of a reference.

        Returns:
            tuple[Any, bool]: The addressed value and whether the
            document carries the field the path addresses.
        """
        segments = path.split(".")
        # The live sections behind the anchorable section keys, REF_ANCHOR_SECTIONS.
        anchors: Mapping[str, object | None] = {
            "code": self._code_data, "qubit_layout": self._qubit_layout}
        anchor = anchors.get(segments[0])
        if anchor is None:
            return None, False
        return _walk_path(anchor, segments[1:])

    def _unresolved_tag_refs(
            self, value: Sequence[object] | ParametricRef) -> tuple[ParametricRef, ...]:
        """Return the parametric references of one decoder-tag value that yield no list entry.

        A whole-value reference must address a list; an element-wise one
        must address a field of the document.

        Args:
            value (Sequence[object] | ParametricRef): One tag value
                list, or the whole-value reference standing for it.

        Returns:
            tuple[ParametricRef, ...]: The offending references, in
            input order.
        """
        if isinstance(value, ParametricRef):
            resolved, found = self._resolve_path(value.path)
            usable = found and isinstance(resolved, Sequence) and not isinstance(resolved, str)
            return () if usable else (value,)
        return tuple(
            item for item in value
            if isinstance(item, ParametricRef) and not self._resolve_path(item.path)[1]
        )

    def _tag_value_length(self, value: Sequence[object] | ParametricRef) -> int | None:
        """Return the number of entries one decoder-tag value carries once resolved.

        Args:
            value (Sequence[object] | ParametricRef): One tag value
                list, or the whole-value reference standing for it.

        Returns:
            int | None: The entry count, or ``None`` when a whole-value
            reference addresses no list.
        """
        if not isinstance(value, ParametricRef):
            return len(value)
        resolved, found = self._resolve_path(value.path)
        if not found or isinstance(resolved, str) or not isinstance(resolved, Sequence):
            return None
        return len(resolved)

    # Context checks

    def _check_template_name_unique(
            self, entry: RegisterTemplateEntry, *,
            exclude: RegisterTemplateEntry | None = None) -> None:
        """Reject a template entry whose name another entry already declares.

        Mirrors ``REG_NAME_UNIQUENESS``; CONFLICT role, the registered
        entry holding the name is the offender. Runs before the
        candidate template is built, so the typed failure precedes the
        template's own construction check.

        Args:
            entry (RegisterTemplateEntry): The entry being registered.
            exclude (RegisterTemplateEntry | None): Registered entry
                whose own slot the name may take, which a replacement
                names.

        Raises:
            QECXAuthoringError: If the name is already declared.
        """
        registered = self._template_entries().get(entry.name)
        if registered is not None and registered is not exclude:
            raise QECXAuthoringError(
                f"register name {entry.name!r} is already declared in the template",
                rule=rules.REG_NAME_UNIQUENESS, offenders=(registered,))

    def _check_template_purpose(
            self, entry: RegisterTemplateEntry, allowed: frozenset[str], flavor: str) -> None:
        """Reject a template entry whose purpose its register flavor does not admit.

        Mirrors ``REG_TEMPLATE_PURPOSE``; INPUT role, the passed entry
        is the offender.

        Args:
            entry (RegisterTemplateEntry): The entry being registered.
            allowed (frozenset[str]): Purposes the flavor admits.
            flavor (str): Register flavor, named in the message.

        Raises:
            QECXAuthoringError: If the purpose is not admitted.
        """
        if entry.purpose is not None and entry.purpose.value not in allowed:
            raise QECXAuthoringError(
                f"purpose {entry.purpose.value!r} of register {entry.name!r} is not valid "
                f"for {flavor}; allowed: {', '.join(sorted(allowed))}",
                rule=rules.REG_TEMPLATE_PURPOSE, offenders=(entry,))

    def _check_variant_name_conflict(
            self, variant: OperationVariant, *,
            exclude: OperationVariant | None = None) -> None:
        """Reject a variant whose name its group already holds.

        Mirrors no engine rule, a serialized variants map being keyed by
        unique names; CONFLICT role, the registered same-named variant
        is the offender.

        Args:
            variant (OperationVariant): The variant being registered.
            exclude (OperationVariant | None): Registered variant whose
                own slot the name may take, which a replacement names.

        Raises:
            QECXAuthoringError: If the group already holds the name.
        """
        group = self._group_for(variant)
        registered = None if group is None else group.variants.get(variant.name)
        if registered is not None and registered is not exclude:
            raise QECXAuthoringError(
                f"a variant named {variant.name!r} is already registered in its group",
                offenders=(registered,))

    def _check_variant_content(self, variant: OperationVariant) -> None:
        """Run the content checks a variant's registration and re-validation share, in order.

        These are the checks that read the variant against the
        document's code and register template, so a cascade rebuild and
        a code replacement re-run exactly this sequence.

        Args:
            variant (OperationVariant): The variant to check.

        Raises:
            QECXAuthoringError: On the first failing check, which
                raises before any later one runs.
        """
        self._check_inherited_targets(variant)
        self._check_data_register_binding(variant)
        self._check_state_key_length(variant)
        self._check_operand_range(variant)
        self._check_wildcard_operand_count(variant)
        self._check_result_register_size(variant)
        self._check_readout_sources(variant)
        self._check_syndrome_register_sizes(variant)
        self._check_transversal_readout_shapes(variant)

    def _check_retargeted_register_sizes(
            self, registers: Mapping[QuantumRegister | ClassicalRegister, RegisterDecl], *,
            blocker: object) -> None:
        """Reject a rebuilt declaration mapping whose inherited size no longer fits its register.

        Mirrors ``QASM_REGISTER_SIZE``; BLOCKERS role, the pre-rebuild
        referrer is the offender. Retargeting an inherited declaration
        is the one reference rewrite that can break the construction
        rule, so the cascade checks it before building the variant that
        would raise on it.

        Args:
            registers (Mapping[QuantumRegister | ClassicalRegister, RegisterDecl]):
                The rebuilt declaration mapping.
            blocker (object): The referrer as it stood before the
                rebuild.

        Raises:
            QECXAuthoringError: If a retargeted declaration's size
                differs from its register's.
        """
        for register, decl in registers.items():
            if isinstance(decl, InheritedRegisterDecl) and decl.size != register.size:
                raise QECXAuthoringError(
                    f"the rebuilt declaration of register {register.name!r} has size "
                    f"{decl.size} but the register has size {register.size}",
                    rule=rules.QASM_REGISTER_SIZE, offenders=(blocker,))

    def _check_inherited_targets(self, variant: OperationVariant) -> None:
        """Reject a variant inheriting a template entry the document does not register.

        Mirrors ``REG_INHERITED_REF``; UNRESOLVED role, the unregistered
        target entries are the offenders, in input order.

        Args:
            variant (OperationVariant): The variant being registered.

        Raises:
            QECXAuthoringError: If a declaration targets an unregistered
                entry.
        """
        registered = self._template_entries()
        offenders: list[RegisterTemplateEntry] = []
        for decl in variant.registers.values():
            if not isinstance(decl, InheritedRegisterDecl):
                continue
            target = decl.target
            if registered.get(target.name) is target:
                continue
            if not any(offender is target for offender in offenders):
                offenders.append(target)
        if offenders:
            names = ", ".join(repr(offender.name) for offender in offenders)
            raise QECXAuthoringError(
                f"inherited declarations target the unregistered template entries {names}",
                rule=rules.REG_INHERITED_REF, offenders=offenders)

    def _check_data_register_binding(self, variant: OperationVariant) -> None:
        """Reject a block-wide variant that inherits no data register.

        Mirrors ``REG_DATA_QREG_BINDING``; INPUT role, the passed
        variant is the offender, the binding being a property of the
        whole variant.

        Args:
            variant (OperationVariant): The variant being registered.

        Raises:
            QECXAuthoringError: If a state-preparation, reset, or
                data-measurement variant declares no inherited data
                register.
        """
        if not isinstance(variant, _DATA_REGISTER_BOUND_KINDS):
            return
        data_qreg = self.data_qreg
        bound = any(
            isinstance(register, QuantumRegister)
            and isinstance(decl, InheritedRegisterDecl)
            and decl.scope is RegisterScope.BLOCK
            and decl.target is data_qreg
            for register, decl in variant.registers.items()
        )
        if not bound:
            raise QECXAuthoringError(
                f"variant {variant.name!r} declares no quantum register inheriting the "
                f"code block's {data_qreg.name!r} register",
                rule=rules.REG_DATA_QREG_BINDING, offenders=(variant,))

    def _check_state_key_length(self, variant: OperationVariant) -> None:
        """Reject a target-state key whose length differs from the code's logical-qubit count.

        Mirrors ``STATE_KEY_LENGTH``; INPUT role, the passed variant is
        the offender, ``state`` being a primitive field no smaller
        object carries.

        Args:
            variant (OperationVariant): The variant being registered.

        Raises:
            QECXAuthoringError: If the state key is of another length.
        """
        if not isinstance(variant, (StatePreparationVariant, ResetVariant)):
            return
        if len(variant.state) != self._code_data.k:
            raise QECXAuthoringError(
                f"state key {variant.state!r} has {len(variant.state)} characters but the "
                f"code carries {self._code_data.k} logical qubits",
                rule=rules.STATE_KEY_LENGTH, offenders=(variant,))

    def _check_operand_range(self, variant: OperationVariant) -> None:
        """Reject an operand addressing a logical qubit the code does not carry.

        Mirrors ``GATE_LOGICAL_QUBIT_RANGE``; INPUT role, the offending
        operands are the offenders, in input order.

        Args:
            variant (OperationVariant): The variant being registered.

        Raises:
            QECXAuthoringError: If an operand index reaches the code's
                logical-qubit count.
        """
        if not isinstance(variant, (LogicalGateVariant, LogicalMeasurementVariant)):
            return
        k = self._code_data.k
        offenders = [
            operand for operand in variant.operands
            if operand.logical_qubit is not None and operand.logical_qubit >= k
        ]
        if offenders:
            raise QECXAuthoringError(
                f"operands address logical qubits at or beyond the code's {k}",
                rule=rules.GATE_LOGICAL_QUBIT_RANGE, offenders=offenders)

    def _check_wildcard_operand_count(self, variant: OperationVariant) -> None:
        """Reject an all-wildcard block that does not cover the code's logical qubits.

        Mirrors ``OPERAND_WILDCARD_UNSOUND``; INPUT role, the block's
        wildcard operands are the offenders, in input order.

        Args:
            variant (OperationVariant): The variant being registered.

        Raises:
            QECXAuthoringError: If an all-wildcard block's operands do
                not number the code's logical-qubit count.
        """
        if not isinstance(variant, (LogicalGateVariant, LogicalMeasurementVariant)):
            return
        k = self._code_data.k
        per_block: dict[int, list[Operand]] = {}
        for operand in variant.operands:
            per_block.setdefault(operand.block, []).append(operand)
        offenders: list[Operand] = []
        for operands in per_block.values():
            if all(operand.logical_qubit is None for operand in operands) and len(operands) != k:
                offenders.extend(operands)
        if offenders:
            raise QECXAuthoringError(
                f"an all-wildcard block asserts permutation invariance over the block's "
                f"full logical-qubit set, so it must carry exactly {k} operands",
                rule=rules.OPERAND_WILDCARD_UNSOUND, offenders=offenders)

    def _check_result_register_size(self, variant: OperationVariant) -> None:
        """Reject a data-measurement result register not sized to the code's physical qubits.

        Mirrors ``DEST_RESULT_SIZE``; INPUT role, the passed variant is
        the offender, being one-to-one with its result register.

        Args:
            variant (OperationVariant): The variant being registered.

        Raises:
            QECXAuthoringError: If the result register is of another
                size.
        """
        if not isinstance(variant, DataMeasurementVariant):
            return
        n = self._code_data.n
        if variant.result_creg.size != n:
            raise QECXAuthoringError(
                f"result register {variant.result_creg.name!r} has size "
                f"{variant.result_creg.size} but the code carries {n} physical qubits",
                rule=rules.DEST_RESULT_SIZE, offenders=(variant,))

    def _check_readout_sources(self, variant: OperationVariant) -> None:
        """Reject a readout declaration whose source the document's code type does not carry.

        Mirrors ``SYN_CREG_SOURCE`` for ``syndrome_cregs`` and
        ``TRO_CREG_SOURCE`` for ``transversal_readout_cregs``, on every
        operation kind; INPUT role, the offending declarations of one
        field are the offenders, in input order. When both fields fail,
        the ``syndrome_cregs`` failure is raised.

        Args:
            variant (OperationVariant): The variant being registered.

        Raises:
            QECXAuthoringError: If a source of either field is not valid
                for the code type.
        """
        code_type = self.code_type
        valid = type(self._code_data).syndrome_sources
        sources = ", ".join(sorted(source.value for source in valid))
        syndrome_offenders = [
            decl for decl in variant.syndrome_cregs or () if decl.source not in valid
        ]
        if syndrome_offenders:
            raise QECXAuthoringError(
                f"syndrome sources are not valid for code type {code_type!r}; valid: {sources}",
                rule=rules.SYN_CREG_SOURCE, offenders=syndrome_offenders)
        transversal_offenders = [
            decl for decl in variant.transversal_readout_cregs or () if decl.source not in valid
        ]
        if transversal_offenders:
            raise QECXAuthoringError(
                f"transversal readout sources are not valid for code type {code_type!r}; valid: {sources}",
                rule=rules.TRO_CREG_SOURCE, offenders=transversal_offenders)

    def _check_syndrome_register_sizes(self, variant: OperationVariant) -> None:
        """Reject a syndrome register whose size differs from its addressed operator count.

        Mirrors ``SYN_REG_SIZE`` and, for an index outside the source's
        operators, ``SYN_INDICES_RANGE``, on every operation kind;
        INPUT role, the offending declarations are the offenders, in
        input order. A declaration whose source the code type does not
        carry is skipped. When both rules fail, the size failure is
        raised.

        Args:
            variant (OperationVariant): The variant being registered.

        Raises:
            QECXAuthoringError: If a syndrome register's size differs
                from the number of operators it stores, or an index
                lies outside the source's operators.
        """
        cregs = {register.name: register for register in variant.circuit.cregs}
        mismatched: list[SyndromeCregDecl] = []
        out_of_range: list[SyndromeCregDecl] = []
        for decl in variant.syndrome_cregs or ():
            count = self._code_data.syndrome_operator_count(decl.source)
            if count is None:
                continue
            addressed = count if decl.indices is None else len(decl.indices)
            if cregs[decl.name].size != addressed:
                mismatched.append(decl)
            if decl.indices is not None and any(not 0 <= index < count for index in decl.indices):
                out_of_range.append(decl)
        if mismatched:
            raise QECXAuthoringError(
                "syndrome registers are not sized to the number of syndrome operators "
                "their bits store",
                rule=rules.SYN_REG_SIZE, offenders=mismatched)
        if out_of_range:
            raise QECXAuthoringError(
                "syndrome index selections reach past their source's operator count",
                rule=rules.SYN_INDICES_RANGE, offenders=out_of_range)

    def _check_transversal_readout_shapes(self, variant: OperationVariant) -> None:
        """Reject a transversal readout declaration whose shape does not fit its register or the code.

        Mirrors, in this order, ``TRO_REG_SIZE`` (the register's size
        differs from ``len(qubits)``, or from the code's physical-qubit
        count when ``qubits`` is ``None``), ``TRO_QUBITS_RANGE`` (a
        qubit outside ``0 .. n - 1``), ``TRO_INDICES_RANGE`` (an index
        outside the source's operators) and ``TRO_COVERAGE`` (a declared
        operator acting on a qubit the register does not read), on every
        operation kind; INPUT role, the offending declarations are the
        offenders, in input order. The first failing rule is raised. The
        index range and coverage checks skip a declaration whose source
        the code type does not carry, and the coverage check skips an
        index outside the source's operators.

        Args:
            variant (OperationVariant): The variant being registered.

        Raises:
            QECXAuthoringError: If a transversal readout declaration
                fails one of the four checks.
        """
        n = self._code_data.n
        cregs = {register.name: register for register in variant.circuit.cregs}
        mismatched: list[TransversalReadoutCregDecl] = []
        qubits_out_of_range: list[TransversalReadoutCregDecl] = []
        indices_out_of_range: list[TransversalReadoutCregDecl] = []
        uncovered: list[TransversalReadoutCregDecl] = []
        for decl in variant.transversal_readout_cregs or ():
            read = range(n) if decl.qubits is None else decl.qubits
            if cregs[decl.name].size != len(read):
                mismatched.append(decl)
            if any(not 0 <= qubit < n for qubit in read):
                qubits_out_of_range.append(decl)
            count = self._code_data.syndrome_operator_count(decl.source)
            if count is None:
                continue
            rows = range(count) if decl.indices is None else decl.indices
            if any(not 0 <= row < count for row in rows):
                indices_out_of_range.append(decl)
            if decl.qubits is None:
                continue
            supports = _syndrome_operator_supports(self._code_data, decl.source)
            read_set = frozenset(decl.qubits)
            if any(not supports[row] <= read_set for row in rows if 0 <= row < count):
                uncovered.append(decl)
        if mismatched:
            raise QECXAuthoringError(
                "transversal readout registers are not sized to the qubits they read",
                rule=rules.TRO_REG_SIZE, offenders=mismatched)
        if qubits_out_of_range:
            raise QECXAuthoringError(
                f"transversal readout qubits lie outside the code's {n} physical qubits",
                rule=rules.TRO_QUBITS_RANGE, offenders=qubits_out_of_range)
        if indices_out_of_range:
            raise QECXAuthoringError(
                "transversal readout index selections reach past their source's operator count",
                rule=rules.TRO_INDICES_RANGE, offenders=indices_out_of_range)
        if uncovered:
            raise QECXAuthoringError(
                "transversal readouts declare operators acting on qubits their registers do not read",
                rule=rules.TRO_COVERAGE, offenders=uncovered)

    def _check_signature_collision(self, variant: OperationVariant) -> None:
        """Reject a logical operand signature a distinct registered group already addresses.

        Mirrors ``GATE_GROUP_SIGNATURE_UNIQUE``; CONFLICT role, the
        colliding group's registered variants are the offenders, in
        registration order.

        Args:
            variant (OperationVariant): The variant being registered.

        Raises:
            QECXAuthoringError: If another group's signature
                canonicalizes alike.
        """
        if not isinstance(variant, (LogicalGateVariant, LogicalMeasurementVariant)):
            return
        by_signature = self._operations[_operation_kind(variant)].get(_group_address(variant))
        signature = tuple(variant.operands)
        if by_signature is None or signature in by_signature:
            return
        canonical = _canonical_operand_signature(signature)
        for registered, group in by_signature.items():
            if _canonical_operand_signature(registered) == canonical:
                raise QECXAuthoringError(
                    "the operand signature canonicalizes onto a distinct registered group, "
                    "which the same calls would then address",
                    rule=rules.GATE_GROUP_SIGNATURE_UNIQUE,
                    offenders=tuple(group.variants.values()))

    def _check_citation_conflicts(self, references: Sequence[Reference]) -> None:
        """Reject a citation whose key a differing registered entry already holds.

        Mirrors ``REF_KEY_UNIQUE``; CONFLICT role, the registered
        entries under the clashing keys are the offenders, in
        registration order.

        Args:
            references (Sequence[Reference]): The citations the call
                carries.

        Raises:
            QECXAuthoringError: If a key is registered with differing
                content.
        """
        registered = {entry.key: entry for entry in self._references}
        offenders: list[Reference] = []
        for reference in references:
            stored = registered.get(reference.key)
            if stored is None or stored == reference:
                continue
            if not any(offender is stored for offender in offenders):
                offenders.append(stored)
        if offenders:
            keys = ", ".join(repr(offender.key) for offender in offenders)
            raise QECXAuthoringError(
                f"the citation keys {keys} are already registered with different content",
                rule=rules.REF_KEY_UNIQUE, offenders=offenders)

    def _check_cycle_name_conflict(
            self, variant: ECCycleVariant, *,
            exclude: ECCycleVariant | None = None) -> None:
        """Reject a cycle variant whose name is already registered.

        Mirrors no engine rule, the serialized variants map being keyed
        by unique names; CONFLICT role, the registered cycle variant is
        the offender.

        Args:
            variant (ECCycleVariant): The variant being registered.
            exclude (ECCycleVariant | None): Registered variant whose
                own slot the name may take, which a replacement names.

        Raises:
            QECXAuthoringError: If the name is already registered.
        """
        registered = self._error_correction_cycles.variants.get(variant.name)
        if registered is not None and registered is not exclude:
            raise QECXAuthoringError(
                f"a cycle variant named {variant.name!r} is already registered",
                offenders=(registered,))

    def _check_cycle_content(self, variant: ECCycleVariant) -> None:
        """Run the content checks a cycle variant's registration and re-validation share, in order.

        Args:
            variant (ECCycleVariant): The variant to check.

        Raises:
            QECXAuthoringError: On the first failing check, which
                raises before any later one runs.
        """
        self._check_cycle_measurements(variant)
        self._check_cycle_repeats(variant)

    def _check_cycle_measurements(self, variant: ECCycleVariant) -> None:
        """Reject a cycle step running a syndrome variant the document does not register.

        Mirrors ``ECC_MEASUREMENT_REF``; UNRESOLVED role, the
        unregistered variants are the offenders, in step order.

        Args:
            variant (ECCycleVariant): The variant being registered.

        Raises:
            QECXAuthoringError: If a step's measurement is not
                registered.
        """
        registered = self.syndrome_measurements.variants
        offenders: list[SyndromeMeasurementVariant] = []
        for step in variant.steps:
            measurement = step.measurement
            if registered.get(measurement.name) is measurement:
                continue
            if not any(offender is measurement for offender in offenders):
                offenders.append(measurement)
        if offenders:
            names = ", ".join(repr(offender.name) for offender in offenders)
            raise QECXAuthoringError(
                f"cycle steps run the unregistered syndrome-measurement variants {names}",
                rule=rules.ECC_MEASUREMENT_REF, offenders=offenders)

    def _check_cycle_repeats(self, variant: ECCycleVariant) -> None:
        """Reject a parametric repeat that addresses no positive-integer field.

        Mirrors ``ECC_REF_RESOLVE`` for a path the document does not
        carry and ``ECC_REF_TYPE`` for one addressing another value;
        INPUT role, the offending references are the offenders, step
        level before cycle level.

        Args:
            variant (ECCycleVariant): The variant being registered.

        Raises:
            QECXAuthoringError: If a parametric repeat does not resolve,
                or resolves to something other than a positive integer.
        """
        repeats = [step.repeat for step in variant.steps]
        repeats.append(variant.repeat)
        unresolved: list[ParametricRef] = []
        ill_typed: list[ParametricRef] = []
        for repeat in repeats:
            if not isinstance(repeat, ParametricRef):
                continue
            value, found = self._resolve_path(repeat.path)
            if not found:
                unresolved.append(repeat)
            elif isinstance(value, bool) or not isinstance(value, int) or value < 1:
                ill_typed.append(repeat)
        if unresolved:
            paths = ", ".join(repr(reference.path) for reference in unresolved)
            raise QECXAuthoringError(
                f"the repeat references {paths} address no field of the document",
                rule=rules.ECC_REF_RESOLVE, offenders=unresolved)
        if ill_typed:
            paths = ", ".join(repr(reference.path) for reference in ill_typed)
            raise QECXAuthoringError(
                f"the repeat references {paths} address no positive-integer field",
                rule=rules.ECC_REF_TYPE, offenders=ill_typed)

    def _check_decoder_slug_conflict(self, entry: DecoderEntry) -> None:
        """Reject a decoder entry whose slug is already registered.

        Mirrors no engine rule, the serialized decoder section being
        keyed by unique slugs; CONFLICT role, the registered entry is
        the offender.

        Args:
            entry (DecoderEntry): The entry being registered.

        Raises:
            QECXAuthoringError: If the slug is already registered.
        """
        registered = self._decoder_config.get(entry.slug)
        if registered is not None:
            raise QECXAuthoringError(
                f"a decoder is already registered under the slug {entry.slug!r}",
                offenders=(registered,))

    def _check_decoder_tags(self, tags: Sequence[DecoderTag]) -> None:
        """Run the decoder-tag reference and length checks in order.

        Args:
            tags (Sequence[DecoderTag]): The tags being registered.

        Raises:
            QECXAuthoringError: On the first failing tag check, which
                raises before any later one runs.
        """
        self._check_tag_sources(tags)
        self._check_tag_source_refs(tags)
        self._check_tag_source_lengths(tags)
        self._check_override_variants(tags)
        self._check_override_registers(tags)
        self._check_override_refs(tags)
        self._check_override_lengths(tags)

    def _check_tag_sources(self, tags: Sequence[DecoderTag]) -> None:
        """Reject a tag anchored on a syndrome source the code type does not carry.

        Mirrors ``DECODER_TAG_ANCHOR``; INPUT role, the offending tags
        are the offenders, in input order, a source key being an enum
        member the tag is the smallest carrier of.

        Args:
            tags (Sequence[DecoderTag]): The tags being registered.

        Raises:
            QECXAuthoringError: If a tag anchors on an invalid source.
        """
        code_type = self.code_type
        valid = type(self._code_data).syndrome_sources
        offenders = [tag for tag in tags if any(source not in valid for source in tag.by_source)]
        if offenders:
            sources = ", ".join(sorted(source.value for source in valid))
            raise QECXAuthoringError(
                f"tag sources are not valid for code type {code_type!r}; valid: {sources}",
                rule=rules.DECODER_TAG_ANCHOR, offenders=offenders)

    def _check_tag_source_refs(self, tags: Sequence[DecoderTag]) -> None:
        """Reject a source-anchored tag value whose parametric reference yields no entry.

        Mirrors ``DECODER_REF``; INPUT role, the offending references
        are the offenders, in input order.

        Args:
            tags (Sequence[DecoderTag]): The tags being registered.

        Raises:
            QECXAuthoringError: If a source-anchored value carries a
                reference that does not resolve.
        """
        offenders: list[ParametricRef] = []
        for tag in tags:
            for value in tag.by_source.values():
                offenders.extend(self._unresolved_tag_refs(value))
        if offenders:
            paths = ", ".join(repr(reference.path) for reference in offenders)
            raise QECXAuthoringError(
                f"the tag value references {paths} address no value of the document",
                rule=rules.DECODER_REF, offenders=offenders)

    def _check_tag_source_lengths(self, tags: Sequence[DecoderTag]) -> None:
        """Reject a source-anchored tag value that does not match its source's operator count.

        Mirrors ``DECODER_SOURCE_LENGTH``; INPUT role, the offending
        tags are the offenders, in input order.

        Args:
            tags (Sequence[DecoderTag]): The tags being registered.

        Raises:
            QECXAuthoringError: If a value list holds another number of
                entries than its source has operators.
        """
        offenders: list[DecoderTag] = []
        for tag in tags:
            for source, value in tag.by_source.items():
                count = self._code_data.syndrome_operator_count(source)
                length = self._tag_value_length(value)
                if count is not None and length is not None and length != count:
                    offenders.append(tag)
                    break
        if offenders:
            raise QECXAuthoringError(
                "source-anchored tag values hold one entry per syndrome operator of their "
                "source, and these do not",
                rule=rules.DECODER_SOURCE_LENGTH, offenders=offenders)

    def _check_override_variants(self, tags: Sequence[DecoderTag]) -> None:
        """Reject a tag override citing a syndrome variant the document does not register.

        Mirrors ``DECODER_SYNDROME_VARIANT``; UNRESOLVED role, the
        unregistered variants are the offenders, in input order.

        Args:
            tags (Sequence[DecoderTag]): The tags being registered.

        Raises:
            QECXAuthoringError: If an override cites an unregistered
                variant.
        """
        registered = self.syndrome_measurements.variants
        offenders: list[SyndromeMeasurementVariant] = []
        for tag in tags:
            for variant in tag.overrides:
                if registered.get(variant.name) is variant:
                    continue
                if not any(offender is variant for offender in offenders):
                    offenders.append(variant)
        if offenders:
            names = ", ".join(repr(offender.name) for offender in offenders)
            raise QECXAuthoringError(
                f"tag overrides cite the unregistered syndrome-measurement variants {names}",
                rule=rules.DECODER_SYNDROME_VARIANT, offenders=offenders)

    def _check_override_registers(self, tags: Sequence[DecoderTag]) -> None:
        """Reject a tag override citing a register that is not listed in its variant's ``syndrome_cregs``.

        Mirrors ``DECODER_SYNDROME_CREG`` for a register absent from the
        variant's circuit and ``DECODER_SYNDROME_CREG_DECLARED`` for one
        in the circuit that ``syndrome_cregs`` does not list; the first
        is checked before the second. UNRESOLVED role, the offending
        registers are the offenders, in input order, no model object
        pinpointing at the same granularity.

        Args:
            tags (Sequence[DecoderTag]): The tags being registered.

        Raises:
            QECXAuthoringError: If an override cites a register that is
                not a register of the variant's circuit, or, when every
                cited register is a register of the circuit, one the
                variant's ``syndrome_cregs`` does not list.
        """
        undeclared: list[ClassicalRegister] = []
        unlisted: list[ClassicalRegister] = []
        for tag in tags:
            for variant, by_register in tag.overrides.items():
                cregs = {register.name: register for register in variant.circuit.cregs}
                listed = {cregs[decl.name] for decl in variant.syndrome_cregs or ()}
                for register in by_register:
                    if register not in cregs.values():
                        undeclared.append(register)
                    elif register not in listed:
                        unlisted.append(register)
        if undeclared:
            names = ", ".join(repr(register.name) for register in undeclared)
            raise QECXAuthoringError(
                f"tag overrides cite the registers {names}, which are not registers of their variant",
                rule=rules.DECODER_SYNDROME_CREG, offenders=undeclared)
        if unlisted:
            names = ", ".join(repr(register.name) for register in unlisted)
            raise QECXAuthoringError(
                f"tag overrides cite the registers {names}, which their variant's syndrome_cregs "
                f"does not list",
                rule=rules.DECODER_SYNDROME_CREG_DECLARED, offenders=unlisted)

    def _check_override_refs(self, tags: Sequence[DecoderTag]) -> None:
        """Reject an override tag value whose parametric reference yields no entry.

        Mirrors ``DECODER_REF``; INPUT role, the offending references
        are the offenders, in input order.

        Args:
            tags (Sequence[DecoderTag]): The tags being registered.

        Raises:
            QECXAuthoringError: If an override value carries a reference
                that does not resolve.
        """
        offenders: list[ParametricRef] = []
        for tag in tags:
            for by_register in tag.overrides.values():
                for value in by_register.values():
                    offenders.extend(self._unresolved_tag_refs(value))
        if offenders:
            paths = ", ".join(repr(reference.path) for reference in offenders)
            raise QECXAuthoringError(
                f"the tag value references {paths} address no value of the document",
                rule=rules.DECODER_REF, offenders=offenders)

    def _check_override_lengths(self, tags: Sequence[DecoderTag]) -> None:
        """Reject an override tag value that does not match its register's size.

        Mirrors ``DECODER_SYNDROME_CREG_LENGTH``; INPUT role, the
        offending tags are the offenders, in input order.

        Args:
            tags (Sequence[DecoderTag]): The tags being registered.

        Raises:
            QECXAuthoringError: If a value list holds another number of
                entries than its register has bits.
        """
        offenders: list[DecoderTag] = []
        for tag in tags:
            for by_register in tag.overrides.values():
                if any(
                    self._tag_value_length(value) not in (None, register.size)
                    for register, value in by_register.items()
                ):
                    offenders.append(tag)
                    break
        if offenders:
            raise QECXAuthoringError(
                "override tag values hold one entry per bit of their register, and these "
                "do not",
                rule=rules.DECODER_SYNDROME_CREG_LENGTH, offenders=offenders)

    def _check_placement_keys(self, layout: QubitLayout) -> None:
        """Reject a layout placement keyed by an unregistered template entry.

        Mirrors ``LAYOUT_PLACEMENT_REG_NAME``; UNRESOLVED role, the
        unregistered entry keys are the offenders, in input order.

        Args:
            layout (QubitLayout): The layout being installed.

        Raises:
            QECXAuthoringError: If a placement is keyed by an
                unregistered entry.
        """
        registered = self._template_entries()
        offenders = [
            entry for entry in layout.qubit_placement
            if registered.get(entry.name) is not entry
        ]
        if offenders:
            names = ", ".join(repr(entry.name) for entry in offenders)
            raise QECXAuthoringError(
                f"placements are keyed by the unregistered template entries {names}",
                rule=rules.LAYOUT_PLACEMENT_REG_NAME, offenders=offenders)

    def _check_placement_entry_registered(self, entry: RegisterTemplateEntry) -> None:
        """Reject a placement recorded for an unregistered template entry.

        Mirrors ``LAYOUT_PLACEMENT_REG_NAME``; UNRESOLVED role, the
        passed entry is the offender.

        Args:
            entry (RegisterTemplateEntry): The entry the placement
                belongs to.

        Raises:
            QECXAuthoringError: If the entry is not registered.
        """
        if self._template_entries().get(entry.name) is not entry:
            raise QECXAuthoringError(
                f"template entry {entry.name!r} is not registered",
                rule=rules.LAYOUT_PLACEMENT_REG_NAME, offenders=(entry,))

    def _check_placement_requires_cell_complex(
            self, placement: CellPlacement | CoordinatePlacement) -> None:
        """Reject a cell placement recorded while the layout stores no cell complex.

        Mirrors ``LAYOUT_PLACEMENT_CELL_REQUIRES_CC``; INPUT role, the
        passed placement is the offender.

        Args:
            placement (CellPlacement | CoordinatePlacement): The
                placement being recorded.

        Raises:
            QECXAuthoringError: If a cell placement has no complex to
                address.
        """
        if isinstance(placement, CellPlacement) and self._cell_complex() is None:
            raise QECXAuthoringError(
                "a cell placement addresses cell-complex elements, and the layout stores "
                "no cell complex",
                rule=rules.LAYOUT_PLACEMENT_CELL_REQUIRES_CC, offenders=(placement,))

    def _check_placement_length(
            self, entry: RegisterTemplateEntry,
            placement: CellPlacement | CoordinatePlacement) -> None:
        """Reject a placement whose number of entries differs from the register's size.

        Mirrors ``LAYOUT_PLACEMENT_MAPPING_LEN`` for a cell placement
        and ``LAYOUT_PLACEMENT_COORD_COUNT`` for a coordinate one; INPUT
        role, the passed placement is the offender.

        Args:
            entry (RegisterTemplateEntry): The entry the placement
                belongs to.
            placement (CellPlacement | CoordinatePlacement): The
                placement being recorded.

        Raises:
            QECXAuthoringError: If the placement places another number
                of qubits or bits than the register carries.
        """
        if isinstance(placement, CellPlacement):
            length, rule = len(placement.mapping), rules.LAYOUT_PLACEMENT_MAPPING_LEN
        else:
            length, rule = len(placement.coordinates), rules.LAYOUT_PLACEMENT_COORD_COUNT
        if length != entry.size:
            raise QECXAuthoringError(
                f"the placement of register {entry.name!r} holds {length} entries but the "
                f"register has size {entry.size}",
                rule=rule, offenders=(placement,))

    def _check_placement_cell_range(
            self, placement: CellPlacement | CoordinatePlacement) -> None:
        """Reject a cell placement addressing an element the complex does not carry.

        Mirrors ``LAYOUT_PLACEMENT_VERTEX_RANGE``,
        ``LAYOUT_PLACEMENT_EDGE_RANGE``, ``LAYOUT_PLACEMENT_FACE_RANGE``
        and, for a face placement onto a faceless complex,
        ``LAYOUT_PLACEMENT_FACE_REQUIRED``; INPUT role, the passed
        placement is the offender.

        Args:
            placement (CellPlacement | CoordinatePlacement): The
                placement being recorded.

        Raises:
            QECXAuthoringError: If the complex declares no faces for a
                face placement, or an index reaches past the cell type's
                element count.
        """
        if not isinstance(placement, CellPlacement):
            return
        cell_complex = self._cell_complex()
        if placement.cell is CellType.VERTEX:
            limit, rule = cell_complex.num_vertices, rules.LAYOUT_PLACEMENT_VERTEX_RANGE
        elif placement.cell is CellType.EDGE:
            limit, rule = len(cell_complex.edges), rules.LAYOUT_PLACEMENT_EDGE_RANGE
        else:
            limit, rule = len(cell_complex.faces), rules.LAYOUT_PLACEMENT_FACE_RANGE
            if limit == 0:
                raise QECXAuthoringError(
                    "the placement is face-placed and the stored cell complex declares "
                    "no faces",
                    rule=rules.LAYOUT_PLACEMENT_FACE_REQUIRED, offenders=(placement,))
        if any(index >= limit for index in placement.mapping):
            raise QECXAuthoringError(
                f"the placement addresses a {placement.cell.value} index at or beyond the "
                f"complex's {limit}",
                rule=rule, offenders=(placement,))

    def _check_placement_coordinate_dimension(
            self, placement: CellPlacement | CoordinatePlacement) -> None:
        """Reject a coordinate placement whose tuple arity differs from the embedding dimension.

        Mirrors ``LAYOUT_PLACEMENT_COORD_DIM``; INPUT role, the passed
        placement is the offender.

        Args:
            placement (CellPlacement | CoordinatePlacement): The
                placement being recorded.

        Raises:
            QECXAuthoringError: If a coordinate tuple carries another
                number of entries than the embedding's dimension.
        """
        embedding = None if self._qubit_layout is None else self._qubit_layout.embedding
        if not isinstance(placement, CoordinatePlacement) or embedding is None:
            return
        if any(len(coordinate) != embedding.dimension for coordinate in placement.coordinates):
            raise QECXAuthoringError(
                f"the placement's coordinate tuples disagree with the embedding dimension "
                f"{embedding.dimension}",
                rule=rules.LAYOUT_PLACEMENT_COORD_DIM, offenders=(placement,))

    def _check_hinted_element(self, element: object) -> None:
        """Reject an element the document does not hold.

        Mirrors no engine rule, externalization being a writing
        concern; UNRESOLVED role, the passed element is the offender.

        Args:
            element (object): The element being hinted.

        Raises:
            QECXAuthoringError: If the document holds no such element.
        """
        held = any(candidate is element for candidate, _ in self._element_paths())
        if not held:
            raise QECXAuthoringError(
                f"{_node_label(element)} is not part of this document",
                offenders=(element,))

    def _check_payload_name(self, element: object, payload: str) -> None:
        """Reject a payload name outside the element's vocabulary.

        Mirrors no engine rule, the engine resolving a reference
        wherever it stands; INPUT role, the element carrying the named
        payload is the offender.

        Args:
            element (object): The element being hinted.
            payload (str): Name of the payload being hinted.

        Raises:
            QECXAuthoringError: If ``element`` carries no payload of
                that name.
        """
        vocabulary = _payload_names(element)
        if payload not in vocabulary:
            raise QECXAuthoringError(
                f"{_node_label(element)} carries no payload {payload!r}; "
                f"its payloads are {sorted(vocabulary)}",
                offenders=(element,))

    def _cell_complex(self) -> CellComplex | None:
        """Return the layout's cell complex, or ``None`` while the layout stores none.

        Returns:
            CellComplex | None: The stored complex.
        """
        return None if self._qubit_layout is None else self._qubit_layout.cell_complex
