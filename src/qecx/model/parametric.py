"""
parametric.py

Parametric-reference vocabulary for QECX documents.

Contents
--------
- ParametricRef: Dot-notation reference to another field of the same
  document; extendable base of the reference-node family.
- ScalarRef: Parametric reference resolving to one value.
- SequenceRef: Parametric reference resolving to a list of values.
- ref: Entry point opening a reference chain anchored at a document
  section.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from functools import lru_cache
from types import MappingProxyType, UnionType
from typing import get_args, get_origin, get_type_hints

from beartype import beartype

from .code import (
    CSSCodeData,
    StabilizerCodeData,
    SubsystemCSSCodeData,
    SubsystemStabilizerCodeData,
)
from .layout import QubitLayout

# Reserved attribute name opening a projection, and the path segment it writes.
_PROJECTION_WORD = "each"
_PROJECTION_SEGMENT = "*"

# Document section key -> model classes whose field tables the section's paths walk;
# doubles as the anchor lookup, since an anchor type maps to the section listing it.
_SECTION_ANCHORS: dict[str, tuple[type, ...]] = {
    "code": (CSSCodeData, StabilizerCodeData, SubsystemCSSCodeData, SubsystemStabilizerCodeData),
    "qubit_layout": (QubitLayout,),
}


@dataclass(frozen=True, slots=True)
class _Cursor:
    """Position of a walk: what a path addresses and where it can go next.

    Attributes:
        field_owners (tuple[type, ...]): Model classes whose dataclass
            field tables the next attribute name is looked up in.
        scalar (bool): Whether the addressed field resolves to one
            value rather than to a structure or a sequence.
        item (_Cursor | None): Position a projection over the addressed
            field reaches, or ``None`` when the field is not a sequence.
    """
    field_owners: tuple[type, ...]
    scalar: bool
    item: _Cursor | None


@lru_cache(maxsize=None)
def _field_annotations(model_class: type) -> Mapping[str, object]:
    """Return the resolved annotation of each dataclass field of a model class.

    Args:
        model_class (type): Class whose dataclass field table is read.

    Returns:
        Mapping[str, object]: Read-only view of the resolved annotation
        per field name, empty for a class that is not a dataclass.
    """
    if not is_dataclass(model_class):
        return MappingProxyType({})
    hints = get_type_hints(model_class)
    return MappingProxyType({entry.name: hints[entry.name] for entry in fields(model_class)})


def _union_arms(annotation: object) -> tuple[object, ...]:
    """Return the arms of a union annotation, ``None`` dropped.

    Args:
        annotation (object): Resolved field annotation.

    Returns:
        tuple[object, ...]: Union arms other than ``None``, or the
        annotation on its own when it is not a union.
    """
    if get_origin(annotation) is UnionType:
        return tuple(arm for arm in get_args(annotation) if arm is not type(None))
    return (annotation,)


def _sequence_element(annotation: object) -> object | None:
    """Return the element annotation of a sequence annotation.

    Args:
        annotation (object): Resolved field annotation.

    Returns:
        object | None: Element annotation, or ``None`` when the
        annotation addresses no sequence.
    """
    origin = get_origin(annotation)
    if not isinstance(origin, type) or not issubclass(origin, Sequence):
        return None
    args = get_args(annotation)
    return args[0] if args else None


def _cursor_for_annotation(annotation: object) -> _Cursor:
    """Return the walk position a field of the given annotation addresses.

    Args:
        annotation (object): Resolved field annotation.

    Returns:
        _Cursor: Position addressing that field.
    """
    arms = _union_arms(annotation)
    field_owners = tuple(arm for arm in arms if isinstance(arm, type) and is_dataclass(arm))
    scalar = False
    item: _Cursor | None = None
    for arm in arms:
        element = _sequence_element(arm)
        if element is not None:
            item = _cursor_for_annotation(element)
        elif arm not in field_owners:
            scalar = True
    return _Cursor(field_owners=field_owners, scalar=scalar, item=item)


def _step(cursor: _Cursor, segment: str, path: str) -> _Cursor:
    """Return the walk position one segment beyond a path.

    Args:
        cursor (_Cursor): Position ``path`` addresses.
        segment (str): Field key, or the projection segment, to walk.
        path (str): Path the segment extends, named in error messages.

    Returns:
        _Cursor: Position the extended path addresses.

    Raises:
        ValueError: If a projection segment follows a field that is not
            a sequence, or if ``segment`` matches no field of the classes
            ``cursor`` addresses.
    """
    if segment == _PROJECTION_SEGMENT:
        if cursor.item is None:
            raise ValueError(f"path {path!r} addresses no sequence to project over")
        return cursor.item
    for owner in cursor.field_owners:
        annotations = _field_annotations(owner)
        if segment in annotations:
            return _cursor_for_annotation(annotations[segment])
    raise ValueError(f"{segment!r} matches no field addressed by path {path!r}")


def _cursor_for_path(path: str) -> _Cursor:
    """Return the walk position a canonical path addresses.

    Args:
        path (str): Canonical dot-notation path led by a document
            section key.

    Returns:
        _Cursor: Position the last segment of ``path`` addresses.

    Raises:
        ValueError: If the leading segment names no document section, or
            if a later segment matches no field of the classes the
            preceding segments address.
    """
    segments = path.split(".")
    field_owners = _SECTION_ANCHORS.get(segments[0])
    if field_owners is None:
        raise ValueError(f"path {path!r} is led by no document section key")
    cursor = _Cursor(field_owners=field_owners, scalar=False, item=None)
    for index, segment in enumerate(segments[1:], start=1):
        cursor = _step(cursor, segment, ".".join(segments[:index]))
    return cursor


@beartype
@dataclass(frozen=True, slots=True)
class ParametricRef:
    """Dot-notation reference to another field of the same document.

    Serializes raw as ``{"ref": path}`` and is never replaced by its
    resolved value when a document is written; consumers resolve it
    when reading the owning section. References of the same class are
    equal exactly when their canonical paths are equal, and hash
    accordingly.

    Attribute access extends the path into new frozen nodes. A node of
    this base class addresses a structured field and is an
    intermediate step of a chain only: document fields accept the
    ``ScalarRef`` and ``SequenceRef`` subclasses, never the bare base
    class, so an unfinished chain is rejected at the type level.

    Attributes:
        path (str): Canonical dot-notation path addressing a field of
            the document (e.g. ``"code.d"``,
            ``"qubit_layout.cell_complex.faces.*.color"``).
    """
    path: str

    def __post_init__(self) -> None:
        """Validate the dot-path shape of ``path``.

        Raises:
            ValueError: If ``path`` is empty, contains empty
                segments, or contains more than one ``*`` projection
                segment.
        """
        if not self.path:
            raise ValueError(f"path must not be empty, got {self.path!r}")
        segments = self.path.split(".")
        if not all(segments):
            raise ValueError(f"path must not contain empty segments, got {self.path!r}")
        if segments.count(_PROJECTION_SEGMENT) > 1:
            raise ValueError(
                f"path must carry at most one {_PROJECTION_SEGMENT!r} projection segment, "
                f"got {self.path!r}"
            )

    def __getattr__(self, name: str) -> ParametricRef:
        """Extend the path by one step into a new frozen node.

        The returned node's kind follows the dataclass field tables of
        the walked model classes: ``ScalarRef`` for a field resolving
        to one value, ``SequenceRef`` for a projection over a sequence
        field, and the extendable ``ParametricRef`` base for a
        structured field. ``each`` is the reserved projection word: it
        appends a ``*`` segment that maps the remainder of the chain
        over the preceding sequence field. Each attribute name resolves to its
        document-key path segment.

        Args:
            name (str): Attribute name to walk from the current node.

        Returns:
            ParametricRef: New frozen node carrying the extended path.

        Raises:
            AttributeError: If ``name`` is a dunder or single-underscore
                reserved name, so ``copy.deepcopy`` and ``hasattr``
                probes fall through to normal attribute handling rather
                than extending the path.
            ValueError: If ``name`` is an ordinary name matching no
                field of the model classes the current node addresses
                (typo safety); if ``each`` is accessed on a node not
                addressing a sequence field; if ``each`` is accessed
                while the path already carries its one projection; or
                if the path's leading segment names no walkable
                section.
        """
        if name.startswith("_"):
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")
        if name == _PROJECTION_WORD:
            if _PROJECTION_SEGMENT in self.path.split("."):
                raise ValueError(
                    f"path {self.path!r} already carries its one "
                    f"{_PROJECTION_SEGMENT!r} projection segment"
                )
            segment = _PROJECTION_SEGMENT
        else:
            segment = name
        # The frozen node carries the path alone, so the walk position is re-derived from it.
        cursor = _step(_cursor_for_path(self.path), segment, self.path)
        path = f"{self.path}.{segment}"
        if not cursor.scalar:
            return ParametricRef(path)
        if _PROJECTION_SEGMENT in path.split("."):
            return SequenceRef(path)
        return ScalarRef(path)


@beartype
@dataclass(frozen=True, slots=True)
class ScalarRef(ParametricRef):
    """Parametric reference resolving to one value.

    Accepted wherever the format admits a parametric scalar:
    error-correction-cycle repeat counts and element-wise decoder tag
    values. Produced by ``ref()`` chains reaching a scalar field; direct
    construction (``ScalarRef("some.path")``) covers paths the walker
    cannot reach.

    Attributes:
        path (str): Canonical dot-notation path addressing one scalar
            field of the document (e.g. ``"code.d"``).
    """


@beartype
@dataclass(frozen=True, slots=True)
class SequenceRef(ParametricRef):
    """Parametric reference resolving to a list of values.

    Accepted wherever the format admits a whole-value parametric list:
    decoder tag value lists. Produced by ``each`` projections in
    ``ref()`` chains, whose ``*`` segment maps the remaining path over
    a sequence field, one resolved value per element; direct
    construction (``SequenceRef("some.path")``) covers paths the walker
    cannot reach.

    Attributes:
        path (str): Canonical dot-notation path resolving to a list of
            values (e.g. ``"qubit_layout.cell_complex.faces.*.color"``).
    """


@beartype
def ref(anchor: object) -> ParametricRef:
    """Open a reference chain anchored at a document section.

    Accepts a model section object or its class; walks are driven by
    the dataclass field tables of the model classes, not by instance
    data, so a chain can be built without a populated section (e.g.
    over an empty sequence field). The document section, and with it
    the leading path segment, is inferred from the anchor type.
    Attribute access on the returned node extends the chain; ``each``
    projects over a sequence field. Paths the walker cannot reach are
    addressed by direct construction (``ScalarRef("some.path")``).

    Args:
        anchor (object): Model section object, or model section class,
            anchoring the chain (e.g. a code-data object or class).

    Returns:
        ParametricRef: Extendable root node addressing the anchored
        section.

    Raises:
        ValueError: If the anchor type maps to no document
            section.

    Examples:
        ``ref(code).d`` yields ``ScalarRef("code.d")``.

        ``ref(code).d.X`` yields ``ScalarRef("code.d.X")``.

        ``ref(layout).cell_complex.faces.each.color`` yields
        ``SequenceRef("qubit_layout.cell_complex.faces.*.color")``.
    """
    anchor_class = anchor if isinstance(anchor, type) else type(anchor)
    for section, anchor_classes in _SECTION_ANCHORS.items():
        if issubclass(anchor_class, anchor_classes):
            return ParametricRef(section)
    raise ValueError(f"{anchor_class.__name__} maps to no document section")
