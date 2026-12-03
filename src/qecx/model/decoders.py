"""
decoders.py

Syndrome-decoder declaration vocabulary for QECX documents.

Contents
--------
- DecoderTag: Per-detector tag assigning decoder metadata to syndrome bits.
- DecoderEntry: Declaration of one supported syndrome decoder with its
  parameters and tags.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

from beartype import beartype
from qiskit import ClassicalRegister

from ._json import _validate_json_native_mapping
from .operations import SyndromeMeasurementVariant
from .parametric import ScalarRef, SequenceRef
from .registers import SyndromeSource


@beartype
@dataclass(frozen=True, kw_only=True, slots=True)
class DecoderTag:
    """Per-detector tag assigning decoder metadata to syndrome bits.

    A tag assigns one value to every detector the decoder builds from
    the code's syndrome bits. ``by_source`` is the primary assignment:
    one value per syndrome operator of a source, propagating to every
    syndrome bit recorded from that source. ``overrides`` refines it
    per syndrome-measurement variant and classical register where a
    bit's value must differ; an override takes precedence over the
    source-anchored values for the named register's bits in the named
    variant. The values are decoder-defined and opaque to the generic
    layer.

    Attributes:
        name (str): Tag name (e.g. ``"color"``).
        by_source (Mapping[SyndromeSource, Sequence[object | ScalarRef] | SequenceRef]):
            Source-anchored values: per syndrome source, a list with
            one entry per syndrome operator of that source (entries
            may mix literal values and element-wise ``ScalarRef``
            references) or a single whole-value ``SequenceRef``
            resolving to such a list. Defaults to an empty mapping.
        overrides (Mapping[SyndromeMeasurementVariant, Mapping[ClassicalRegister, Sequence[object | ScalarRef] | SequenceRef]]):
            Per-variant refinements, keyed by the live
            syndrome-measurement variant object and then by the live
            classical register object; each variant must be a
            registered syndrome-measurement variant of the owning
            document and each register listed in that variant's
            ``syndrome_cregs``, checked at document registration. Each
            value is
            a list with one entry per bit of its register (entries may
            mix literal values and element-wise ``ScalarRef``
            references) or a single whole-value ``SequenceRef``.
            Defaults to an empty mapping.
    """
    name: str
    by_source: Mapping[SyndromeSource, Sequence[object | ScalarRef] | SequenceRef] = field(default_factory=dict)
    overrides: Mapping[
        SyndromeMeasurementVariant,
        Mapping[ClassicalRegister, Sequence[object | ScalarRef] | SequenceRef],
    ] = field(default_factory=dict)

    # Contains mapping fields: unhashable by value. Set explicitly so the
    # generated __hash__ does not shadow that with a call-time TypeError.
    __hash__ = None

    def __post_init__(self) -> None:
        """Freeze the mapping fields into read-only views and validate the tag anchors an assignment.

        ``by_source`` and ``overrides`` are frozen into
        ``MappingProxyType`` views at construction.

        Raises:
            ValueError: If ``by_source`` and ``overrides`` are
                both empty (rule ``DECODER_TAG_EMPTY``).
        """
        if not self.by_source and not self.overrides:
            raise ValueError(
                f"tag {self.name!r} carries no anchors; a tag must declare at least one"
            )
        # object.__setattr__ bypasses the frozen-dataclass guard.
        object.__setattr__(self, "by_source", MappingProxyType(dict(self.by_source)))
        object.__setattr__(self, "overrides", MappingProxyType(dict(self.overrides)))


@beartype
@dataclass(frozen=True, kw_only=True, slots=True)
class DecoderEntry:
    """Declaration of one supported syndrome decoder with its parameters and tags.

    The entry's presence in a document is itself the capability
    declaration; an entry without parameters or tags is a complete,
    legal declaration.

    Attributes:
        slug (str): Short decoder name (e.g. ``"pymatching"``,
            ``"chromobius"``); the key the document stores the entry
            under.
        parameters (Mapping[str, object]): Global, non-per-detector
            settings for the decoder, opaque to the generic layer;
            values are JSON-native (None, bool, int, float, str, or
            lists/dicts thereof with str keys). Defaults to an empty
            mapping.
        tags (tuple[DecoderTag, ...]): Per-detector tags of the
            decoder; sequence input is normalized to a tuple at
            construction.
    """
    slug: str
    parameters: Mapping[str, object] = field(default_factory=dict)
    tags: Sequence[DecoderTag] = ()

    # Contains a mapping field: unhashable by value. Set explicitly so the
    # generated __hash__ does not shadow that with a call-time TypeError.
    __hash__ = None

    def __post_init__(self) -> None:
        """Freeze ``parameters``, normalize ``tags``, and validate the parameters and tag-name uniqueness.

        ``parameters`` is frozen into a ``MappingProxyType`` view and
        ``tags`` is normalized to a tuple at construction.

        Raises:
            ValueError: If any value of ``parameters`` is not
                JSON-native (None, bool, int, float, str, or
                lists/dicts thereof with str keys), or if two entries
                of ``tags`` share a name.
        """
        _validate_json_native_mapping(self.parameters, "parameters")
        object.__setattr__(self, "parameters", MappingProxyType(dict(self.parameters)))
        object.__setattr__(self, "tags", tuple(self.tags))
        seen: set[str] = set()
        for tag in self.tags:
            if tag.name in seen:
                raise ValueError(f"tags must have distinct names, got {tag.name!r} twice")
            seen.add(tag.name)
