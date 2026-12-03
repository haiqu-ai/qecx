"""
metadata.py

Bibliography and document-metadata vocabulary for QECX documents.

Contents
--------
- Reference: Bibliography entry with a stable citation key; compares all
  fields, hashes on the key.
- Properties: Document provenance metadata with free-form extras.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from beartype import beartype

from ._json import _validate_json_native_mapping

# A citation key is an identifier-like token that also admits hyphens.
_REFERENCE_KEY_PATTERN: re.Pattern[str] = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")

# Metadata key reserved for the serialized form of a document's bibliography.
_RESERVED_EXTRA_KEY = "references"


@beartype
@dataclass(frozen=True, slots=True)
class Reference:
    """Single bibliography entry with a stable citation key.

    Equality compares every field, so two entries sharing a key but
    differing in content are unequal; hashing uses ``key`` only.
    Every entry carries at least one locator among ``doi``,
    ``arxiv``, and ``url``.

    Attributes:
        key (str): Stable identifier used to cite this entry; matches
            ``^[A-Za-z][A-Za-z0-9_-]*$``.
        title (str | None): Paper or resource title.
        doi (str | None): DOI without URL prefix (e.g.
            ``10.1103/PhysRevLett.97.180501``).
        arxiv (str | None): arXiv identifier (e.g. ``1108.5738`` or
            ``quant-ph/0605138``).
        url (str | None): Direct URL; a fallback locator when no DOI or
            arXiv identifier exists.
        note (str | None): Short human-readable note describing the
            reference's role.
        authors (str | None): Verbatim author list, rendered as-is.
        year (int | None): Publication year.
    """
    key: str
    title: str | None = field(default=None, hash=False)
    doi: str | None = field(default=None, hash=False)
    arxiv: str | None = field(default=None, hash=False)
    url: str | None = field(default=None, hash=False)
    note: str | None = field(default=None, hash=False)
    authors: str | None = field(default=None, hash=False)
    year: int | None = field(default=None, hash=False)

    def __post_init__(self) -> None:
        """Validate the citation key and the presence of a locator.

        Raises:
            ValueError: If ``key`` does not match
                ``^[A-Za-z][A-Za-z0-9_-]*$``, or if none of ``doi``,
                ``arxiv``, and ``url`` is set.
        """
        if not _REFERENCE_KEY_PATTERN.match(self.key):
            raise ValueError(
                f"key must match {_REFERENCE_KEY_PATTERN.pattern}, got {self.key!r}"
            )
        if self.doi is None and self.arxiv is None and self.url is None:
            raise ValueError(
                f"reference {self.key!r} must carry at least one of doi, arxiv, or url"
            )


@beartype
@dataclass(frozen=True, kw_only=True, slots=True)
class Properties:
    """Document provenance metadata with free-form extras.

    Every field is optional. ``uuid`` and ``created_date`` are never
    generated automatically, so authoring identical content twice
    yields identical documents. The bibliography is not stored here:
    reference entries are registered on the document.

    Attributes:
        uuid (str | None): UUID for content-addressable
            identification.
        author (str | tuple[str, ...] | None): Author(s) or
            organization that created the document.
        creator (str | None): Software tool and version that produced
            the document; stamped at save when unset.
        license (str | None): SPDX license identifier or URL.
        created_date (str | None): ISO 8601 creation date.
        description (str | None): Human-readable description of the
            document or code.
        extra (Mapping[str, object]): Additional free-form metadata
            keys, stored verbatim; values are JSON-native (None, bool,
            int, float, str, or lists/dicts thereof with str keys).
            The key ``"references"`` is not permitted: it is the
            serialized form of the document's bibliography. Defaults
            to an empty mapping.
    """
    uuid: str | None = None
    author: str | tuple[str, ...] | None = None
    creator: str | None = None
    license: str | None = None
    created_date: str | None = None
    description: str | None = None
    extra: Mapping[str, object] = field(default_factory=dict)

    # Contains a mapping field: unhashable by value. Set explicitly so the
    # generated __hash__ does not shadow that with a call-time TypeError.
    __hash__ = None

    def __post_init__(self) -> None:
        """Freeze ``extra`` into a read-only mapping and validate its keys.

        ``extra`` is frozen into a ``MappingProxyType`` at construction.

        Raises:
            ValueError: If any value of ``extra`` is not
                JSON-native (None, bool, int, float, str, or
                lists/dicts thereof with str keys), or if ``extra``
                contains the key ``"references"``.
        """
        if _RESERVED_EXTRA_KEY in self.extra:
            raise ValueError(
                f"extra must not carry the reserved key {_RESERVED_EXTRA_KEY!r}"
            )
        _validate_json_native_mapping(self.extra, "extra")
        object.__setattr__(self, "extra", MappingProxyType(dict(self.extra)))
