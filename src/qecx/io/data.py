"""
data.py

Transport record between QECX io and the document layer.

Contents
--------
- QECXData: Frozen transport record carrying a resolved document dict together
  with its io-level context.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from beartype import beartype

from ._load_pipeline import _LoadFinding


@beartype
@dataclass(frozen=True, slots=True)
class QECXData:
    """Frozen transport record carrying a resolved document dict and its io-level context.

    The seam between the io layer and the document layer. A record
    carries fully resolved content eagerly.

    Attributes:
        content (dict): The resolved, JSON-shaped document dict.
        source (str): Display label of the origin (e.g. a file path, or
            a placeholder for an anonymous stream).
        container (Literal["inline", "archive"]): Container form the
            bytes carried: ``"inline"`` (JSON text) or ``"archive"``
            (ZIP).
        findings (tuple[_LoadFinding, ...]): io-level findings
            accumulated while reading and resolving, in document order.
        externalized (Mapping[str, str]): Document paths of
            externalized elements mapped to their archive member paths.
    """
    content: dict
    source: str
    container: Literal["inline", "archive"]
    findings: tuple[_LoadFinding, ...]
    externalized: Mapping[str, str]
