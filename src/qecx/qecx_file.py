"""
qecx_file.py

In-memory representation of a loaded QEC Exchange Format document.

Contents
--------
- QECXFile: dataclass wrapper around a resolved QECX document with read-only
  accessors; obtain a viewer via ``QECXFile.view()``.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
from typing import Any, TYPE_CHECKING

from beartype import beartype

from .validation.validator import ValidationError, validate_qecx, _resolve_ref

if TYPE_CHECKING:
    from .viewer import QECXViewer, ViewerConfig


@dataclass(slots=True, init=False)
class QECXFile:
    """Loaded QECX file with structured property access.

    Holds the resolved document dict and an optional ``source`` label. Display
    methods live on :class:`QECXViewer`; obtain one via :meth:`view`.

    Equality compares the underlying ``_data`` dict; ``source`` is excluded so
    two files loaded from different paths but with identical content are equal.
    The amend-after-import idiom: ``data = qf.to_dict(); ...mutate...;
    qf2 = QECXFile(data=data, source=qf.source); qf2.validate()``.

    Args:
        data (dict): The fully-resolved QECX data dictionary.
        source (str): Display name for the source file (e.g. filename).

    Attributes:
        source (str): Display name for the source file (e.g. filename).
    """

    _data: dict
    source: str = field(default="", compare=False)
    _validation_findings: list[ValidationError] | None = field(
        default=None, compare=False)

    @beartype
    def __init__(self, data: dict, *, source: str = "") -> None:
        self._data = data
        self.source = source
        self._validation_findings = None

    # -- Raw access --------------------------------------------------------

    def to_dict(self) -> dict:
        """Return a deep copy of the underlying data dictionary.

        Use this for amend-after-import: mutate the returned dict freely
        and pass it back into ``QECXFile(data=...)`` to construct an
        independent file.
        """
        return copy.deepcopy(self._data)

    def validate(self) -> list[ValidationError]:
        """Validate this file's data against schema and semantic rules.

        Findings are computed once and memoised; subsequent calls return
        them without re-running validation. The cache reflects the
        document as it stood at first validation: mutating the underlying
        data through the section-property references is unsupported and
        can leave the cache stale, while the amend-after-import idiom
        constructs a new ``QECXFile`` that starts unvalidated.

        Returns:
            list[ValidationError]: All findings (warnings and errors), as
            a fresh list per call. An empty list means the document is
            valid.
        """
        if self._validation_findings is None:
            self._validation_findings = validate_qecx(self._data)
        return list(self._validation_findings)

    @property
    def code(self) -> dict:
        """The ``code`` section."""
        return self._data.get("code", {})

    @property
    def register_template(self) -> dict:
        """The ``register_template`` section."""
        return self._data.get("register_template", {})

    @property
    def operations(self) -> dict:
        """The ``operations`` section."""
        return self._data.get("operations", {})

    @property
    def properties(self) -> dict:
        """The ``properties`` section."""
        return self._data.get("properties", {})

    @property
    def qubit_layout(self) -> dict | None:
        """The ``qubit_layout`` section, or ``None`` if absent."""
        return self._data.get("qubit_layout")

    @property
    def error_correction_cycle(self) -> dict:
        """The ``error_correction_cycle`` section with parametric ``repeat``
        references resolved to integers.

        Every ``{"ref": "<dot.path>"}`` value on a cycle-level or
        step-level ``repeat`` field is replaced by the integer the
        root-anchored dot-path (e.g. ``code.d``) addresses in the
        document. Returns a derived deep copy, fresh per access.

        Raises:
            ValueError: If a ``repeat`` reference is not a dot-path
                string, does not resolve to a field of the document,
                or resolves to a non-integer. Validation guarantees
                resolvability, so only documents that skipped or
                failed validation can raise.
        """
        section = copy.deepcopy(self._data.get("error_correction_cycle", {}))
        for variant in section.get("variants", {}).values():
            if not isinstance(variant, dict):
                continue
            self._resolve_repeat_in_place(variant)
            for step in variant.get("steps", []):
                if isinstance(step, dict):
                    self._resolve_repeat_in_place(step)
        return section

    def _resolve_repeat_in_place(self, owner: dict) -> None:
        """Replace a ``{"ref": ...}`` repeat in ``owner`` with its integer."""
        repeat = owner.get("repeat")
        if not isinstance(repeat, dict):
            return
        ref_path = repeat.get("ref")
        if not isinstance(ref_path, str):
            raise ValueError(
                f"repeat ref must be a dot-path string, got {ref_path!r}")
        value: Any = self._data
        for part in ref_path.split("."):
            if not (isinstance(value, dict) and part in value):
                raise ValueError(
                    f"repeat ref '{ref_path}' does not resolve to a field "
                    f"in the document")
            value = value[part]
        if not isinstance(value, int):
            raise ValueError(
                f"repeat ref '{ref_path}' resolves to "
                f"{type(value).__name__}, not an integer")
        owner["repeat"] = value

    @property
    def decoder_config(self) -> dict | None:
        """The ``decoder_config`` section with parametric references resolved,
        or ``None`` if the section is absent.

        Every ``{"ref": "<dot.path>"}`` value is replaced by the value the
        dot-path, anchored at the ``code`` or ``qubit_layout``
        section, addresses in the document: a single ``*``
        projection segment resolves to a list, otherwise to a scalar.
        Returns a derived deep copy, fresh per access; resolution never
        mutates the underlying data, so ``to_dict()`` preserves the raw
        references.

        Raises:
            ValueError: If a reference does not resolve. Validation
                guarantees resolvability, so only documents that skipped or
                failed validation can raise.
        """
        section = self._data.get("decoder_config")
        if section is None:
            return None
        section = copy.deepcopy(section)
        self._resolve_refs_in_place(section)
        return section

    def _resolve_refs_in_place(self, obj: Any) -> None:
        """Replace every ``{"ref": ...}`` in ``obj`` with its resolved value."""
        if isinstance(obj, dict):
            for key, value in obj.items():
                if isinstance(value, dict) and isinstance(value.get("ref"), str):
                    obj[key] = _resolve_ref(value, self._data)[1]
                else:
                    self._resolve_refs_in_place(value)
        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                if isinstance(item, dict) and isinstance(item.get("ref"), str):
                    obj[i] = _resolve_ref(item, self._data)[1]
                else:
                    self._resolve_refs_in_place(item)

    # -- Derived properties ------------------------------------------------

    @property
    def name(self) -> str:
        """Human-readable code name."""
        return self.code.get("name", self.source or "unnamed")

    @property
    def code_type(self) -> str:
        """Code type string from ``code.code_type`` (``"unknown"`` if absent)."""
        return self.code.get("code_type", "unknown")

    @property
    def n(self) -> int:
        """Number of physical qubits per code block (``code.n``)."""
        return self.code.get("n", 0)

    @property
    def k(self) -> int:
        """Number of logical qubits per code block (``code.k``)."""
        return self.code.get("k", 0)

    @property
    def d(self) -> Any:
        """Code distance (``code.d``). An integer for symmetric codes or a dict
        (``{"X": ..., "Z": ...}``) for asymmetric-distance codes."""
        return self.code.get("d", "?")

    @property
    def params_str(self) -> str:
        """Formatted parameter string like ``[[7,1,3]]``."""
        d = self.d
        if isinstance(d, dict):
            d_str = f"{d.get('X', '?')}/{d.get('Z', '?')}"
        else:
            d_str = str(d)
        return f"[[{self.n},{self.k},{d_str}]]"

    # -- repr --------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"QECXFile(name={self.name!r}, "
            f"params={self.params_str}, "
            f"source={self.source!r})"
        )

    # -- Viewer access -----------------------------------------------------

    @beartype
    def view(self, config: ViewerConfig | None = None, **overrides: Any) -> QECXViewer:
        """Return a viewer over this file for display methods.

        The viewer's settings start from ``config`` when given, otherwise
        from ``DEFAULT_VIEWER_CONFIG`` as currently set, with ``overrides``
        applied on top. The viewer holds a new :class:`ViewerConfig`:
        neither ``config`` nor ``DEFAULT_VIEWER_CONFIG`` is modified, and
        later changes to either do not reach the returned viewer.

        Args:
            config (ViewerConfig | None): Base settings for the viewer.
                ``None`` (default) uses ``DEFAULT_VIEWER_CONFIG``.
            **overrides (Any): Viewer settings for this call, keyed by
                :class:`ViewerConfig` field name (for example
                ``circuit_mode="text"``).

        Returns:
            QECXViewer: Viewer over this file.

        Raises:
            TypeError: If a key of ``overrides`` is not a
                :class:`ViewerConfig` field.
        """
        from .viewer import DEFAULT_VIEWER_CONFIG, QECXViewer
        base = DEFAULT_VIEWER_CONFIG if config is None else config
        return QECXViewer(self, replace(base, **overrides))

    # -- Jupyter display ---------------------------------------------------

    def _repr_html_(self, circuit_scale: float = 0.8,
                    circuit_fold: int = -1) -> str:
        return self.view()._repr_html_(
            circuit_scale=circuit_scale, circuit_fold=circuit_fold,
        )
