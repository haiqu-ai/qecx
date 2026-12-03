"""
loader.py

Loader for QEC Exchange Format (QECX) files.

Contents
--------
- load_qecx: Load a QECX file from disk and return a :class:`QECXFile`
  wrapping the fully-resolved document.
"""
from __future__ import annotations

from pathlib import Path

from beartype import beartype

from ._load_pipeline import _read_and_resolve
from ..exceptions import QECXLoadError, QECXValidationFailedError
from ..qecx_file import QECXFile
from ..validation.validator import validate_qecx


def _load_resolved_dict(path: str | Path) -> dict:
    """Read a QECX file and return its fully-resolved dict.

    Format detection follows the spec: first four bytes ``PK\\x03\\x04``
    indicate a ZIP archive; anything else is treated as inline JSON. A
    leading UTF-8 BOM is stripped before detection, and the filename is
    never consulted.

    Args:
        path (str | Path): Path to the file.

    Returns:
        dict: The parsed (and ``$ref``-resolved for an archive) document.

    Raises:
        FileNotFoundError: If *path* does not exist.
        QECXLoadError: If the file cannot be parsed or contains invalid references.
    """
    data, findings, _ = _read_and_resolve(path)
    if findings:
        first = findings[0]
        if first.kind == "FILE_NOT_FOUND":
            raise FileNotFoundError(first.message)
        raise QECXLoadError(first.message)
    return data


@beartype
def load_qecx(path: str | Path, *, validate: bool = True) -> QECXFile:
    """Load a QECX file and return a :class:`QECXFile`.

    Format detection follows the spec: first four bytes ``PK\\x03\\x04``
    indicate a ZIP archive; anything else is treated as inline JSON. A
    leading UTF-8 BOM is stripped before detection, and the filename is
    never consulted.

    Args:
        path (str | Path): Path to the file.
        validate (bool): If ``True`` (default), run validation on the loaded
            document and raise :class:`QECXValidationFailedError` if any
            error-severity findings are reported; the findings seed the
            returned file's :meth:`QECXFile.validate` cache. If ``False``,
            skip validation and return the loaded document as-is.

    Returns:
        QECXFile: A new instance wrapping the resolved document.

    Raises:
        FileNotFoundError: If *path* does not exist.
        QECXLoadError: If the file cannot be parsed or contains invalid refs.
        QECXValidationFailedError: If ``validate`` is ``True`` and the
            document has one or more error-severity validation findings.
    """
    data = _load_resolved_dict(path)
    qf = QECXFile(data, source=str(Path(path).name))

    if validate:
        findings = validate_qecx(qf._data)
        # Seed the memoised cache: a later qf.validate() reuses these findings.
        qf._validation_findings = findings
        errors = [f for f in findings if f.severity == "error"]
        if errors:
            lines = [
                f"[ERROR] {f.path}: {f.message} ({f.rule_id})"
                for f in errors
            ]
            raise QECXValidationFailedError(
                f"Validation failed for {path}:\n" + "\n".join(lines)
            )

    return qf
