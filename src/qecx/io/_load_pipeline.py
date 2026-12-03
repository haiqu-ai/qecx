"""
_load_pipeline.py

Shared read / container-detect / parse / ``$ref``-resolve pipeline for
QECX documents, read from a path, a binary stream, or inline text.

The pipeline emits neutral :class:`_LoadFinding` objects. Each consumer
(the loader, the validator, and the document reader) maps findings onto
its own error surface. This module imports neither the loader nor the
validator, so it introduces no import cycle.
"""
from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, assert_never

# Container forms, detected from content.
_CONTAINER_INLINE = "inline"
_CONTAINER_ARCHIVE = "archive"

# Origin label of a stream that names no file.
_STREAM_SOURCE = "<stream>"


@dataclass(frozen=True)
class _LoadFinding:
    """A single neutral problem reported by the load pipeline.

    Attributes:
        kind (str): Machine-readable identifier; matches the validator's
            ``rule_id`` for the same condition.
        path (str): Display path to the offending location.
        message (str): Human-readable description of the problem.
    """

    kind: str
    path: str
    message: str


def _resolve_refs(
    data: Any, archive: zipfile.ZipFile, path: str = ""
) -> tuple[Any, list[_LoadFinding], dict[str, str]]:
    """Resolve ``$ref`` objects against a ``.qecx`` archive, collecting findings.

    Replaces every ``{"$ref": "..."}`` object with the referenced file's
    content, decoded as UTF-8. ``.json`` references are parsed as structured
    data, ``.txt`` references become a list of non-empty lines, and anything
    else is read as a raw string. A bad reference, including a file that is not
    UTF-8 text, yields a finding and leaves the original node in place;
    resolution continues over the rest of the document.

    Args:
        data (Any): The (sub-)document to resolve.
        archive (zipfile.ZipFile): The open ``.qecx`` ZIP archive.
        path (str): JSON path prefix for the display path of findings.

    Returns:
        tuple[Any, list[_LoadFinding], dict[str, str]]: The resolved document,
            every finding accumulated in document order, and the document path
            of each resolved reference mapped to the archive member it read.
    """
    findings: list[_LoadFinding] = []
    externalized: dict[str, str] = {}

    if isinstance(data, dict):
        if "$ref" in data:
            ref_path = data["$ref"]
            display_path = path or "<root>"
            try:
                raw = archive.read(ref_path)
            except KeyError:
                findings.append(
                    _LoadFinding(
                        "ARCHIVE_COMPLETENESS",
                        display_path,
                        f"$ref '{ref_path}' not found in archive.",
                    )
                )
                return data, findings, externalized

            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError as e:
                findings.append(
                    _LoadFinding(
                        "ARCHIVE_REF_PARSE",
                        display_path,
                        f"$ref '{ref_path}' is not UTF-8 text: {e}",
                    )
                )
                return data, findings, externalized

            # .json → parse as structured data (matrices, coordinate arrays)
            if ref_path.endswith(".json"):
                try:
                    resolved = json.loads(text)
                except json.JSONDecodeError as e:
                    findings.append(
                        _LoadFinding(
                            "ARCHIVE_REF_PARSE",
                            display_path,
                            f"$ref '{ref_path}' is not valid JSON: {e}",
                        )
                    )
                    return data, findings, externalized
            # .txt → one non-empty line per element
            elif ref_path.endswith(".txt"):
                resolved = [line for line in text.splitlines() if line.strip()]
            else:
                # Everything else (.qasm, etc.) → raw UTF-8 string
                resolved = text
            return resolved, findings, {path: ref_path}

        # Regular dict: recurse into values
        resolved_dict: dict[str, Any] = {}
        for key, value in data.items():
            child_path = f"{path}.{key}" if path else key
            resolved_value, child_findings, child_externalized = _resolve_refs(
                value, archive, child_path
            )
            resolved_dict[key] = resolved_value
            findings.extend(child_findings)
            externalized.update(child_externalized)
        return resolved_dict, findings, externalized

    if isinstance(data, list):
        resolved_list: list[Any] = []
        for i, item in enumerate(data):
            child_path = f"{path}[{i}]"
            resolved_item, child_findings, child_externalized = _resolve_refs(
                item, archive, child_path
            )
            resolved_list.append(resolved_item)
            findings.extend(child_findings)
            externalized.update(child_externalized)
        return resolved_list, findings, externalized

    # Scalar: return as-is
    return data, findings, externalized


def _inline_content(
    source: bytes | str, origin: str = "Document"
) -> tuple[Any | None, list[_LoadFinding]]:
    """Parse inline JSON content into a document dict, collecting findings.

    Bytes are decoded as UTF-8, skipping a leading UTF-8 BOM; bytes that
    are not UTF-8 yield a finding.

    Args:
        source (bytes | str): Inline JSON content, as text or as the
            bytes read from a file.
        origin (str): What the content is, naming the offender in the
            findings' messages.

    Returns:
        tuple[Any | None, list[_LoadFinding]]: The parsed document and the
            findings; the document is ``None`` exactly when a finding was
            collected.
    """
    if isinstance(source, str):
        text = source
    elif isinstance(source, bytes):
        try:
            text = source.decode("utf-8-sig")
        except UnicodeDecodeError as e:
            return None, [
                _LoadFinding("JSON_PARSE_ERROR", "<file>", f"{origin} is not UTF-8 text: {e}")
            ]
    else:
        assert_never(source)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        return None, [
            _LoadFinding("JSON_PARSE_ERROR", "<file>", f"{origin} is not valid JSON: {e}")
        ]
    if not isinstance(data, dict):
        return None, [
            _LoadFinding(
                "JSON_SCHEMA", "<root>", f"{origin} top-level value must be a JSON object."
            )
        ]
    return data, []


def _archive_content(
    raw: bytes,
) -> tuple[Any | None, list[_LoadFinding], dict[str, str]]:
    """Read a ZIP archive's manifest and resolve its ``$ref`` objects.

    Args:
        raw (bytes): The archive bytes.

    Returns:
        tuple[Any | None, list[_LoadFinding], dict[str, str]]: The resolved
            manifest, the findings, and the document path of each resolved
            reference mapped to the archive member it read. The manifest is
            ``None`` exactly when the archive, its manifest, or the manifest's
            top-level value could not be read.
    """
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            try:
                manifest_raw = archive.read("manifest.json")
            except KeyError:
                return (
                    None,
                    [
                        _LoadFinding(
                            "QECX_MANIFEST_MISSING",
                            "<file>",
                            "Archive lacks manifest.json.",
                        )
                    ],
                    {},
                )
            manifest, findings = _inline_content(manifest_raw, "manifest.json")
            if manifest is None:
                return None, findings, {}
            return _resolve_refs(manifest, archive)
    except zipfile.BadZipFile as e:
        return (
            None,
            [
                _LoadFinding(
                    "QECX_BAD_ARCHIVE",
                    "<file>",
                    f"Not a valid ZIP archive: {e}",
                )
            ],
            {},
        )


def _resolve_bytes(
    raw: bytes,
) -> tuple[Any | None, list[_LoadFinding], str, dict[str, str]]:
    """Detect the container form of document bytes, parse, and resolve them.

    Detection follows the spec: first four bytes ``PK\\x03\\x04`` indicate a ZIP
    archive; anything else is treated as inline JSON. A leading UTF-8 BOM is
    stripped before detection, and the file extension is never consulted.

    Args:
        raw (bytes): The document bytes.

    Returns:
        tuple[Any | None, list[_LoadFinding], str, dict[str, str]]: The
            resolved document, the findings, the container form
            (``"inline"`` or ``"archive"``), and the document path of each
            resolved reference mapped to the archive member it read. The
            document is ``None`` if and only if a fatal parse error
            occurred, in which case the findings hold exactly that one
            finding. Non-fatal ``$ref`` errors return the partially-resolved
            document together with the collected reference findings.
    """
    # Strip optional UTF-8 BOM so the detection bytes are accurate
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]

    # ZIP magic bytes (PK\x03\x04) → archive container
    if raw[:4] == b"PK\x03\x04":
        content, findings, externalized = _archive_content(raw)
        return content, findings, _CONTAINER_ARCHIVE, externalized

    content, findings = _inline_content(raw)
    return content, findings, _CONTAINER_INLINE, {}


def _read_bytes(
    source: str | Path | BinaryIO | io.BufferedIOBase,
) -> tuple[bytes | None, list[_LoadFinding], str]:
    """Read a document's bytes from a path or a readable binary stream.

    Args:
        source (str | Path | BinaryIO | io.BufferedIOBase): Path to the file, or a readable
            binary stream.

    Returns:
        tuple[bytes | None, list[_LoadFinding], str]: The bytes, the findings,
            and the origin label; the bytes are ``None`` exactly when a
            finding was collected. A stream naming no file is labelled with a
            placeholder.
    """
    if isinstance(source, (str, Path)):
        file_path = Path(source)
        if not file_path.exists():
            return (
                None,
                [_LoadFinding("FILE_NOT_FOUND", "<file>", f"File not found: {source}")],
                str(source),
            )
        return file_path.read_bytes(), [], str(source)
    name = getattr(source, "name", None)
    return source.read(), [], name if isinstance(name, str) else _STREAM_SOURCE


def _read_and_resolve_source(
    source: str | Path | BinaryIO | io.BufferedIOBase,
) -> tuple[Any | None, list[_LoadFinding], str, dict[str, str], str]:
    """Read, container-detect, parse, and ``$ref``-resolve a QECX document.

    Args:
        source (str | Path | BinaryIO | io.BufferedIOBase): Path to the file, or a readable
            binary stream.

    Returns:
        tuple[Any | None, list[_LoadFinding], str, dict[str, str], str]: The
            resolved document, the findings, the container form, the document
            path of each resolved reference mapped to the archive member it
            read, and the origin label. The document is ``None`` if and only
            if a fatal read or parse error occurred, in which case the
            findings hold exactly that one finding.
    """
    raw, findings, label = _read_bytes(source)
    if raw is None:
        return None, findings, _CONTAINER_INLINE, {}, label
    content, findings, container, externalized = _resolve_bytes(raw)
    return content, findings, container, externalized, label


def _read_and_resolve(
    path: str | Path,
) -> tuple[Any | None, list[_LoadFinding], str]:
    """Read, container-detect, parse, and ``$ref``-resolve a QECX file.

    Container detection follows the spec: first four bytes ``PK\\x03\\x04``
    indicate a ZIP archive; anything else is treated as inline JSON. A leading
    UTF-8 BOM is stripped before detection.

    Args:
        path (str | Path): Path to the file.

    Returns:
        tuple[Any | None, list[_LoadFinding], str]: The resolved document, the
            findings, and the container form (``"inline"`` or ``"archive"``).
            ``data`` is ``None`` if and only if a fatal read or parse error
            occurred, in which case the findings hold exactly that one finding.
            Non-fatal ``$ref`` errors return the partially-resolved document
            together with the collected reference findings.
    """
    content, findings, container, _, _ = _read_and_resolve_source(path)
    return content, findings, container
