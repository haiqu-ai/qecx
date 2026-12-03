"""
_write_pipeline.py

Emission of a resolved QECX document dict as inline JSON text or as an archive.

The write-side counterpart of the load pipeline, working on the document
dict alone: it picks the payloads that become archive members, rewrites
them as ``$ref`` nodes, and writes the bytes to a path or a binary
stream. The resulting members decide the envelope: a document that
places none is written as inline JSON text. JSON is emitted
canonically, so the same content written twice yields the same bytes:
two spaces of indentation per level and one entry per line, a non-empty
list of JSON scalars on a single line, and non-ASCII characters as
unescaped UTF-8 text.

Contents
--------
- _AUTO_THRESHOLD_BYTES: Payload size from which an automatic decision externalizes.
- _inline_text: Return one document dict as inline JSON text.
- _write_document: Write one document dict to a path or a writable binary stream.
"""
from __future__ import annotations

import io
import json
import re
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, BinaryIO

from ._serialize import _EMISSION_INDENT, _encloses, _Payload, _payload_sites

# Member every archive carries, holding the document with its externalized
# values replaced by reference nodes.
_MANIFEST_MEMBER = "manifest.json"

# Layout modes. "preserve" follows the document's dispositions, the three
# others decide every payload themselves; "inline" needs no branch of its own.
_LAYOUT_PRESERVE = "preserve"
_LAYOUT_INLINE = "inline"
_LAYOUT_AUTO = "auto"
_LAYOUT_EXTERNAL = "external"

# Payload size from which an automatic decision externalizes, in bytes of the
# serialized payload; the default of the writers' threshold parameter.
_AUTO_THRESHOLD_BYTES = 1024

# Earliest timestamp a ZIP entry admits, stamped on every member so identical
# content written twice yields identical archives.
_ARCHIVE_TIMESTAMP = (1980, 1, 1, 0, 0, 0)

# Member suffixes the payload emissions are chosen by: one Pauli operator or
# one circuit line per line, every other payload as JSON.
_LINES_SUFFIX = ".txt"
_TEXT_SUFFIX = ".qasm"


# Encoder of every JSON scalar and every single-line list: the separators of
# json.dumps, with non-ASCII characters kept as they are rather than escaped.
_ONE_LINE_ENCODER = json.JSONEncoder(ensure_ascii=False)

# A surrogate code point has no UTF-8 encoding, so it stays escaped as
# json.dumps escapes it; only string content can hold one.
_SURROGATE = re.compile("[\ud800-\udfff]")


def _one_line_text(value: Any) -> str:
    """Return one JSON scalar or list of scalars on a single line.

    Args:
        value (Any): The value to serialize.

    Returns:
        str: The JSON text, non-ASCII characters unescaped except
        surrogate code points, which are written as ``\\uXXXX`` escapes.

    Raises:
        TypeError: If the value is not one JSON represents.
    """
    return _SURROGATE.sub(lambda match: f"\\u{ord(match.group()):04x}", _ONE_LINE_ENCODER.encode(value))


def _is_json_scalar(value: Any) -> bool:
    """Return whether one value is emitted as a JSON scalar.

    Args:
        value (Any): The value to classify.

    Returns:
        bool: ``True`` for a string, a number, a boolean, or ``None``.
    """
    return value is None or isinstance(value, (str, int, float))


def _json_fragment(value: Any, depth: int) -> str:
    """Return one JSON value in the canonical emission, without a closing newline.

    A non-empty list holding JSON scalars only sits on one line, its
    items separated by a comma and a space. Every other non-empty list
    and every non-empty object breaks after its opening bracket, puts
    each entry on its own line indented one level deeper than itself,
    and closes on a line of its own; an empty one is its bracket pair.
    Scalars, strings and numbers alike, are written as ``json.dumps``
    writes them, non-ASCII characters left unescaped apart from
    surrogate code points.

    Args:
        value (Any): The value to serialize.
        depth (int): Nesting depth of the value, zero at the top of the
            emitted text.

    Returns:
        str: The JSON text, its first line unindented.

    Raises:
        TypeError: If the value holds an object key other than a
            string, or a value JSON does not represent.
    """
    if isinstance(value, dict):
        if not value:
            return "{}"
        for key in value:
            if not isinstance(key, str):
                raise TypeError(f"JSON object keys must be str, not {type(key).__name__}")
        entries = [
            f"{_one_line_text(key)}: {_json_fragment(item, depth + 1)}"
            for key, item in value.items()
        ]
        opening, closing = "{", "}"
    elif isinstance(value, (list, tuple)):
        if not value or all(_is_json_scalar(item) for item in value):
            return _one_line_text(value)
        entries = [_json_fragment(item, depth + 1) for item in value]
        opening, closing = "[", "]"
    else:
        # A scalar, or a value the encoder rejects.
        return _one_line_text(value)
    indentation = " " * ((depth + 1) * _EMISSION_INDENT)
    body = f",\n{indentation}".join(entries)
    return f"{opening}\n{indentation}{body}\n{' ' * (depth * _EMISSION_INDENT)}{closing}"


def _json_text(value: Any) -> str:
    """Return one JSON value in the canonical emission.

    Args:
        value (Any): The value to serialize.

    Returns:
        str: The JSON text as :func:`_json_fragment` lays it out,
        newline-terminated.

    Raises:
        TypeError: If the value holds an object key other than a
            string, or a value JSON does not represent.
    """
    return _json_fragment(value, 0) + "\n"


def _lines_text(lines: Sequence[str]) -> str:
    """Return one list of strings in the canonical line-per-entry emission.

    Args:
        lines (Sequence[str]): The entries to serialize.

    Returns:
        str: One entry per line, each newline-terminated.
    """
    return "".join(f"{line}\n" for line in lines)


def _unique_member(candidate: str, taken: set[str]) -> str:
    """Return a member path free of collision with the taken ones.

    Args:
        candidate (str): The member path the naming scheme generates.
        taken (set[str]): Member paths already assigned.

    Returns:
        str: ``candidate``, or the first free name a counting suffix
        yields.
    """
    if candidate not in taken:
        return candidate
    stem, dot, extension = candidate.rpartition(".")
    if not dot:
        stem, extension = candidate, ""
    suffix = f".{extension}" if extension else ""
    index = 2
    while f"{stem}_{index}{suffix}" in taken:
        index += 1
    return f"{stem}_{index}{suffix}"


def _absent_inline(hints: Mapping[str, str | bool]) -> bool:
    """Return whether a payload carrying no disposition stays inline under ``"preserve"``.

    The prevailing style of the document's dispositions: one holding an
    external disposition takes an undecided payload under the automatic
    decision, one holding inline dispositions only carries the
    signature of a text document and keeps the payload inline, and one
    holding no disposition at all was authored and takes the automatic
    decision.

    Args:
        hints (Mapping[str, str | bool]): The document's dispositions,
            by payload path.

    Returns:
        bool: ``True`` when an undecided payload stays inline.
    """
    if any(isinstance(hint, str) for hint in hints.values()):
        return False
    return any(hint is False for hint in hints.values())


def _member_content(payload: _Payload, member: str) -> bytes:
    """Return one payload's member content, emitted as the member it is written to calls for.

    Args:
        payload (_Payload): The payload to serialize.
        member (str): Path of the member the payload is written to.

    Returns:
        bytes: The member content, in UTF-8.
    """
    value = payload.value
    if member.endswith(_TEXT_SUFFIX):
        text = value
    elif member.endswith(_LINES_SUFFIX):
        text = _lines_text(value)
    else:
        text = _json_text(value)
    return text.encode("utf-8")


def _externalizes(
        content: bytes, hint: str | bool | None, *, layout: str, absent_inline: bool,
        threshold: int) -> bool:
    """Return whether one payload becomes an archive member.

    Args:
        content (bytes): The payload's member content.
        hint (str | bool | None): The document's disposition for the
            payload.
        layout (str): The layout mode the write runs under.
        absent_inline (bool): Whether a payload carrying no disposition
            stays inline under ``"preserve"``.
        threshold (int): Payload size from which an automatic decision
            externalizes, in bytes.

    Returns:
        bool: ``True`` when the payload is written as a member.
    """
    if layout == _LAYOUT_INLINE:
        return False
    if layout == _LAYOUT_PRESERVE:
        if hint is not None:
            # A member path or an author's True; False keeps the payload inline.
            return hint is not False
        return not absent_inline and len(content) > threshold
    return layout == _LAYOUT_EXTERNAL or len(content) > threshold


def _recorded_member(payload: _Payload, hints: Mapping[str, str | bool]) -> str | None:
    """Return the member path one payload's disposition names, if it names one.

    Args:
        payload (_Payload): The payload to place.
        hints (Mapping[str, str | bool]): The document's dispositions,
            by payload path.

    Returns:
        str | None: The recorded member path, or ``None`` for a
        payload whose member the writer's grammar names.
    """
    hint = hints.get(payload.path)
    return hint if isinstance(hint, str) else None


def _member_choices(
        externalized: list[tuple[_Payload, str | None, bytes]],
) -> list[tuple[_Payload, str, bytes]]:
    """Return the member path each externalized payload is written to.

    A payload staying external keeps the member path its disposition
    names, and those paths are assigned first, so a generated name
    never takes a path the document already places a payload at;
    generated names are assigned in document order.

    Args:
        externalized (list[tuple[_Payload, str | None, bytes]]): Each
            externalized payload with the member path its disposition
            names and its member content, in document order.

    Returns:
        list[tuple[_Payload, str, bytes]]: Each payload with its member
        path and content, in document order.
    """
    taken = {_MANIFEST_MEMBER}
    taken.update(recorded for _, recorded, _ in externalized if recorded is not None)
    chosen: list[tuple[_Payload, str, bytes]] = []
    for payload, recorded, content in externalized:
        if recorded is None:
            member = _unique_member(payload.member, taken)
            taken.add(member)
        else:
            member = recorded
        chosen.append((payload, member, content))
    return chosen


def _externalize(
        content: dict[str, Any], hints: Mapping[str, str | bool], *, layout: str,
        threshold: int) -> dict[str, bytes]:
    """Replace the externalized payloads of one document dict with reference nodes.

    A payload written as one member carries everything below it, so a
    payload the document places inside another externalized one stays
    where it is.

    Args:
        content (dict[str, Any]): The document dict, rewritten in
            place where a payload becomes a member.
        hints (Mapping[str, str | bool]): The document's dispositions,
            by payload path.
        layout (str): The layout mode the write runs under.
        threshold (int): Payload size from which an automatic decision
            externalizes, in bytes.

    Returns:
        dict[str, bytes]: The member content of each externalized
        payload, by member path.
    """
    absent_inline = _absent_inline(hints)
    externalized: list[tuple[_Payload, str | None, bytes]] = []
    for payload in _payload_sites(content, hints):
        recorded = _recorded_member(payload, hints)
        member_content = _member_content(
            payload, payload.member if recorded is None else recorded)
        # An empty member carries nothing, so an empty payload stays inline.
        if not member_content:
            continue
        if _externalizes(
                member_content, hints.get(payload.path), layout=layout,
                absent_inline=absent_inline, threshold=threshold):
            externalized.append((payload, recorded, member_content))
    enclosing = [payload.path for payload, _, _ in externalized]
    kept = [
        entry for entry in externalized
        if not any(_encloses(path, entry[0].path) for path in enclosing)
    ]
    members: dict[str, bytes] = {}
    for payload, member, member_content in _member_choices(kept):
        members[member] = member_content
        payload.owner[payload.key] = {"$ref": member}
    return members


def _archive_bytes(content: dict[str, Any], members: Mapping[str, bytes]) -> bytes:
    """Return one document dict and its members as the bytes of an archive.

    Args:
        content (dict[str, Any]): The document dict, its externalized
            payloads already replaced by reference nodes.
        members (Mapping[str, bytes]): The member content of each
            externalized payload, by member path.

    Returns:
        bytes: The archive, carrying the manifest and one member per
        externalized payload.
    """
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, member_content in (
                (_MANIFEST_MEMBER, _inline_text(content).encode("utf-8")), *members.items()):
            entry = zipfile.ZipInfo(name, _ARCHIVE_TIMESTAMP)
            entry.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(entry, member_content)
    return buffer.getvalue()


def _write_bytes(target: str | Path | BinaryIO | io.BufferedIOBase, data: bytes) -> None:
    """Write bytes to a path or a writable binary stream.

    Args:
        target (str | Path | BinaryIO | io.BufferedIOBase): Destination path, or a writable
            binary stream; an existing file is overwritten.
        data (bytes): The bytes to write.
    """
    if isinstance(target, (str, Path)):
        Path(target).write_bytes(data)
        return
    target.write(data)


def _inline_text(content: dict[str, Any]) -> str:
    """Return one document dict as inline JSON text.

    Args:
        content (dict[str, Any]): The document dict.

    Returns:
        str: The canonical JSON text of the document.
    """
    return _json_text(content)


def _write_document(
        content: dict[str, Any], target: str | Path | BinaryIO | io.BufferedIOBase, *, layout: str,
        hints: Mapping[str, str | bool], auto_threshold_bytes: int,
        force_archive: bool) -> None:
    """Write one document dict to a path or a writable binary stream.

    The members the layout mode places decide the envelope: a document
    placing none is written as inline JSON text, one placing at least
    one as a ZIP carrying the manifest and those members. A payload
    with empty content never becomes a member, under any mode.

    Args:
        content (dict[str, Any]): The document dict, rewritten in
            place where a payload becomes an archive member.
        target (str | Path | BinaryIO | io.BufferedIOBase): Destination path, or a writable
            binary stream; an existing file is overwritten.
        layout (str): Layout mode, one of ``"preserve"``, ``"inline"``,
            ``"auto"``, and ``"external"``.
        hints (Mapping[str, str | bool]): The document's payload
            dispositions, by payload path.
        auto_threshold_bytes (int): Payload size from which an
            automatic decision externalizes, in bytes.
        force_archive (bool): Write the ZIP envelope even when no
            payload becomes a member.
    """
    members = _externalize(content, hints, layout=layout, threshold=auto_threshold_bytes)
    if not members and not force_archive:
        _write_bytes(target, _inline_text(content).encode("utf-8"))
        return
    _write_bytes(target, _archive_bytes(content, members))
