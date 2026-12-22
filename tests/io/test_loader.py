"""
test_loader.py

Tests for qecx.io.loader.load_qecx (.qecx file loading, in either container, and
``$ref`` resolution).
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from qecx import (
    QECXFile,
    QECXLoadError,
    QECXValidationFailedError,
    load_qecx,
)
from qecx import qecx_file as qecx_file_module

from ..conftest import (
    BROKEN_DIR,
    CURRENT_QECX_VERSION,
    STEANE_ARCHIVE,
    TRIVIAL_DIR,
    VALID_DIR,
    VALID_FIXTURE_FILES,
    fixture_id,
    listing_required_features,
)


def _make_qecx(path: Path, manifest: dict, extras: dict[str, bytes | str]) -> None:
    """Build a minimal .qecx archive at *path* for testing.

    Args:
        path: Output archive path.
        manifest: Dict written as ``manifest.json`` inside the archive.
        extras: Map of archive-internal path to ``bytes`` or ``str``
            content; ``str`` payloads are encoded as UTF-8.
    """
    # Serialise the manifest to JSON so the loader's manifest-parse path
    # is exercised exactly as it would be on a real archive.
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest))
        for name, payload in extras.items():
            data = payload.encode("utf-8") if isinstance(payload, str) else payload
            zf.writestr(name, data)


# Happy path


@pytest.mark.parametrize(
    "fixture_path",
    VALID_FIXTURE_FILES,
    ids=fixture_id,
)
def test_valid_fixture_loads_basic_keys(fixture_path: Path) -> None:
    # Every shipped fixture must round-trip the loader and surface the
    # two top-level keys the spec mandates.
    result = load_qecx(fixture_path, validate=False)

    assert isinstance(result, QECXFile)
    assert "qec_version" in result._data
    assert "code" in result._data


def test_inline_archive_parity_steane() -> None:
    # The inline and archive containers of the same code share a
    # structural-key subset. We do not assert dict-equality of the full
    # document because the archive may legitimately inline ref payloads
    # differently (e.g. trailing whitespace in QASM), and that surface is
    # not contract.
    inline = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)
    archive = load_qecx(STEANE_ARCHIVE, validate=False)

    # Top-level keys: both containers must expose the same shape.
    assert set(inline._data.keys()) == set(archive._data.keys())

    # Code identity: name, type, and the algebraic invariants
    # (n, k, d) must agree across containers.
    for key in ("name", "code_type", "n", "k", "d"):
        assert inline._data["code"][key] == archive._data["code"][key]


# $ref resolution


def test_ref_json_resolves_to_dict(tmp_path: Path) -> None:
    # Build a fresh archive whose manifest points at an inner .json file.
    # We craft both pieces here so the test is independent of the curated
    # fixtures (whose ref structure may evolve).
    archive = tmp_path / "ref_json.qecx"
    payload = {"H_X": [[1, 0, 1], [0, 1, 1]]}
    manifest = {
        "qec_version": CURRENT_QECX_VERSION,
        "code": {"name": "tiny", "matrices": {"$ref": "matrices.json"}},
    }
    _make_qecx(archive, manifest, {"matrices.json": json.dumps(payload)})

    result = load_qecx(archive, validate=False)

    # The $ref node must have been replaced by the parsed JSON content.
    assert result._data["code"]["matrices"] == payload


def test_ref_txt_resolves_to_nonempty_lines(tmp_path: Path) -> None:
    # The loader splits .txt refs on lines and discards whitespace-only
    # entries; assert both behaviours in one shot.
    archive = tmp_path / "ref_txt.qecx"
    txt_body = "X X X X\n\n  \nZ Z Z Z\n"
    manifest = {
        "qec_version": CURRENT_QECX_VERSION,
        "code": {"name": "tiny", "stabilizers": {"$ref": "stabs.txt"}},
    }
    _make_qecx(archive, manifest, {"stabs.txt": txt_body})

    result = load_qecx(archive, validate=False)

    # Empty and whitespace-only lines must be dropped; non-empty lines
    # are returned in source order, trailing newline stripped.
    assert result._data["code"]["stabilizers"] == ["X X X X", "Z Z Z Z"]


def test_ref_qasm_resolves_to_raw_string(tmp_path: Path) -> None:
    # Any non-.json, non-.txt extension (here .qasm) is returned as the
    # raw UTF-8 string, with no parsing or line splitting applied.
    archive = tmp_path / "ref_qasm.qecx"
    qasm_body = "OPENQASM 3;\ninclude \"stdgates.inc\";\nqubit[1] q;\n"
    manifest = {
        "qec_version": CURRENT_QECX_VERSION,
        "code": {"name": "tiny"},
        "operations": {"prep": {"$ref": "prep.qasm"}},
    }
    _make_qecx(archive, manifest, {"prep.qasm": qasm_body})

    result = load_qecx(archive, validate=False)

    # The body must be returned verbatim, including the trailing newline.
    assert result._data["operations"]["prep"] == qasm_body


# Malformed input


def test_missing_file_raises_filenotfounderror(tmp_path: Path) -> None:
    # The loader checks existence up front; the exception should be
    # FileNotFoundError, not the package-specific QECXLoadError, so
    # callers can distinguish "file gone" from "file is malformed".
    missing = tmp_path / "does_not_exist.qecx"

    with pytest.raises(FileNotFoundError):
        load_qecx(missing)


def test_non_json_bytes_raises_load_error(tmp_path: Path) -> None:
    # Random bytes that lack the ZIP magic prefix fall through to the
    # JSON branch and must surface as a load error.
    target = tmp_path / "garbage.qecx"
    target.write_bytes(b"\x00\x01\x02not json at all")

    with pytest.raises(QECXLoadError):
        load_qecx(target)


def test_top_level_array_raises_load_error(tmp_path: Path) -> None:
    # The spec mandates a top-level JSON object; an array is parseable
    # JSON but invalid as a manifest.
    target = tmp_path / "array.qecx"
    target.write_text("[1, 2, 3]")

    with pytest.raises(QECXLoadError):
        load_qecx(target)


def test_leading_bom_then_valid_json_loads(tmp_path: Path) -> None:
    # A UTF-8 BOM (EF BB BF) is permitted; the loader strips it before
    # detecting format and re-parses the rest as JSON.
    target = tmp_path / "bom.qecx"
    body = json.dumps({"qec_version": CURRENT_QECX_VERSION, "code": {"name": "x"}}).encode("utf-8")
    target.write_bytes(b"\xef\xbb\xbf" + body)

    result = load_qecx(target, validate=False)

    assert result._data["qec_version"] == CURRENT_QECX_VERSION


def test_corrupt_zip_raises_load_error(tmp_path: Path) -> None:
    # Bytes that begin with the ZIP magic but are otherwise invalid
    # take the .qecx branch and must raise a load error, not propagate
    # zipfile's BadZipFile.
    target = tmp_path / "bad.qecx"
    target.write_bytes(b"PK\x03\x04" + b"\x00" * 64)

    with pytest.raises(QECXLoadError):
        load_qecx(target)


def test_archive_missing_manifest_raises_load_error(tmp_path: Path) -> None:
    # A valid ZIP without manifest.json is structurally well-formed but
    # semantically unusable as a .qecx archive.
    target = tmp_path / "no_manifest.qecx"
    with zipfile.ZipFile(target, "w") as zf:
        zf.writestr("other.txt", "hello")

    with pytest.raises(QECXLoadError):
        load_qecx(target)


def test_archive_unresolvable_ref_raises_load_error(tmp_path: Path) -> None:
    # A manifest may parse cleanly yet point at archive entries that
    # don't exist; the loader must surface this as a load error rather
    # than a KeyError leaking out of zipfile.
    archive = tmp_path / "missing_ref.qecx"
    manifest = {
        "qec_version": CURRENT_QECX_VERSION,
        "code": {"matrices": {"$ref": "nope.json"}},
    }
    _make_qecx(archive, manifest, {})

    with pytest.raises(QECXLoadError):
        load_qecx(archive)


def test_archive_malformed_json_ref_raises_load_error(tmp_path: Path) -> None:
    # A .json ref target whose body is not parseable JSON must raise a
    # load error and not silently fall through as a raw string.
    archive = tmp_path / "bad_json_ref.qecx"
    manifest = {
        "qec_version": CURRENT_QECX_VERSION,
        "code": {"matrices": {"$ref": "broken.json"}},
    }
    _make_qecx(archive, manifest, {"broken.json": "{ this is not json"})

    with pytest.raises(QECXLoadError):
        load_qecx(archive)


# The byte 0xFF occurs in no UTF-8 encoded text.
_INVALID_UTF8_BYTE = b"\xff"


def test_inline_file_with_invalid_utf8_raises_load_error(tmp_path: Path) -> None:
    """An inline file holding a byte that is not UTF-8 inside a JSON string raises QECXLoadError."""
    content = (TRIVIAL_DIR / "css.qecx").read_bytes()
    target = tmp_path / "invalid_utf8.qecx"
    target.write_bytes(content.replace(b'"qec_version"', b'"qec_version' + _INVALID_UTF8_BYTE + b'"', 1))

    with pytest.raises(QECXLoadError):
        load_qecx(target)


@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-be", "utf-32"])
def test_inline_file_in_another_unicode_encoding_raises_load_error(tmp_path: Path, encoding: str) -> None:
    """A valid inline document encoded as UTF-16 or UTF-32, with a byte order mark or without one, raises QECXLoadError."""
    content = (TRIVIAL_DIR / "css.qecx").read_text(encoding="utf-8")
    target = tmp_path / f"{encoding}.qecx"
    target.write_bytes(content.encode(encoding))

    with pytest.raises(QECXLoadError):
        load_qecx(target)


@pytest.mark.parametrize(
    "member",
    [
        "manifest.json",
        "code/H_X.json",
        "code/logical_operators_X.txt",
        "circuits/reset_0_css_encoder.qasm",
    ],
    ids=["manifest", "json_ref", "txt_ref", "qasm_ref"],
)
def test_archive_member_with_invalid_utf8_raises_load_error(tmp_path: Path, member: str) -> None:
    """An archive whose manifest or ``$ref`` target holds a byte that is not UTF-8 raises QECXLoadError."""
    with zipfile.ZipFile(VALID_DIR / "color_488_d7.qecx") as source:
        members = {name: source.read(name) for name in source.namelist()}
    members[member] += _INVALID_UTF8_BYTE
    archive = tmp_path / "invalid_utf8_member.qecx"
    with zipfile.ZipFile(archive, "w") as target:
        for name, payload in members.items():
            target.writestr(name, payload)

    with pytest.raises(QECXLoadError):
        load_qecx(archive)


def test_archive_manifest_with_leading_bom_loads(tmp_path: Path) -> None:
    """An archive whose manifest starts with a UTF-8 BOM loads to the same content as without it."""
    original = VALID_DIR / "color_488_d7.qecx"
    with zipfile.ZipFile(original) as source:
        members = {name: source.read(name) for name in source.namelist()}
    members["manifest.json"] = b"\xef\xbb\xbf" + members["manifest.json"]
    archive = tmp_path / "manifest_with_bom.qecx"
    with zipfile.ZipFile(archive, "w") as target:
        for name, payload in members.items():
            target.writestr(name, payload)

    assert load_qecx(archive).to_dict() == load_qecx(original).to_dict()


# Input-type flexibility


@pytest.mark.parametrize(
    "as_input",
    [Path, str],
    ids=["path", "str"],
)
def test_path_and_str_inputs_both_accepted(as_input: type) -> None:
    # The public signature is ``str | Path``; both must produce an
    # equivalent QECXFile against a known-good fixture.
    fixture = VALID_DIR / "steane_7_1_3.qecx"

    result = load_qecx(as_input(fixture), validate=False)

    assert isinstance(result, QECXFile)
    assert result.code.get("name")


# load_qecx returns QECXFile


def test_load_qecx_returns_qecx_file() -> None:
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx")

    assert isinstance(qf, QECXFile)


def test_load_qecx_validate_true_raises_on_broken() -> None:
    with pytest.raises(QECXValidationFailedError):
        load_qecx(BROKEN_DIR / "MULTIPLE_VIOLATIONS.qecx")


# The steane fixture in each envelope.
_ENVELOPES = [pytest.param(VALID_DIR / "steane_7_1_3.qecx", id="inline"), pytest.param(STEANE_ARCHIVE, id="archive")]


@pytest.mark.parametrize("source", _ENVELOPES)
def test_load_qecx_validate_true_raises_on_an_unknown_required_feature(tmp_path: Path, source: Path) -> None:
    """load_qecx with validate=True raises QECXValidationFailedError for a document requiring an unknown feature.

    The test checks the exception class only: load_qecx raises the error
    without its findings. The steane fixture validates cleanly without the
    list.
    """
    path = listing_required_features(source, tmp_path, ["unknown_feature"])
    with pytest.raises(QECXValidationFailedError):
        load_qecx(path, validate=True)


# QECXFile dataclass


def test_qecfile_repr_terse() -> None:
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)

    assert repr(qf) == (
        "QECXFile(name='Steane Code', params=[[7,1,3]], "
        "source='steane_7_1_3.qecx')"
    )


def test_qecfile_eq_ignores_source() -> None:
    data = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)._data

    qf_a = QECXFile(data, source="from_disk.qecx")
    qf_b = QECXFile(data, source="from_buffer.qecx")

    assert qf_a == qf_b


def test_qecfile_to_dict_is_deep_copy() -> None:
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)
    original_n = qf._data["code"]["n"]

    snapshot = qf.to_dict()
    snapshot["code"]["n"] = 999

    assert qf._data["code"]["n"] == original_n


# validate() memoisation


def _count_validate_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Wrap validate_qecx in QECXFile's namespace to record each invocation."""
    calls: list[dict] = []
    real = qecx_file_module.validate_qecx

    def counting(data: dict) -> list:
        calls.append(data)
        return real(data)

    monkeypatch.setattr(qecx_file_module, "validate_qecx", counting)
    return calls


def test_validate_memoises_on_constructed_qecfile(
        monkeypatch: pytest.MonkeyPatch, steane_qecx_dict: dict) -> None:
    calls = _count_validate_calls(monkeypatch)
    qf = QECXFile(steane_qecx_dict, source="in-memory")

    first = qf.validate()
    second = qf.validate()

    # One computation, then cache hits. Each call returns a fresh list
    # so callers mutating the result cannot poison the cache.
    assert len(calls) == 1
    assert first == second
    assert first is not second


def test_load_qecx_validate_true_seeds_validate_cache(
        monkeypatch: pytest.MonkeyPatch) -> None:
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx")

    calls = _count_validate_calls(monkeypatch)
    findings = qf.validate()

    # Load-time validation seeded the cache; validate() recomputes nothing.
    assert calls == []
    assert findings == []


def test_load_qecx_validate_false_leaves_cache_unseeded(
        monkeypatch: pytest.MonkeyPatch) -> None:
    qf = load_qecx(VALID_DIR / "steane_7_1_3.qecx", validate=False)

    calls = _count_validate_calls(monkeypatch)
    qf.validate()

    assert len(calls) == 1
