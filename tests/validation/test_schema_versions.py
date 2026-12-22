"""
test_schema_versions.py

Tests that every clean fixture stays within the schema of its format version: the stored content within the
schema of the version the file declares, and the document the typed writer produces from it within the schema
of the version the writer stamps it with. The schemas are closed copies that reject every key the version does
not define; one test shows that the closed copy rejects an undeclared key.
"""
from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from qecx import QECXDocument, load_qecx

from ..conftest import TRIVIAL_DIR, closed_schema, load_schema


@functools.cache
def _closed_schema_validator(version: str) -> Draft202012Validator:
    """A validator for the closed copy of the bundled schema of ``version``, built once per version."""
    schema = closed_schema(load_schema(version))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def _closed_schema_errors(document: dict[str, Any]) -> list[str]:
    """Every error of ``document`` against the closed schema of the version its ``qec_version`` names."""
    validator = _closed_schema_validator(document["qec_version"])
    return [f"{error.json_path}: {error.message}" for error in validator.iter_errors(document)]


def test_clean_fixture_within_closed_schema_of_declared_version(clean_fixture_paths: Path) -> None:
    """The stored content of a clean fixture uses no key outside the schema of the format version the file declares."""
    document = load_qecx(clean_fixture_paths, validate=False).to_dict()
    assert _closed_schema_errors(document) == []


def test_written_clean_fixture_within_closed_schema_of_stamped_version(clean_fixture_paths: Path) -> None:
    """A clean fixture read into the typed model and written back uses no key outside the schema of the format
    version the writer stamped it with."""
    document = QECXDocument.load(clean_fixture_paths, validate=False).to_dict()
    assert _closed_schema_errors(document) == []


@pytest.mark.parametrize(
    "path",
    [
        (),
        ("operations", "state_preparation", "00", "variants", "prep"),
        ("operations", "data_measurement", "Z", "variants", "direct"),
        ("operations", "logical_gates", "h", 0, "variants", "plain"),
        ("register_template", "global", "ancilla_qregs", "verify_global"),
    ],
    ids=[
        "top_level",
        "composed_variant",
        "composed_variant_with_result_creg",
        "logical_gate_variant",
        "register_entry",
    ],
)
def test_closed_schema_rejects_an_undeclared_key(path: tuple[str | int, ...]) -> None:
    """The closed schema rejects a clean document with one undeclared key added to the object at ``path``."""
    document = load_qecx(TRIVIAL_DIR / "css.qecx", validate=False).to_dict()
    target: Any = document
    for key in path:
        target = target[key]
    target["undeclared_key"] = 1
    validator = _closed_schema_validator(document["qec_version"])
    rejections = [(tuple(error.absolute_path), error.validator) for error in validator.iter_errors(document)]
    assert rejections == [(path, "unevaluatedProperties")]
