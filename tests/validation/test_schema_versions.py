"""
test_schema_versions.py

Tests that every clean fixture stays within the schema of the format version its document is stamped with.
"""
from __future__ import annotations

import functools
from pathlib import Path

from jsonschema import Draft202012Validator

from qecx import load_qecx

from ..conftest import closed_schema, load_schema


@functools.cache
def _closed_schema_validator(version: str) -> Draft202012Validator:
    """A validator for the closed copy of the bundled schema of ``version``, built once per version."""
    schema = closed_schema(load_schema(version))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def test_clean_fixture_within_closed_schema_of_stamped_version(clean_fixture_paths: Path) -> None:
    """A clean fixture, written back, uses no key outside the schema of the format version it is stamped with.

    The written document is validated against a closed copy of that version's
    schema, which rejects every key the version does not define; a document
    using a field of a later version fails while it is stamped with an earlier one.
    """
    document = load_qecx(clean_fixture_paths, validate=False).to_dict()
    validator = _closed_schema_validator(document["qec_version"])
    errors = [f"{error.json_path}: {error.message}" for error in validator.iter_errors(document)]
    assert errors == []
