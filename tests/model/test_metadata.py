"""Construction and equality-surface contracts for the metadata vocabulary."""
from __future__ import annotations

import pytest

from qecx.model import Properties, Reference


# ---------------------------------------------------------------------------
# Reference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"key": "1bad", "doi": "10.1/x"}, id="key_leading_digit"),
        pytest.param({"key": "bad key", "doi": "10.1/x"}, id="key_has_space"),
        pytest.param({"key": "steane1996"}, id="no_locator"),
    ],
)
def test_reference_rejects_bad_key_or_missing_locator(kwargs: dict) -> None:
    """A key off ``^[A-Za-z][A-Za-z0-9_-]*$`` or an entry with no locator is rejected with ``ValueError``."""
    with pytest.raises(ValueError):
        Reference(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"key": "steane1996", "doi": "10.1103/PhysRevA.54.4741"}, id="doi"),
        pytest.param({"key": "fowler-2012", "arxiv": "1208.0928"}, id="arxiv"),
        pytest.param({"key": "spec_v0", "url": "https://example.org"}, id="url"),
    ],
)
def test_reference_accepts_valid_key_with_locator(kwargs: dict) -> None:
    """A pattern-valid key carrying at least one locator constructs a ``Reference`` retaining the key."""
    assert Reference(**kwargs).key == kwargs["key"]


def test_reference_equality_compares_all_fields_but_hash_uses_key() -> None:
    """Two entries sharing a key but differing in a field are unequal, yet hash alike."""
    a = Reference(key="steane1996", doi="10.1/x", title="A")
    b = Reference(key="steane1996", doi="10.1/x", title="B")
    assert a != b
    assert hash(a) == hash(b)


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "extra",
    [
        pytest.param({"references": []}, id="reserved_references_key"),
        pytest.param({"tags": {1, 2}}, id="non_json_native_value"),
    ],
)
def test_properties_rejects_bad_extra(extra: dict) -> None:
    """A reserved ``references`` key or a non-JSON-native value in ``extra`` is rejected with ``ValueError``."""
    with pytest.raises(ValueError):
        Properties(extra=extra)


def test_properties_accepts_json_native_extra() -> None:
    """Provenance fields with a JSON-native ``extra`` construct a ``Properties``."""
    props = Properties(author="Haiqu", extra={"team": "qec", "revision": 3})
    assert isinstance(props, Properties)
