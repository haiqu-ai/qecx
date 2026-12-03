"""
test_primitives.py

Tests for qecx.model.primitives (PauliProductOperator repr rendering).
"""
from __future__ import annotations

from qecx.model.primitives import PauliProductOperator


def test_repr_big_endian_form(monkeypatch):
    monkeypatch.setattr("qecx.model.primitives.TYPES_REPR_ENDIAN", "big")
    rendered = repr(PauliProductOperator.from_big_endian("XYZ"))
    assert "PauliProductOperator(be=" in rendered
    assert "'XYZ'" in rendered


def test_repr_little_endian_form(monkeypatch):
    monkeypatch.setattr("qecx.model.primitives.TYPES_REPR_ENDIAN", "little")
    rendered = repr(PauliProductOperator.from_big_endian("XYZ"))
    assert "PauliProductOperator(le=" in rendered
    assert "'ZYX'" in rendered
