"""
test_decoder_validators.py

Decoder-specific (step-2) contracts for
qecx.validation.decoder_validators (the DecoderConfigValidator registry and the
per-decoder config validators for bposd, chromobius, pymatching and tesseract).
"""
from __future__ import annotations

import pytest

from qecx import DecoderConfigValidator, ValidationError
from qecx.validation.decoder_validators import (
    _DECODER_VALIDATORS,
    BPOSDConfigValidator,
    ChromobiusConfigValidator,
    PyMatchingConfigValidator,
    TesseractConfigValidator,
)

from ..conftest import mutate_and_validate


def _has_finding(
        findings: list[ValidationError],
        rule_id: str,
        severity: str = "error") -> bool:
    return any(
        f.rule_id == rule_id and f.severity == severity
        and f.path.startswith("decoder_config")
        for f in findings
    )


# Registry / for_slug

@pytest.mark.parametrize(
    "slug,cls",
    [
        ("bposd", BPOSDConfigValidator),
        ("chromobius", ChromobiusConfigValidator),
        ("pymatching", PyMatchingConfigValidator),
        ("tesseract", TesseractConfigValidator),
    ],
    ids=["bposd", "chromobius", "pymatching", "tesseract"],
)
def test_for_slug_returns_registered_class(
        slug: str, cls: type[DecoderConfigValidator]) -> None:
    assert DecoderConfigValidator.for_slug(slug) is cls


def test_for_slug_unknown_returns_none() -> None:
    assert DecoderConfigValidator.for_slug("no_such_decoder") is None


def test_registry_keys_match_decoder_identifiers() -> None:
    # Each registered class is keyed by its own decoder_identifier; pins
    # registry/class consistency without locking the reserved set, which grows.
    assert all(
        cls.decoder_identifier == slug
        for slug, cls in _DECODER_VALIDATORS.items()
    )
    assert {"chromobius", "pymatching"} <= set(_DECODER_VALIDATORS)


def test_registered_validators_have_display_name() -> None:
    # Every reserved validator carries a non-empty human-friendly name for the viewer.
    assert all(
        isinstance(cls.display_name, str) and cls.display_name
        for cls in _DECODER_VALIDATORS.values()
    )


# Step-2 validate: chromobius

def test_chromobius_accepts_int_color() -> None:
    findings = ChromobiusConfigValidator().validate(
        {"color": {"H_X": [0, 1, 2]}}, {},
        json_path="decoder_config.chromobius",
    )
    assert findings == []


def test_chromobius_requires_color() -> None:
    findings = ChromobiusConfigValidator().validate(
        {}, {}, json_path="decoder_config.chromobius",
    )
    assert _has_finding(findings, "DECODER_REQUIRED_TAG")


@pytest.mark.parametrize(
    "body",
    [
        {"color": {"H_X": ["red", "blue"]}},
        # The reserved syndrome_measurement override list is type-checked too,
        # not just the source anchor.
        {"color": {"syndrome_measurement": {"non_ft": {"c_x_syndrome": ["red", "blue"]}}}},
        # bool is an int subclass but is not a valid color value.
        {"color": {"H_X": [True, False]}},
    ],
    ids=["source_anchor", "override_anchor", "bool"],
)
def test_chromobius_rejects_non_int_color(body: dict) -> None:
    findings = ChromobiusConfigValidator().validate(
        body, {}, json_path="decoder_config.chromobius",
    )
    assert _has_finding(findings, "DECODER_TAG_TYPE")


# Step-2 validate: pymatching

def test_pymatching_accepts_empty_body() -> None:
    findings = PyMatchingConfigValidator().validate(
        {}, {}, json_path="decoder_config.pymatching",
    )
    assert findings == []


# Tag-free reserved decoders: document level

@pytest.mark.parametrize("slug", ["bposd", "pymatching", "tesseract"])
def test_tag_free_decoder_empty_body_validates_cleanly(
        color_code_qecx_dict: dict, slug: str) -> None:
    """A document declaring a tag-free reserved decoder slug with an empty body draws no decoder finding."""
    def mutate(d: dict) -> None:
        d["decoder_config"] = {slug: {}}

    findings = mutate_and_validate(color_code_qecx_dict, mutate)

    # No finding at all under decoder_config: neither DECODER_UNKNOWN_SLUG nor a step-2 error.
    assert not any(f.path.startswith("decoder_config") for f in findings)
