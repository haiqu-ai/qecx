"""
test_format_requirements.py

Tests the two-way agreement between the qecx validation rules and the format
specification: no qecx rule id leaks into the specification, and every spec
requirement id is either cited by a rule or explicitly allowlisted.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from qecx.validation.rules import (
    ALL_RULES, Enforcement, Rule, SCHEMA_STRUCTURAL, Tier)

_SPEC_PATH = Path(__file__).parents[2] / "docs" / "format_specification.md"

# Format requirements with no citing SEMANTIC rule, each annotated with the layer
# that enforces it (if any). This is the complement of the cited set within the
# specification's requirement ids.
NOT_RULE_CITED = frozenset({
    # toleration: an unrecognized top-level key is permitted and ignored, so no
    # rule acts on it.
    "FMT_DOC_UNKNOWN_TOP_LEVEL_KEYS_IGNORED",
    # io-tier: enforced by ARCHIVE_COMPLETENESS, a Tier.IO rule that cites nothing.
    "FMT_ARCHIVE_MANIFEST_FILES_PRESENT",
    # schema-enforced: the JSON Schema layer rejects these; no rules.py rule does.
    "FMT_DOC_REQUIRED_TOP_LEVEL_KEYS",
    "FMT_DOC_REQUIRED_FEATURES_LIST",
    "FMT_CODE_REQUIRED_FIELDS_BY_TYPE",
    "FMT_CODE_NKD_VALID",
    "FMT_REG_PER_CODE_BLOCK_REQUIRED",
    "FMT_REG_DATA_QREG_REQUIRED",
    "FMT_REG_SIZE_POSITIVE",
    "FMT_OP_REQUIRED_OPERATIONS",
    "FMT_OP_FAULT_TOLERANT_REQUIRED",
    "FMT_OP_DYNAMIC_REGISTER_SIZE",
    "FMT_OP_SYNDROME_CREGS_REQUIRED",
    "FMT_OP_SYNDROME_CREG_NO_QUBITS",
    "FMT_OP_LOGICAL_ADDRESSING_LIST",
    "FMT_OP_OPERAND_GROUP_OPERANDS_REQUIRED",
    "FMT_LAYOUT_CC_FACE_COLOR_TYPE",
    "FMT_PROP_REFERENCE_IDENTIFIER_PRESENT",
})


def _spec_text() -> str:
    """Return the format specification's text, asserting the file is present first."""
    assert _SPEC_PATH.is_file(), f"format specification not found at {_SPEC_PATH}"
    return _SPEC_PATH.read_text(encoding="utf-8")


def _spec_requirement_ids() -> set[str]:
    """Return the FMT_ requirement ids scanned as tokens from the specification."""
    return set(re.findall(r"FMT_[A-Z][A-Z0-9_]*", _spec_text()))


def _cited_requirement_ids() -> set[str]:
    """Return every requirement id cited across ALL_RULES, less the schema marker."""
    return {
        requirement
        for rule in ALL_RULES.values()
        for requirement in rule.requirements
        if requirement != SCHEMA_STRUCTURAL
    }


def test_no_qecx_rule_id_leaks_into_spec() -> None:
    """No ALL_RULES rule id appears as a standalone token in the format specification.

    Matching is word-boundary anchored, so a rule id embedded as a segment of an
    FMT_ requirement id (always preceded by an underscore, which is a word
    character) does not count as a leak.
    """
    spec = _spec_text()
    leaks = sorted(
        rule_id
        for rule_id in ALL_RULES
        if re.search(rf"\b{re.escape(rule_id)}\b", spec)
    )
    assert not leaks, f"qecx rule ids leaked into the specification: {leaks}"


def test_every_spec_requirement_is_cited_or_allowlisted() -> None:
    """Each spec requirement id is either cited by a rule or allowlisted, with no overlap.

    Catches an enforced-but-unspecified requirement, a specified-but-unenforced
    requirement, and rot in the NOT_RULE_CITED allowlist.
    """
    cited = _cited_requirement_ids()
    assert cited & NOT_RULE_CITED == set(), (
        f"requirements both cited and allowlisted: {sorted(cited & NOT_RULE_CITED)}"
    )
    assert cited | NOT_RULE_CITED == _spec_requirement_ids()


def test_semantic_rule_requires_a_requirement() -> None:
    """Declaring a Tier.SEMANTIC rule that cites no requirement raises ValueError."""
    with pytest.raises(ValueError):
        Rule("TEST_SEMANTIC_NO_REQUIREMENT", Tier.SEMANTIC, Enforcement.CONSTRUCTION)


def test_io_rule_rejects_a_requirement() -> None:
    """Declaring a Tier.IO rule that cites a requirement raises ValueError."""
    with pytest.raises(ValueError):
        Rule(
            "TEST_IO_WITH_REQUIREMENT", Tier.IO, Enforcement.LOAD_EXCEPTION,
            requirements=("FMT_DOC_REQUIRED_TOP_LEVEL_KEYS",),
        )


def test_rule_rejects_malformed_requirement_id() -> None:
    """A cited requirement that is neither the schema marker nor an FMT_ id raises ValueError."""
    with pytest.raises(ValueError):
        Rule(
            "TEST_BAD_REQUIREMENT", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
            requirements=("not_a_requirement",),
        )


def test_rule_rejects_fmt_prefixed_id() -> None:
    """Declaring a rule whose own id uses the FMT_ requirement prefix raises ValueError."""
    with pytest.raises(ValueError):
        Rule(
            "FMT_REG_NAME_UNIQUE", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
            requirements=("FMT_REG_NAME_UNIQUE",),
        )


def test_reregistration_with_different_requirements_raises() -> None:
    """Re-declaring an existing id with different requirements raises ValueError."""
    sample = next(
        rule for rule in ALL_RULES.values()
        if rule.tier is Tier.SEMANTIC and rule.requirements != (SCHEMA_STRUCTURAL,)
    )
    with pytest.raises(ValueError):
        Rule(
            str(sample), sample.tier, sample.enforcement,
            requirements=sample.requirements + ("FMT_REG_NAME_UNIQUE",),
        )
