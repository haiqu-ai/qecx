"""Agreement between the shared value vocabulary and the bundled JSON schema."""
from __future__ import annotations

import re
import string

from qecx.model.code import _CODE_DATA_CLASSES
from qecx.model.parametric import _SECTION_ANCHORS
from qecx._vocabulary import (
    REF_ANCHOR_SECTIONS, RESERVED_DATA_QREG_KEY, STATE_KEY_ALPHABET,
    SYNDROME_SOURCES_BY_CODE_TYPE)

from .conftest import load_schema


def test_state_key_pattern_admits_exactly_the_alphabet() -> None:
    """The schema's state-key pattern accepts a character exactly when the alphabet holds it."""
    # The alphabet is spelled twice, as a frozenset and as a schema regex. Probing
    # the compiled pattern over printable ASCII compares what the two admit.
    pattern = re.compile(load_schema()["$defs"]["state_key_string"]["pattern"])

    admitted = {char for char in string.printable if pattern.fullmatch(char)}

    assert admitted == STATE_KEY_ALPHABET
    # Multi-character keys stay admitted: the pattern must not restrict length.
    assert pattern.fullmatch("01")


def test_per_code_block_declares_the_reserved_data_register_key() -> None:
    """The schema's per_code_block section declares and requires the reserved data key."""
    # The constant names the data slot on the wire, so a schema-side rename would
    # leave the reserved-slot checks reading a key no document carries.
    per_code_block = load_schema()["$defs"]["register_template_section"]["properties"]["per_code_block"]

    assert RESERVED_DATA_QREG_KEY in per_code_block["properties"]
    assert RESERVED_DATA_QREG_KEY in per_code_block["required"]


def test_ref_anchor_sections_match_the_walkable_registry() -> None:
    """The vocabulary anchor set names exactly the sections the typed walk registry serves."""
    assert frozenset(_SECTION_ANCHORS) == REF_ANCHOR_SECTIONS


def test_syndrome_sources_match_the_code_data_classes() -> None:
    """The vocabulary map and the code-data classes pair each code type with the same sources."""
    # The map holds wire strings for the dict engine, the classes hold enum members;
    # a source added on one side has to reach the other.
    assert {
        code_class.code_type: {source.value for source in code_class.syndrome_sources}
        for code_class in _CODE_DATA_CLASSES.values()
    } == dict(SYNDROME_SOURCES_BY_CODE_TYPE)


def test_code_data_classes_cover_the_schema_code_types() -> None:
    """The code-data registry is keyed by exactly the code types the schema admits."""
    code_section = load_schema()["$defs"]["code_section"]

    assert set(_CODE_DATA_CLASSES) == set(code_section["properties"]["code_type"]["enum"])


def test_syndrome_sources_match_the_schema_code_conditionals() -> None:
    """Each code type's required matrix fields per the schema equal its declared syndrome sources."""
    conditionals = load_schema()["$defs"]["code_section"]["allOf"]
    per_type = {
        arm["if"]["properties"]["code_type"]["const"]:
            {field for field in arm["then"]["required"] if field != "code_type"}
        for arm in conditionals
    }
    derived = {
        code_type: {source.value for source in code_class.syndrome_sources}
        for code_type, code_class in _CODE_DATA_CLASSES.items()
    }
    assert derived == per_type
