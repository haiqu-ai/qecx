"""
_vocabulary.py

Fixed value vocabulary of the QECX serialized form, shared by the model
classes and the validator.

Contents
--------
- STATE_KEY_ALPHABET: Characters a target-state key may name, one per logical
  qubit of the block.
- RESERVED_DATA_QREG_KEY: Key the serialized form reserves for the per-block
  data register.
- TEMPLATE_ANCILLA_PURPOSES: Purposes a template ancilla quantum register may
  declare.
- TEMPLATE_CREG_PURPOSES: Purposes a template classical register may declare.
- REF_ANCHOR_SECTIONS: Document sections a parametric reference may anchor at.
- SYNDROME_SOURCES_BY_CODE_TYPE: Syndrome sources each code type carries.
"""
from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

# Mirrors the schema's state_key_string pattern. Multi-qubit keys (k>1 codes)
# are length-k strings over this same alphabet.
STATE_KEY_ALPHABET: frozenset[str] = frozenset({"0", "1", "+", "-", "i", "j"})

# The wire form carries no name field for the data slot, so the reserved key
# is also the register's name.
RESERVED_DATA_QREG_KEY: str = "data_qreg"

# Purposes a persistent template register may declare, keyed by register kind;
# the per-block and the global template share a kind's set. logical_data
# belongs to the reserved data register; cat and magic_state name quantum
# states, so they have no classical form; logical_measurement is not a
# template purpose. Syndrome outcome bits are written fresh per round onto a
# variant-level output register, so syndrome is a quantum-side purpose here.
# The sets hold wire strings, the form both layers share: the rule engine
# compares them directly and the typed model compares each enum member's value.
TEMPLATE_ANCILLA_PURPOSES: frozenset[str] = frozenset(
    {"syndrome", "verification", "flag", "cat", "magic_state", "custom"}
)
TEMPLATE_CREG_PURPOSES: frozenset[str] = frozenset(
    {"verification", "flag", "custom"}
)

# Sections whose field tables give a reference path its typed-walk semantics, and
# so the only sections a path may be led by. The set is versioned: a later
# format version may admit further sections.
REF_ANCHOR_SECTIONS: frozenset[str] = frozenset({"code", "qubit_layout"})

# Code type -> the syndrome sources a code of that type carries. The typed model
# spells the same pairing on its code classes, each source as an enum member.
SYNDROME_SOURCES_BY_CODE_TYPE: Mapping[str, frozenset[str]] = MappingProxyType({
    "css": frozenset({"H_X", "H_Z"}),
    "stabilizer": frozenset({"stabilizer_generators"}),
    "subsystem_css": frozenset({"gauge_X", "gauge_Z"}),
    "subsystem_stabilizer": frozenset({"gauge_generators"}),
})
