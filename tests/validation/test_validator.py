"""
test_validator.py

Structural guarantees for qecx.validation.validator (schema self-consistency,
clean valid fixtures, ValidationError default severity).
"""
from __future__ import annotations

import copy
import json
from dataclasses import replace
from importlib.resources import files as _resource_files
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from qecx import (
    CURRENT_QECX_VERSION,
    CheckFrame,
    RegisterPurpose,
    ValidationError,
    validate_qecx,
    validate_qecx_file,
)
from qecx.validation import features
from qecx.validation import validator as validator_module
from qecx.validation.validator import _ALL_REGISTER_PURPOSES

from ..conftest import (
    BROKEN_DIR,
    STEANE_ARCHIVE,
    SampleFormatFeatures,
    feature_version,
    fixture_id,
    listing_required_features,
    mutate_and_validate,
    readouts_variant,
    triples,
)


def test_embedded_schema_is_valid_draft_2020_12() -> None:
    # Prevent schema bugs from surfacing downstream as misleading
    # rule-check failures.
    schema_path = _resource_files("qecx").joinpath(
        f"validation/schema/qecx_v{CURRENT_QECX_VERSION}.schema.json"
    )
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    Draft202012Validator.check_schema(schema)


def test_register_purpose_enum_matches_validator_constant() -> None:
    # The schema purpose enum and the validator's closed set are hand-maintained
    # in lockstep; drift lets a schema-valid purpose reach the adapter unnameable.
    schema_path = _resource_files("qecx").joinpath(
        f"validation/schema/qecx_v{CURRENT_QECX_VERSION}.schema.json"
    )
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    defs = schema["$defs"]

    # All register-entry shapes share one purpose definition by $ref; guard
    # against a copy regressing to an inline enum that could drift.
    shared = {"$ref": "#/$defs/register_purpose"}
    for entry in ("register_entry", "operation_qreg_entry", "operation_creg_entry"):
        assert defs[entry]["properties"]["purpose"] == shared
    assert set(defs["register_purpose"]["enum"]) == _ALL_REGISTER_PURPOSES


@pytest.mark.parametrize(
    ("model_enum", "schema_definition"),
    [(CheckFrame, "check_frame"), (RegisterPurpose, "register_purpose")],
    ids=["check_frame", "register_purpose"],
)
def test_model_enum_values_match_schema_enumeration(model_enum: type, schema_definition: str) -> None:
    """The typed model's enum and the schema's enumeration of the same field hold the same values.

    The loader reads a schema-valid string into the enum by value, so a value
    the schema accepts but the enum lacks fails to load, and a member the
    schema lacks can be authored but never validates. Both sides are read
    from their sources, so the test fails on drift in either direction.
    """
    schema_path = _resource_files("qecx").joinpath(
        f"validation/schema/qecx_v{CURRENT_QECX_VERSION}.schema.json"
    )
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    assert {member.value for member in model_enum} == set(schema["$defs"][schema_definition]["enum"])


def test_schema_id_matches_current_qecx_version() -> None:
    # The bundled schema's $id must track the current format version; a bump that
    # updates the constant but forgets the schema $id is caught here.
    schema_path = _resource_files("qecx").joinpath(
        f"validation/schema/qecx_v{CURRENT_QECX_VERSION}.schema.json"
    )
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    assert f"/v{CURRENT_QECX_VERSION}/" in schema["$id"]


def test_valid_fixture_validates_cleanly(clean_fixture_paths: Path) -> None:
    findings = validate_qecx_file(clean_fixture_paths)

    assert findings == [], (
        f"{fixture_id(clean_fixture_paths)} produced findings: "
        f"{[(f.rule_id, f.path, f.severity) for f in findings]}"
    )


def test_validation_error_default_severity_is_error() -> None:
    # Default severity is part of the contract: rule checks that omit the
    # parameter implicitly mean "error", and flipping the default would
    # silently downgrade every such site.
    err = ValidationError(path="p", rule_id="R", message="m")

    assert err.severity == "error"


# Variants: state preparation


def test_state_key_value(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # outer key "a" is outside STATE_KEY_ALPHABET = {0,1,+,-,i,j}
        d["operations"]["state_preparation"]["a"] = d["operations"]["state_preparation"].pop("0")

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    # The schema's pattern on state_preparation keys also rejects "a", so
    # JSON_SCHEMA co-fires; both findings are part of the contract here.
    assert triples(findings) == [
        ("JSON_SCHEMA", "operations.state_preparation", "error"),
        ("STATE_KEY_VALUE", "operations.state_preparation.a", "error"),
    ]


def test_state_key_length(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # outer key "00" has alphabet-valid chars but length 2 != code.k = 1
        d["operations"]["state_preparation"]["00"] = d["operations"]["state_preparation"].pop("0")

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("STATE_KEY_LENGTH", "operations.state_preparation.00", "error"),
    ]


def test_comp_default_ref(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # default refers to a variant key that does not exist in variants
        d["operations"]["state_preparation"]["0"]["default"] = "missing_variant"

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("COMP_DEFAULT_REF", "operations.state_preparation.0.default", "error"),
    ]


# Variants: syndrome measurement


def test_syn_creg_name(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # syndrome_cregs[0].name names a creg that does not exist in variant.cregs
        d["operations"]["syndrome_measurement"]["variants"]["non_ft"][
            "syndrome_cregs"][0]["name"] = "no_such_creg"

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("SYN_CREG_NAME",
         "operations.syndrome_measurement.variants.non_ft.syndrome_cregs[0].name",
         "error"),
    ]


def test_syn_creg_source(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # source outside the css sources {'H_X','H_Z'}
        d["operations"]["syndrome_measurement"]["variants"]["non_ft"][
            "syndrome_cregs"][0]["source"] = "H_BOGUS"

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("SYN_CREG_SOURCE",
         "operations.syndrome_measurement.variants.non_ft.syndrome_cregs[0].source",
         "error"),
    ]


def test_syn_creg_source_subsystem_css_stabilizer_field(
        bacon_shor_subsystem_css_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # subsystem_css sources syndromes from gauge_X/gauge_Z, not H_X.
        d["operations"]["syndrome_measurement"]["variants"]["bare_ancilla"][
            "syndrome_cregs"][0]["source"] = "H_X"

    findings = mutate_and_validate(bacon_shor_subsystem_css_qecx_dict, mutate)

    # source swap can change row count, so size/index rules may co-fire.
    assert any(
        f.rule_id == "SYN_CREG_SOURCE" and f.path.endswith(".source")
        for f in findings
    )


def test_syn_creg_source_subsystem_stabilizer_stabilizer_field(
        bacon_shor_subsystem_stabilizer_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # subsystem_stabilizer sources syndromes from gauge_generators, not stabilizer_generators.
        d["operations"]["syndrome_measurement"]["variants"]["bare_ancilla"][
            "syndrome_cregs"][0]["source"] = "stabilizer_generators"

    findings = mutate_and_validate(bacon_shor_subsystem_stabilizer_qecx_dict, mutate)

    # source swap can change row count, so size/index rules may co-fire.
    assert any(
        f.rule_id == "SYN_CREG_SOURCE" and f.path.endswith(".source")
        for f in findings
    )


def test_subsystem_css_matrices_optional(bacon_shor_subsystem_css_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # H_X / H_Z are derivable from the gauge generators, so they may be omitted.
        del d["code"]["H_X"]
        del d["code"]["H_Z"]

    findings = mutate_and_validate(bacon_shor_subsystem_css_qecx_dict, mutate)
    assert [f for f in findings if f.severity == "error"] == []


def test_subsystem_stabilizer_generators_optional(bacon_shor_subsystem_stabilizer_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # stabilizer_generators is derivable from the gauge generators, so it may be omitted.
        del d["code"]["stabilizer_generators"]

    findings = mutate_and_validate(bacon_shor_subsystem_stabilizer_qecx_dict, mutate)
    assert [f for f in findings if f.severity == "error"] == []


@pytest.mark.parametrize(
    "fixture_name",
    ["bacon_shor_subsystem_css_qecx_dict", "bacon_shor_subsystem_stabilizer_qecx_dict"],
    ids=["css", "stabilizer"],
)
def test_syn_creg_source_subsystem_gauge_accepted(
        fixture_name: str, request: pytest.FixtureRequest) -> None:
    # over-restriction guard: the gauge sources the fixtures use must stay accepted.
    qecx_dict = request.getfixturevalue(fixture_name)

    findings = validate_qecx(qecx_dict)

    assert not any(f.rule_id == "SYN_CREG_SOURCE" for f in findings)


def test_syn_indices_range(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # indices length 3 matches creg c_z_syndrome size 3 so SYN_REG_SIZE
        # stays clean; only the out-of-range index 99 should fire.
        d["operations"]["syndrome_measurement"]["variants"]["non_ft"][
            "syndrome_cregs"][0]["indices"] = [0, 1, 99]

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("SYN_INDICES_RANGE",
         "operations.syndrome_measurement.variants.non_ft.syndrome_cregs[0].indices[2]",
         "error"),
    ]


def test_syn_reg_size(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # Bumping the creg size also breaks the qasm declaration that uses it;
        # patch the qasm in lockstep so QASM_REGISTER_SIZE doesn't co-fire, and
        # measure into the added bit so every bit is written.
        variant = d["operations"]["syndrome_measurement"]["variants"]["non_ft"]
        variant["cregs"]["c_z_syndrome"]["size"] = 4
        variant["qasm"] = variant["qasm"].replace(
            "bit[3] c_z_syndrome", "bit[4] c_z_syndrome")
        variant["qasm"] = variant["qasm"].rstrip() + "\nmeasure a_syndrome[0] -> c_z_syndrome[3];"

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("SYN_REG_SIZE",
         "operations.syndrome_measurement.variants.non_ft.syndrome_cregs[0]",
         "error"),
    ]


# Variants: readout declarations

# Readout entries of the readouts fixture covering both readout fields on
# single-block and logical-addressing kinds: (kind, key, variant name,
# field, variant path).
_READOUT_ENTRIES = {
    "syndrome-state_preparation": (
        "state_preparation", "0", "reset_and_project", "syndrome_cregs",
        "operations.state_preparation.0.variants.reset_and_project"),
    "syndrome-logical_measurement": (
        "logical_measurement", "Z", "bare_ancilla_with_z_checks", "syndrome_cregs",
        "operations.logical_measurement.Z[0].variants.bare_ancilla_with_z_checks"),
    "transversal-data_measurement": (
        "data_measurement", "Z", "direct", "transversal_readout_cregs",
        "operations.data_measurement.Z.variants.direct"),
    "transversal-syndrome_measurement": (
        "syndrome_measurement", None, "steane_ec", "transversal_readout_cregs",
        "operations.syndrome_measurement.variants.steane_ec"),
    "transversal-logical_gates": (
        "logical_gates", "s", "teleported", "transversal_readout_cregs",
        "operations.logical_gates.s[0].variants.teleported"),
}

_READOUT_NAME_RULES = {"syndrome_cregs": "SYN_CREG_NAME", "transversal_readout_cregs": "TRO_CREG_NAME"}
_READOUT_SOURCE_RULES = {"syndrome_cregs": "SYN_CREG_SOURCE", "transversal_readout_cregs": "TRO_CREG_SOURCE"}

# Entries for the name and source mutations, one per field and call site.
# For the scratch scope the syndrome-measurement entry stands in for the
# data measurement, whose entry names the result_creg, whose own scope rule
# would co-fire.
_ENTRY_CASES = [
    "syndrome-state_preparation", "syndrome-logical_measurement",
    "transversal-data_measurement", "transversal-logical_gates"]
_SCRATCH_CASES = [
    "syndrome-state_preparation", "syndrome-logical_measurement",
    "transversal-syndrome_measurement", "transversal-logical_gates"]


@pytest.mark.parametrize("case", _ENTRY_CASES, ids=_ENTRY_CASES)
def test_readout_creg_name_undeclared_on_every_kind(readouts_qecx_dict: dict, case: str) -> None:
    """A readout entry naming no creg of its variant is flagged for either field on every kind.

    Only the entry's ``name`` changes, so the creg and the QASM stay
    consistent and the name rule of the entry's field is the one finding.
    A name check left on ``syndrome_measurement`` only, or on
    ``syndrome_cregs`` only, gives no finding here; a check run on
    single-block kinds only misses the logical-addressing cases.
    """
    kind, key, variant_name, field, var_path = _READOUT_ENTRIES[case]

    def mutate(d: dict) -> None:
        readouts_variant(d, kind, key, variant_name)[field][0]["name"] = "no_such_creg"

    findings = mutate_and_validate(readouts_qecx_dict, mutate)

    assert triples(findings) == [(_READOUT_NAME_RULES[field], f"{var_path}.{field}[0].name", "error")]


@pytest.mark.parametrize("case", _SCRATCH_CASES, ids=_SCRATCH_CASES)
def test_readout_creg_name_scratch_scoped_on_every_kind(readouts_qecx_dict: dict, case: str) -> None:
    """A readout entry naming a scratch-scoped creg is flagged for either field on every kind.

    The named creg turns ``"scratch"`` and loses its ``purpose``, so no
    purpose scope rule co-fires and the name rule of the entry's field is
    the one finding. A name check that tests only that the creg exists
    gives no finding here.
    """
    kind, key, variant_name, field, var_path = _READOUT_ENTRIES[case]

    def mutate(d: dict) -> None:
        variant = readouts_variant(d, kind, key, variant_name)
        creg = variant["cregs"][variant[field][0]["name"]]
        creg["scope"] = "scratch"
        del creg["purpose"]

    findings = mutate_and_validate(readouts_qecx_dict, mutate)

    assert triples(findings) == [(_READOUT_NAME_RULES[field], f"{var_path}.{field}[0].name", "error")]


@pytest.mark.parametrize("case", _ENTRY_CASES, ids=_ENTRY_CASES)
def test_readout_creg_source_invalid_on_every_kind(readouts_qecx_dict: dict, case: str) -> None:
    """A readout entry whose source the css code type does not carry is flagged for either field on every kind.

    ``gauge_X`` is a known source the css code lacks, so no size or
    range check has rows to compare and the source rule of the entry's
    field is the one finding. A source check left on
    ``syndrome_measurement`` only, or on ``syndrome_cregs`` only, gives no
    finding here.
    """
    kind, key, variant_name, field, var_path = _READOUT_ENTRIES[case]

    def mutate(d: dict) -> None:
        readouts_variant(d, kind, key, variant_name)[field][0]["source"] = "gauge_X"

    findings = mutate_and_validate(readouts_qecx_dict, mutate)

    assert triples(findings) == [(_READOUT_SOURCE_RULES[field], f"{var_path}.{field}[0].source", "error")]


# syndrome_cregs entries on a single-block kind other than the syndrome
# measurement and on a logical-addressing kind.
_SYNDROME_ENTRY_CASES = ["syndrome-state_preparation", "syndrome-logical_measurement"]

# transversal_readout_cregs entries on a logical-addressing kind and on the
# syndrome measurement.
_TRANSVERSAL_ENTRY_CASES = ["transversal-logical_gates", "transversal-syndrome_measurement"]


@pytest.mark.parametrize("case", _SYNDROME_ENTRY_CASES, ids=_SYNDROME_ENTRY_CASES)
def test_syndrome_creg_named_twice(readouts_qecx_dict: dict, case: str) -> None:
    """A second ``syndrome_cregs`` entry naming a register is flagged at its ``name``.

    The appended entry copies the first, so the register, its source and
    its size stay consistent and ``SYN_CREG_UNIQUE`` is the one finding,
    on the later entry. A uniqueness check left on ``syndrome_measurement``
    only gives no finding here; one reporting the first entry, or every
    entry naming the register, gives another path or two findings.
    """
    kind, key, variant_name, field, var_path = _READOUT_ENTRIES[case]

    def mutate(d: dict) -> None:
        entries = readouts_variant(d, kind, key, variant_name)[field]
        entries.append(copy.deepcopy(entries[0]))

    findings = mutate_and_validate(readouts_qecx_dict, mutate)

    assert triples(findings) == [("SYN_CREG_UNIQUE", f"{var_path}.{field}[1].name", "error")]


@pytest.mark.parametrize("case", _TRANSVERSAL_ENTRY_CASES, ids=_TRANSVERSAL_ENTRY_CASES)
def test_readout_register_in_both_fields(readouts_qecx_dict: dict, case: str) -> None:
    """A register declared in both readout fields is flagged at its ``transversal_readout_cregs`` entry's ``name``.

    The added ``syndrome_cregs`` entry names the transversal entry's
    7-bit register over ``H_X`` with seven indices (repeats are valid),
    carries the transversal entry's ``block_index`` where it has one, and
    the register loses its ``purpose``, so no size or purpose rule has
    anything to flag and ``READOUT_ONE_FIELD`` is the one finding. A check
    comparing entries within one field only gives no finding here; one
    reporting the ``syndrome_cregs`` entry gives another path.
    """
    kind, key, variant_name, field, var_path = _READOUT_ENTRIES[case]

    def mutate(d: dict) -> None:
        variant = readouts_variant(d, kind, key, variant_name)
        transversal_entry = variant[field][0]
        syndrome_entry = {"name": transversal_entry["name"], "source": "H_X", "indices": [0, 1, 2, 0, 1, 2, 0]}
        if "block_index" in transversal_entry:
            syndrome_entry["block_index"] = transversal_entry["block_index"]
        variant.setdefault("syndrome_cregs", []).append(syndrome_entry)
        del variant["cregs"][transversal_entry["name"]]["purpose"]

    findings = mutate_and_validate(readouts_qecx_dict, mutate)

    assert triples(findings) == [("READOUT_ONE_FIELD", f"{var_path}.{field}[0].name", "error")]


def test_transversal_readout_register_in_two_entries_is_valid(readouts_qecx_dict: dict) -> None:
    """A register named by two ``transversal_readout_cregs`` entries over disjoint rows of one source gives no finding.

    The data measurement's ``H_Z`` readout of ``c_data_meas`` is split into
    the rows ``[0]`` and ``[1, 2]``, both entries reading every block
    qubit. A uniqueness check run over both readout fields, rather than
    over ``syndrome_cregs`` alone, flags the second entry.
    """
    def mutate(d: dict) -> None:
        readouts_variant(d, "data_measurement", "Z", "direct")["transversal_readout_cregs"] = [
            {"name": "c_data_meas", "source": "H_Z", "indices": [0]},
            {"name": "c_data_meas", "source": "H_Z", "indices": [1, 2]},
        ]

    assert triples(mutate_and_validate(readouts_qecx_dict, mutate)) == []


def test_syndrome_creg_entry_with_qubits_is_a_schema_finding(readouts_qecx_dict: dict) -> None:
    """A ``qubits`` key on a ``syndrome_cregs`` entry is rejected by the JSON Schema.

    The schema's ``syndrome_cregs`` entry definition is closed, while the
    ``transversal_readout_cregs`` entry admits ``qubits``; a syndrome entry
    definition admitting the key gives no finding here.
    """
    kind, key, variant_name, field, var_path = _READOUT_ENTRIES["syndrome-state_preparation"]

    def mutate(d: dict) -> None:
        readouts_variant(d, kind, key, variant_name)[field][0]["qubits"] = [0, 1, 2]

    findings = mutate_and_validate(readouts_qecx_dict, mutate)

    assert triples(findings) == [("JSON_SCHEMA", f"{var_path}.{field}.0", "error")]


# Entries on the two logical-addressing kinds, one per readout field.
_LOGICAL_ADDRESSING_ENTRY_CASES = ["transversal-logical_gates", "syndrome-logical_measurement"]

# Entries on two single-block kinds, one per readout field.
_SINGLE_BLOCK_ENTRY_CASES = ["syndrome-state_preparation", "transversal-syndrome_measurement"]

# The reset's syndrome_cregs entry, which states its frame: (kind, key,
# variant name, field, variant path).
_RESET_READOUT_ENTRY = (
    "reset", "0", "reset_and_project", "syndrome_cregs", "operations.reset.0.variants.reset_and_project")


@pytest.mark.parametrize("case", _LOGICAL_ADDRESSING_ENTRY_CASES, ids=_LOGICAL_ADDRESSING_ENTRY_CASES)
def test_readout_entry_without_block_index_on_logical_addressing_kind(readouts_qecx_dict: dict, case: str) -> None:
    """A readout entry without ``block_index`` on a logical-addressing kind is flagged at the entry, for either field.

    Only the key is removed, so ``READOUT_BLOCK_INDEX_REQUIRED`` is the one
    finding, at the entry, there being no key to point at. A check reading
    one field only gives no finding for the other case; one that also
    compares the absent value with the operand blocks adds a
    ``READOUT_BLOCK_INDEX_OPERAND`` finding.
    """
    kind, key, variant_name, field, var_path = _READOUT_ENTRIES[case]

    def mutate(d: dict) -> None:
        del readouts_variant(d, kind, key, variant_name)[field][0]["block_index"]

    findings = mutate_and_validate(readouts_qecx_dict, mutate)

    assert triples(findings) == [("READOUT_BLOCK_INDEX_REQUIRED", f"{var_path}.{field}[0]", "error")]


@pytest.mark.parametrize("case", _SINGLE_BLOCK_ENTRY_CASES, ids=_SINGLE_BLOCK_ENTRY_CASES)
def test_readout_entry_with_block_index_on_single_block_kind(readouts_qecx_dict: dict, case: str) -> None:
    """A readout entry carrying ``block_index`` on a single-block kind is flagged at the key, for either field.

    The added ``block_index`` is ``0``, a valid label on a logical-addressing
    kind, so ``READOUT_BLOCK_INDEX_FORBIDDEN`` is the one finding. A check
    left on one single-block kind or one field gives no finding for the
    other case; one pointing at the entry gives another path.
    """
    kind, key, variant_name, field, var_path = _READOUT_ENTRIES[case]

    def mutate(d: dict) -> None:
        readouts_variant(d, kind, key, variant_name)[field][0]["block_index"] = 0

    findings = mutate_and_validate(readouts_qecx_dict, mutate)

    assert triples(findings) == [("READOUT_BLOCK_INDEX_FORBIDDEN", f"{var_path}.{field}[0].block_index", "error")]


def test_readout_entry_block_index_matching_no_operand(readouts_qecx_dict: dict) -> None:
    """A readout entry whose ``block_index`` is no ``block`` label of its operand group is flagged at the key.

    The teleported ``s`` gate's operand group has the one label ``0``; the
    entry's ``block_index`` becomes ``5``, a non-negative integer the schema
    accepts, so ``READOUT_BLOCK_INDEX_OPERAND`` is the one finding. A check
    testing only that the key is present gives no finding here.
    """
    kind, key, variant_name, field, var_path = _READOUT_ENTRIES["transversal-logical_gates"]

    def mutate(d: dict) -> None:
        readouts_variant(d, kind, key, variant_name)[field][0]["block_index"] = 5

    findings = mutate_and_validate(readouts_qecx_dict, mutate)

    assert triples(findings) == [("READOUT_BLOCK_INDEX_OPERAND", f"{var_path}.{field}[0].block_index", "error")]


def test_reset_readout_entry_without_frame(readouts_qecx_dict: dict) -> None:
    """A readout entry without ``frame`` on a reset variant is flagged at the entry.

    Only the key is removed, so ``READOUT_FRAME_REQUIRED`` is the one
    finding, at the entry, there being no key to point at. A check that
    supplies a default frame on a reset, as every other kind has one, gives
    no finding here.
    """
    kind, key, variant_name, field, var_path = _RESET_READOUT_ENTRY

    def mutate(d: dict) -> None:
        del readouts_variant(d, kind, key, variant_name)[field][0]["frame"]

    findings = mutate_and_validate(readouts_qecx_dict, mutate)

    assert triples(findings) == [("READOUT_FRAME_REQUIRED", f"{var_path}.{field}[0]", "error")]


# The data measurement's transversal readout entry of the readouts fixture:
# register c_data_meas, 7 bits over the 7 block qubits, source H_Z, whose
# rows act on the qubits {0, 1, 2, 3}, {1, 2, 4, 5} and {2, 3, 5, 6}.
_DATA_MEASUREMENT_ENTRY = _READOUT_ENTRIES["transversal-data_measurement"]

# Single-rule shape mutations of that entry: (entry keys set, rule, path
# suffix of the finding). The indices [0, 1] keep every declared row within
# qubits 0 to 5, so a qubits list missing qubit 6 leaves coverage intact.
_TRANSVERSAL_SHAPE_CASES = {
    "repeated_qubit": (
        {"qubits": [0, 1, 2, 3, 4, 5, 5], "indices": [0, 1]}, "TRO_QUBITS_DISTINCT", ".qubits[6]"),
    "qubit_out_of_range": (
        {"qubits": [0, 1, 2, 3, 4, 5, 7], "indices": [0, 1]}, "TRO_QUBITS_RANGE", ".qubits[6]"),
    "decreasing_indices": ({"indices": [1, 0]}, "TRO_INDICES_ORDER", ".indices[1]"),
    "repeated_index": ({"indices": [0, 0]}, "TRO_INDICES_ORDER", ".indices[1]"),
    "index_out_of_range": (
        {"qubits": [0, 1, 2, 3, 4, 5, 6], "indices": [0, 1, 3]}, "TRO_INDICES_RANGE", ".indices[2]"),
}


@pytest.mark.parametrize("case", list(_TRANSVERSAL_SHAPE_CASES), ids=list(_TRANSVERSAL_SHAPE_CASES))
def test_transversal_readout_entry_shape(readouts_qecx_dict: dict, case: str) -> None:
    """A malformed ``qubits`` or ``indices`` on a ``transversal_readout_cregs`` entry is flagged at the offending element.

    Each mutation keeps the register's size equal to the qubits it reads
    and every declared row within them, so one rule fires, at the element
    breaking it: the later of two equal qubits, the qubit outside
    ``0 .. code.n - 1``, the index not greater than its predecessor (both
    for a decrease and for a repeat), the index at or past the source's
    three rows, which the coverage check, seeing the full ``qubits`` list,
    skips. An order check accepting repeats, or one reporting the entry
    instead of the element, gives no finding or another path.
    """
    kind, key, variant_name, field, var_path = _DATA_MEASUREMENT_ENTRY
    keys, rule, suffix = _TRANSVERSAL_SHAPE_CASES[case]

    def mutate(d: dict) -> None:
        readouts_variant(d, kind, key, variant_name)[field][0].update(keys)

    findings = mutate_and_validate(readouts_qecx_dict, mutate)

    assert triples(findings) == [(rule, f"{var_path}.{field}[0]{suffix}", "error")]


@pytest.mark.parametrize(
    ("indices", "rules_fired"),
    [([0, 1], ["TRO_REG_SIZE"]), (None, ["TRO_REG_SIZE", "TRO_COVERAGE"])],
    ids=["rows_inside_read_qubits", "every_row"])
def test_transversal_readout_partial_qubits(
        readouts_qecx_dict: dict, indices: list[int] | None, rules_fired: list[str]) -> None:
    """A ``qubits`` list of six qubits on the 7-bit register is a size finding, and a coverage finding when a row reaches qubit 6.

    ``qubits`` reads qubits 0 to 5, so the register's size differs from
    ``len(qubits)`` and ``TRO_REG_SIZE`` is reported at the entry. With
    ``indices`` ``[0, 1]`` every declared row lies within the read qubits;
    without ``indices`` every row is declared, and row 2 acts on qubit 6,
    so ``TRO_COVERAGE`` follows at ``qubits``. A coverage check ignoring
    ``indices`` flags the first case; one comparing the register's size
    with ``code.n`` in place of ``len(qubits)`` gives no size finding.
    """
    kind, key, variant_name, field, var_path = _DATA_MEASUREMENT_ENTRY

    def mutate(d: dict) -> None:
        entry = readouts_variant(d, kind, key, variant_name)[field][0]
        entry["qubits"] = [0, 1, 2, 3, 4, 5]
        if indices is not None:
            entry["indices"] = indices

    findings = mutate_and_validate(readouts_qecx_dict, mutate)

    paths = {"TRO_REG_SIZE": f"{var_path}.{field}[0]", "TRO_COVERAGE": f"{var_path}.{field}[0].qubits"}
    assert triples(findings) == [(rule, paths[rule], "error") for rule in rules_fired]


# syndrome_cregs index mutations on kinds other than the syndrome
# measurement: (entry case, indices, rule, path suffix). Each register has
# three bits over a source of three rows.
_SYNDROME_SHAPE_CASES = {
    "size-state_preparation": ("syndrome-state_preparation", [0, 1], "SYN_REG_SIZE", ""),
    "size-logical_measurement": ("syndrome-logical_measurement", [0, 1], "SYN_REG_SIZE", ""),
    "range-state_preparation": ("syndrome-state_preparation", [0, 1, 3], "SYN_INDICES_RANGE", ".indices[2]"),
}


@pytest.mark.parametrize("case", list(_SYNDROME_SHAPE_CASES), ids=list(_SYNDROME_SHAPE_CASES))
def test_syndrome_creg_shape_beyond_syndrome_measurement(readouts_qecx_dict: dict, case: str) -> None:
    """A ``syndrome_cregs`` register's size and indices are checked against its source on every kind.

    Two indices on the 3-bit register give ``SYN_REG_SIZE`` at the entry;
    three indices, one past the source's three rows, give
    ``SYN_INDICES_RANGE`` at that index. Size and range checks left on
    ``syndrome_measurement`` give no finding here.
    """
    entry_case, indices, rule, suffix = _SYNDROME_SHAPE_CASES[case]
    kind, key, variant_name, field, var_path = _READOUT_ENTRIES[entry_case]

    def mutate(d: dict) -> None:
        readouts_variant(d, kind, key, variant_name)[field][0]["indices"] = indices

    findings = mutate_and_validate(readouts_qecx_dict, mutate)

    assert triples(findings) == [(rule, f"{var_path}.{field}[0]{suffix}", "error")]


# Entries over H_X on the Bacon-Shor subsystem CSS fixture: (kind, key,
# variant name, field, variant path, entry). The transversal entry replaces
# the data measurement's absent field; the syndrome entry replaces the first
# entry of the syndrome measurement's field.
_UNCARRIED_SOURCE_CASES = {
    "transversal-data_measurement": (
        "data_measurement", "Z", "direct", "transversal_readout_cregs",
        "operations.data_measurement.Z.variants.direct",
        {"name": "c_data_meas", "source": "H_X", "indices": [0, 2]}),
    "syndrome-syndrome_measurement": (
        "syndrome_measurement", None, "bare_ancilla", "syndrome_cregs",
        "operations.syndrome_measurement.variants.bare_ancilla",
        {"name": "c_x_gauge", "source": "H_X"}),
}


@pytest.mark.parametrize("case", list(_UNCARRIED_SOURCE_CASES), ids=list(_UNCARRIED_SOURCE_CASES))
def test_readout_source_the_code_type_does_not_carry_is_the_one_finding(
        bacon_shor_subsystem_css_qecx_dict: dict, case: str) -> None:
    """An entry over ``H_X`` on a subsystem CSS code gives the source finding alone, though the code carries ``H_X``.

    The Bacon-Shor code carries ``H_X`` (two rows) as a declared seed, while
    its readout sources are ``gauge_X`` and ``gauge_Z``. The transversal
    entry's index 2 and the 6-bit gauge register both disagree with the two
    rows of ``H_X``, so size and range checks that run for any field the
    code carries add ``TRO_INDICES_RANGE`` or ``SYN_REG_SIZE``.
    """
    kind, key, variant_name, field, var_path, entry = _UNCARRIED_SOURCE_CASES[case]

    def mutate(d: dict) -> None:
        variant = readouts_variant(d, kind, key, variant_name)
        variant[field] = [entry, *variant.get(field, [])[1:]]

    findings = mutate_and_validate(bacon_shor_subsystem_css_qecx_dict, mutate)

    assert triples(findings) == [(_READOUT_SOURCE_RULES[field], f"{var_path}.{field}[0].source", "error")]


# The teleported s gate's transversal readout entry of the readouts fixture:
# register c_gate, 7 bits over the 7 qubits of operand block 0, source H_Z of
# three rows.
_TELEPORTED_ENTRY = _READOUT_ENTRIES["transversal-logical_gates"]

# The identity qubits list of the 7-bit register and a reordering of it.
_IDENTITY_QUBITS = [0, 1, 2, 3, 4, 5, 6]
_REVERSED_QUBITS = [6, 5, 4, 3, 2, 1, 0]


def _teleported_c_gate_entries(*changes: dict) -> list[dict]:
    """``c_gate`` entries over ``H_Z`` naming operand block 0, one per element of ``changes``, each updated with it."""
    return [{"name": "c_gate", "source": "H_Z", "block_index": 0, **change} for change in changes]


@pytest.mark.parametrize(
    "entries",
    [
        _teleported_c_gate_entries({"indices": [0, 1]}, {"indices": [1, 2]}),
        _teleported_c_gate_entries({}, {"indices": [2]}),
    ],
    ids=["common_row", "absent_indices"])
def test_transversal_readout_check_declared_twice(readouts_qecx_dict: dict, entries: list[dict]) -> None:
    """Two entries naming one register that declare a check twice are flagged at the later entry's ``name``.

    Rows ``[0, 1]`` and ``[1, 2]`` both declare row 1 of ``H_Z``; an entry
    without ``indices`` declares every row, so beside ``[2]`` row 2 is
    declared twice. Both entries read every
    block qubit and name block 0, so ``TRO_CHECK_UNIQUE`` is the one
    finding. A check flagging only equal ``indices`` lists gives no finding
    for either case, one reading an absent ``indices`` as no row none for
    the second; one reporting the earlier entry gives another path.
    """
    kind, key, variant_name, field, var_path = _TELEPORTED_ENTRY

    def mutate(d: dict) -> None:
        readouts_variant(d, kind, key, variant_name)[field] = entries

    findings = mutate_and_validate(readouts_qecx_dict, mutate)

    assert triples(findings) == [("TRO_CHECK_UNIQUE", f"{var_path}.{field}[1].name", "error")]


@pytest.mark.parametrize(
    ("later_change", "rules_fired"),
    [
        ({"qubits": _REVERSED_QUBITS}, ["TRO_SHARED_REGISTER"]),
        ({"qubits": _IDENTITY_QUBITS, "block_index": 5}, ["TRO_SHARED_REGISTER", "READOUT_BLOCK_INDEX_OPERAND"]),
    ],
    ids=["qubits_reordered", "block_index_differs"])
def test_transversal_readout_entries_of_one_register_disagree(
        readouts_qecx_dict: dict, later_change: dict, rules_fired: list[str]) -> None:
    """Two entries naming one register that disagree on its qubits or its block are flagged at the later entry's ``name``.

    The earlier entry reads row 0 through the identity ``qubits``, the later
    one row 1 through the same qubits reversed, or through the identity
    while naming block 5. Full-length ``qubits`` keep every row covered, so
    ``TRO_SHARED_REGISTER`` is the one finding of the first case. The
    teleported gate has the one operand block 0, so the second case also
    gives ``READOUT_BLOCK_INDEX_OPERAND`` at the later ``block_index``, after
    the agreement finding; no variant of the fixture has two operand blocks
    and a readout. A check comparing ``qubits`` as sets, or ignoring
    ``block_index``, gives no agreement finding for one case.
    """
    kind, key, variant_name, field, var_path = _TELEPORTED_ENTRY

    def mutate(d: dict) -> None:
        readouts_variant(d, kind, key, variant_name)[field] = _teleported_c_gate_entries(
            {"indices": [0], "qubits": _IDENTITY_QUBITS}, {"indices": [1], **later_change})

    findings = mutate_and_validate(readouts_qecx_dict, mutate)

    paths = {
        "TRO_SHARED_REGISTER": f"{var_path}.{field}[1].name",
        "READOUT_BLOCK_INDEX_OPERAND": f"{var_path}.{field}[1].block_index",
    }
    assert triples(findings) == [(rule, paths[rule], "error") for rule in rules_fired]


@pytest.mark.parametrize(
    "entries",
    [
        _teleported_c_gate_entries({"indices": [0]}, {"indices": [1], "qubits": _IDENTITY_QUBITS}),
        _teleported_c_gate_entries({}, {"indices": []}),
    ],
    ids=["absent_and_identity_qubits", "every_row_and_no_row"])
def test_transversal_readout_entries_of_one_register_agreeing_by_meaning(
        readouts_qecx_dict: dict, entries: list[dict]) -> None:
    """Two entries naming one register give no finding when they declare no check twice and read the same qubits, however written.

    An absent ``qubits`` reads bit ``i`` from block qubit ``i``, the reading
    the identity list of qubits 0 to 6 states on the 7-bit register; an
    empty ``indices`` declares no row, so beside an absent one, which
    declares every row, no check is declared twice. A check comparing ``qubits`` as written
    flags the first case under ``TRO_SHARED_REGISTER``; one treating an
    absent ``indices`` as overlapping every entry of its source flags the
    second under ``TRO_CHECK_UNIQUE``.
    """
    kind, key, variant_name, field, _var_path = _TELEPORTED_ENTRY

    def mutate(d: dict) -> None:
        readouts_variant(d, kind, key, variant_name)[field] = entries

    assert triples(mutate_and_validate(readouts_qecx_dict, mutate)) == []


# Readout entries whose register takes the other field's purpose: (entry
# case, purpose set on the register).
_CROSSED_PURPOSE_CASES = {
    "syndrome-state_preparation": "transversal_readout",
    "transversal-syndrome_measurement": "syndrome",
}


@pytest.mark.parametrize("case", list(_CROSSED_PURPOSE_CASES), ids=list(_CROSSED_PURPOSE_CASES))
def test_readout_register_carrying_the_other_fields_purpose(readouts_qecx_dict: dict, case: str) -> None:
    """A readout entry naming a register that carries the other field's purpose is flagged at its ``name``.

    The preparation's ``syndrome_cregs`` register ``c_synd`` takes
    ``"transversal_readout"``; the syndrome measurement's
    ``transversal_readout_cregs`` register ``c_x`` takes ``"syndrome"``.
    Both stay ``"output"``-scoped, so ``READOUT_PURPOSE_CROSSED`` is the one
    finding. A check covering one field only gives no finding for the other
    case; one reporting the register's ``purpose`` key gives another path.
    """
    kind, key, variant_name, field, var_path = _READOUT_ENTRIES[case]

    def mutate(d: dict) -> None:
        variant = readouts_variant(d, kind, key, variant_name)
        variant["cregs"][variant[field][0]["name"]]["purpose"] = _CROSSED_PURPOSE_CASES[case]

    findings = mutate_and_validate(readouts_qecx_dict, mutate)

    assert triples(findings) == [("READOUT_PURPOSE_CROSSED", f"{var_path}.{field}[0].name", "error")]


# A result register named in a readout field its kind excludes: (kind, key,
# variant name, field, variant path, the entry appended to the field). The
# data measurement's 7-bit c_data_meas moves from transversal_readout_cregs
# to syndrome_cregs over H_Z with seven indices (repeats are valid); the
# logical measurements' 1-bit c_result joins the field beside the variant's
# own entry, the transversal entry reading qubit 0 and declaring no row.
_RESULT_CREG_PLACEMENT_CASES = {
    "data_measurement-syndrome": (
        "data_measurement", "Z", "direct", "syndrome_cregs", "operations.data_measurement.Z.variants.direct",
        {"name": "c_data_meas", "source": "H_Z", "indices": [0, 1, 2, 0, 1, 2, 0]}),
    "logical_measurement-syndrome": (
        "logical_measurement", "Z", "bare_ancilla_with_z_checks", "syndrome_cregs",
        "operations.logical_measurement.Z[0].variants.bare_ancilla_with_z_checks",
        {"name": "c_result", "source": "H_Z", "indices": [0], "block_index": 0}),
    "logical_measurement-transversal": (
        "logical_measurement", "Z", "encoded_helper", "transversal_readout_cregs",
        "operations.logical_measurement.Z[0].variants.encoded_helper",
        {"name": "c_result", "source": "H_Z", "indices": [], "qubits": [0], "block_index": 0}),
}


@pytest.mark.parametrize("case", list(_RESULT_CREG_PLACEMENT_CASES), ids=list(_RESULT_CREG_PLACEMENT_CASES))
def test_result_creg_in_a_readout_field_its_kind_excludes(readouts_qecx_dict: dict, case: str) -> None:
    """A result register named in a readout field its kind excludes is flagged at that entry's ``name``.

    A data measurement's ``result_creg`` may stand in
    ``transversal_readout_cregs`` only, as the fixture's ``direct`` variant
    declares it (here moved to ``syndrome_cregs``, its
    ``transversal_readout_cregs`` emptied); a logical measurement's
    ``result_creg`` stands in neither field. Each register keeps its
    ``purpose``, its size matches the entry, and the transversal entry
    declares no row, so ``READOUT_RESULT_CREG`` is the one finding. A
    check covering the data measurement only, or ``syndrome_cregs`` only,
    gives no finding for a logical-measurement case; one reporting the
    variant's ``result_creg`` key gives another path.
    """
    kind, key, variant_name, field, var_path, entry = _RESULT_CREG_PLACEMENT_CASES[case]

    def mutate(d: dict) -> None:
        variant = readouts_variant(d, kind, key, variant_name)
        if kind == "data_measurement":
            variant["transversal_readout_cregs"] = []
        variant.setdefault(field, []).append(dict(entry))

    index = 0 if kind == "data_measurement" else 1
    findings = mutate_and_validate(readouts_qecx_dict, mutate)

    assert triples(findings) == [("READOUT_RESULT_CREG", f"{var_path}.{field}[{index}].name", "error")]


def _mutate_fragment(
        variant: dict, replacements: list[tuple[str, str]], qreg_updates: dict[str, dict] | None = None) -> None:
    """Apply each text replacement once to ``variant``'s QASM, then update or add its named quantum register entries.

    Each replaced text must occur in the QASM, so a stale recipe fails
    rather than leaving the fragment unchanged.
    """
    for old, new in replacements:
        assert old in variant["qasm"]
        variant["qasm"] = variant["qasm"].replace(old, new, 1)
    for name, update in (qreg_updates or {}).items():
        variant["qregs"].setdefault(name, {}).update(update)


# Readout registers of the readouts fixture's logical measurement Z[0] with a
# bit no measurement writes: (variant name, field, the measurement deleted,
# the field's entries or None to keep them, indices of the entries
# reported). encoded_helper's 7-bit c_check is split into two entries over
# the rows [0] and [1, 2], both reading every block qubit.
_UNMEASURED_READOUT_CASES = {
    "transversal": (
        "encoded_helper", "transversal_readout_cregs", "c_check[3] = measure a_check[3];\n", None, [0]),
    "syndrome": (
        "bare_ancilla_with_z_checks", "syndrome_cregs", "c_z_checks[1] = measure a_check[1];\n", None, [0]),
    "transversal_two_entries": (
        "encoded_helper", "transversal_readout_cregs", "c_check[3] = measure a_check[3];\n",
        [{"name": "c_check", "source": "H_Z", "indices": [0], "block_index": 0},
         {"name": "c_check", "source": "H_Z", "indices": [1, 2], "block_index": 0}],
        [0, 1]),
}


@pytest.mark.parametrize("case", list(_UNMEASURED_READOUT_CASES), ids=list(_UNMEASURED_READOUT_CASES))
def test_readout_register_with_a_bit_no_measurement_writes(readouts_qecx_dict: dict, case: str) -> None:
    """Each readout entry naming a register with a bit no measurement writes is flagged at its ``name``.

    Deleting one measurement leaves one bit of the register unwritten;
    nothing else reads the deleted statement, so ``READOUT_BITS_MEASURED``
    is the only rule firing. A check covering one field only gives no
    finding for the other field's case; one reporting per register gives
    one finding for the register two entries name.
    """
    variant_name, field, deleted, entries, reported = _UNMEASURED_READOUT_CASES[case]

    def mutate(d: dict) -> None:
        variant = readouts_variant(d, "logical_measurement", "Z", variant_name)
        _mutate_fragment(variant, [(deleted, "")])
        if entries is not None:
            variant[field] = entries

    findings = mutate_and_validate(readouts_qecx_dict, mutate)

    var_path = f"operations.logical_measurement.Z[0].variants.{variant_name}"
    assert triples(findings) == [
        ("READOUT_BITS_MEASURED", f"{var_path}.{field}[{index}].name", "error") for index in reported]


def test_readout_bit_measured_only_inside_an_if(readouts_qecx_dict: dict) -> None:
    """A readout bit written only by a measurement inside an ``if`` statement gives no finding.

    The measurement writing ``c_check[3]`` moves into the first ``if`` body
    of ``encoded_helper``. A check reading top-level measurements only
    flags the entry.
    """
    def mutate(d: dict) -> None:
        _mutate_fragment(readouts_variant(d, "logical_measurement", "Z", "encoded_helper"), [
            ("c_check[3] = measure a_check[3];\n", ""),
            ("if (c_check[4]) {\n", "if (c_check[4]) {\n  c_check[3] = measure a_check[3];\n")])

    assert triples(mutate_and_validate(readouts_qecx_dict, mutate)) == []


# Variants: data measurement


def test_dest_basis_key(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # outer key "P" is outside _BASIS_KEY_ALPHABET = {Z,X,Y}
        d["operations"]["data_measurement"]["P"] = d["operations"][
            "data_measurement"].pop("Z")

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    # Schema's basis-key pattern also rejects "P", so JSON_SCHEMA co-fires.
    assert triples(findings) == [
        ("JSON_SCHEMA", "operations.data_measurement", "error"),
        ("DEST_BASIS_KEY", "operations.data_measurement.P", "error"),
    ]


def test_dest_result_creg(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # result_creg names a creg that does not exist; dynamic-dispatch site
        # for DEST_RESULT_CREG (caller passes the rule_id).
        d["operations"]["data_measurement"]["Z"]["variants"]["direct"][
            "result_creg"] = "no_such_creg"

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("DEST_RESULT_CREG",
         "operations.data_measurement.Z.variants.direct.result_creg",
         "error"),
    ]


def test_dest_result_size(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # result_creg size 5 disagrees with code.n = 7
        d["operations"]["data_measurement"]["Z"]["variants"]["direct"][
            "cregs"]["c_data_meas"]["size"] = 5

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    # The qasm still declares c_data_meas at size 7, which now disagrees
    # with the variant's creg size 5; QASM_REGISTER_SIZE co-fires.
    assert triples(findings) == [
        ("QASM_REGISTER_SIZE",
         "operations.data_measurement.Z.variants.direct.qasm",
         "error"),
        ("DEST_RESULT_SIZE",
         "operations.data_measurement.Z.variants.direct.result_creg",
         "error"),
    ]


# block_index rejected on single-block operations

_SINGLE_BLOCK_DATA_REGISTER_PATHS = [
    "operations.state_preparation.0.variants.non_ft.qregs.q_data",
    "operations.reset.0.variants.non_ft.qregs.q_data",
    "operations.data_measurement.Z.variants.direct.qregs.q_data",
    "operations.syndrome_measurement.variants.non_ft.qregs.q_data",
]


def _navigate(d: dict, dotted_path: str) -> dict:
    """Return the nested value named by a dot-separated path from the document root."""
    node = d
    for key in dotted_path.split("."):
        node = node[key]
    return node


@pytest.mark.parametrize(
    "reg_path", _SINGLE_BLOCK_DATA_REGISTER_PATHS,
    ids=["state_preparation", "reset", "data_measurement", "syndrome_measurement"])
def test_reg_block_index_not_multiblock(steane_qecx_dict: dict, reg_path: str) -> None:
    def mutate(d: dict) -> None:
        _navigate(d, reg_path)["block_index"] = 1

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("REG_BLOCK_INDEX_NOT_MULTIBLOCK", reg_path, "error"),
    ]


def test_reg_block_index_not_multiblock_ignores_logical_gates(steane_qecx_dict: dict) -> None:
    """A logical-gate variant carries a block_index legitimately, so the single-block rule does not fire on it."""
    findings = validate_qecx(steane_qecx_dict)
    assert all(f.rule_id != "REG_BLOCK_INDEX_NOT_MULTIBLOCK" for f in findings)


# block_index rejected on a global-scoped register in every operation kind

def _add_global_block_index(variant: dict) -> None:
    """Add a global-scoped register carrying a block_index, wired into the QASM body.

    Mirrors css.qecx's ``global`` register template (``verify_global``).
    """
    variant["qregs"]["g_verify"] = {
        "scope": "global", "ref": "verify_global", "block_index": 0}
    variant["qasm"] = variant["qasm"].replace(
        "qubit[2] q_data;", "qubit[2] q_data;\nqubit[1] g_verify;", 1)


def test_reg_block_index_not_multiblock_global_single_block(css_qecx_dict: dict) -> None:
    """A global-scoped register carrying a block_index is rejected on a single-block operation."""
    def mutate(d: dict) -> None:
        _add_global_block_index(
            d["operations"]["state_preparation"]["00"]["variants"]["prep"])

    findings = mutate_and_validate(css_qecx_dict, mutate)

    assert triples(findings) == [
        ("REG_BLOCK_INDEX_NOT_MULTIBLOCK",
         "operations.state_preparation.00.variants.prep.qregs.g_verify",
         "error"),
    ]


def test_reg_block_index_not_multiblock_global_multi_block(css_qecx_dict: dict) -> None:
    """A global-scoped register carrying a block_index is rejected on a multi-block operation."""
    def mutate(d: dict) -> None:
        _add_global_block_index(
            d["operations"]["logical_gates"]["h"][0]["variants"]["plain"])

    findings = mutate_and_validate(css_qecx_dict, mutate)

    assert triples(findings) == [
        ("REG_BLOCK_INDEX_NOT_MULTIBLOCK",
         "operations.logical_gates.h[0].variants.plain.qregs.g_verify",
         "error"),
    ]


# Variants: logical measurement


# Steane has no logical_measurement section, so the three MEAS_* rules build
# a minimal one inline. The variant body satisfies variant_base (qasm,
# fault_tolerant) plus the result_creg required by logical_measurement_variant.
_LM_VARIANT = {
    "fault_tolerant": False,
    "qasm": "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[7] q_data;\nbit[1] c_meas;\nmeasure q_data[0] -> c_meas[0];",
    "qregs": {"q_data": {"scope": "block", "block_index": 0, "ref": "data_qreg"}},
    "cregs": {"c_meas": {"scope": "output", "size": 1}},
    "result_creg": "c_meas",
}


def test_meas_observable_format(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # observable key "P" is not in ^[IXYZ]+$
        d["operations"]["logical_measurement"] = {"P": [{
            "operands": [{"block": 0, "logical_qubit": None}],
            "default": "v", "variants": {"v": _LM_VARIANT},
        }]}

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("MEAS_OBSERVABLE_FORMAT", "operations.logical_measurement.P", "error"),
    ]


def test_meas_observable_length(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # observable "ZZ" has length 2 but operand list has length 1
        d["operations"]["logical_measurement"] = {"ZZ": [{
            "operands": [{"block": 0, "logical_qubit": None}],
            "default": "v", "variants": {"v": _LM_VARIANT},
        }]}

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("MEAS_OBSERVABLE_LENGTH", "operations.logical_measurement.ZZ[0]", "error"),
    ]


def test_meas_result_creg(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # result_creg references a creg absent from variant.cregs; the
        # _check_result_creg_ref helper is dispatched with rule_id
        # "MEAS_RESULT_CREG" from the logical_measurement caller.
        bad = {**_LM_VARIANT, "result_creg": "no_such_creg"}
        d["operations"]["logical_measurement"] = {"Z": [{
            "operands": [{"block": 0, "logical_qubit": None}],
            "default": "v", "variants": {"v": bad},
        }]}

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("MEAS_RESULT_CREG",
         "operations.logical_measurement.Z[0].variants.v.result_creg",
         "error"),
    ]


# Variants: result_creg purpose


def test_result_creg_purpose_data_measurement_wrong(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # data_measurement result_creg may only carry purpose logical_data
        d["operations"]["data_measurement"]["Z"]["variants"]["direct"][
            "cregs"]["c_data_meas"]["purpose"] = "syndrome"

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("RESULT_CREG_PURPOSE",
         "operations.data_measurement.Z.variants.direct.cregs.c_data_meas.purpose",
         "error"),
    ]


def test_result_creg_purpose_data_measurement_correct(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        d["operations"]["data_measurement"]["Z"]["variants"]["direct"][
            "cregs"]["c_data_meas"]["purpose"] = "logical_data"

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert not any(f.rule_id == "RESULT_CREG_PURPOSE" for f in findings)


def test_result_creg_purpose_logical_measurement_wrong(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # logical_measurement result_creg may only carry purpose logical_measurement
        variant = copy.deepcopy(_LM_VARIANT)
        variant["cregs"]["c_meas"]["purpose"] = "syndrome"
        d["operations"]["logical_measurement"] = {"Z": [{
            "operands": [{"block": 0, "logical_qubit": None}],
            "default": "v", "variants": {"v": variant},
        }]}

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("RESULT_CREG_PURPOSE",
         "operations.logical_measurement.Z[0].variants.v.cregs.c_meas.purpose",
         "error"),
    ]


def test_result_creg_purpose_logical_measurement_correct(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        variant = copy.deepcopy(_LM_VARIANT)
        variant["cregs"]["c_meas"]["purpose"] = "logical_measurement"
        d["operations"]["logical_measurement"] = {"Z": [{
            "operands": [{"block": 0, "logical_qubit": None}],
            "default": "v", "variants": {"v": variant},
        }]}

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert not any(
        f.rule_id in ("RESULT_CREG_PURPOSE", "JSON_SCHEMA") for f in findings
    )


def test_result_creg_scope_scratch_data_measurement(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # A scratch-scope result_creg is rejected by the result_creg-ref check
        d["operations"]["data_measurement"]["Z"]["variants"]["direct"][
            "cregs"]["c_data_meas"]["scope"] = "scratch"

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert ("DEST_RESULT_CREG",
            "operations.data_measurement.Z.variants.direct.result_creg",
            "error") in triples(findings)


def test_result_creg_scope_scratch_logical_measurement(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        variant = copy.deepcopy(_LM_VARIANT)
        variant["cregs"]["c_meas"]["scope"] = "scratch"
        d["operations"]["logical_measurement"] = {"Z": [{
            "operands": [{"block": 0, "logical_qubit": None}],
            "default": "v", "variants": {"v": variant},
        }]}

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert ("MEAS_RESULT_CREG",
            "operations.logical_measurement.Z[0].variants.v.result_creg",
            "error") in triples(findings)


# Variants: EC cycles


def test_ecc_default_ref(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # default names a variant key absent from error_correction_cycle.variants
        d["error_correction_cycle"]["default"] = "missing"

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("ECC_DEFAULT_REF", "error_correction_cycle.default", "error"),
    ]


def test_ecc_measurement_ref(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # measurement names a syndrome_measurement variant that does not exist
        d["error_correction_cycle"]["variants"]["non_ft"]["steps"][0][
            "measurement"] = "missing_variant"

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("ECC_MEASUREMENT_REF",
         "error_correction_cycle.variants.non_ft.steps[0].measurement",
         "error"),
    ]


def test_ecc_ref_resolve(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # repeat ref points at a path that does not resolve in the document
        d["error_correction_cycle"]["variants"]["repeated_non_ft"]["steps"][0][
            "repeat"]["ref"] = "code.does_not_exist"

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("ECC_REF_RESOLVE",
         "error_correction_cycle.variants.repeated_non_ft.steps[0].repeat",
         "error"),
    ]


def test_ecc_ref_type(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # code.name resolves to a string, not the integer required by repeat
        d["error_correction_cycle"]["variants"]["repeated_non_ft"]["steps"][0][
            "repeat"]["ref"] = "code.name"

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("ECC_REF_TYPE",
         "error_correction_cycle.variants.repeated_non_ft.steps[0].repeat",
         "error"),
    ]


def test_ecc_ref_resolve_out_of_anchor_section(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # The path exists, but its leading section is outside the anchor set.
        d["properties"]["rounds"] = 3
        d["error_correction_cycle"]["variants"]["repeated_non_ft"]["steps"][0][
            "repeat"]["ref"] = "properties.rounds"

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("ECC_REF_RESOLVE",
         "error_correction_cycle.variants.repeated_non_ft.steps[0].repeat",
         "error"),
    ]


# Logical gates and operators


def test_logical_op_count(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # code.k = 1 but two logical X operators are declared
        d["code"]["logical_operators"]["X"] = ["IIIIXXX", "XXXIIII"]

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("LOGICAL_OP_COUNT", "code.logical_operators.X", "error"),
    ]


def test_logical_op_length(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # Pauli string length 5 != code.n = 7
        d["code"]["logical_operators"]["X"] = ["IIIXX"]

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("LOGICAL_OP_LENGTH", "code.logical_operators.X[0]", "error"),
    ]


@pytest.mark.parametrize(
    "pauli_type, bad_op",
    [("X", "IIIIXXZ"), ("Z", "IIIIZZX")],
    ids=["x_with_z", "z_with_x"],
)
def test_css_logical_purity(steane_qecx_dict: dict, pauli_type: str, bad_op: str) -> None:
    def mutate(d: dict) -> None:
        d["code"]["logical_operators"][pauli_type][0] = bad_op

    findings = mutate_and_validate(steane_qecx_dict, mutate)
    assert triples(findings) == [
        ("CSS_LOGICAL_PURITY", f"code.logical_operators.{pauli_type}[0]", "error")
    ]


def test_css_logical_purity_not_checked_for_stabilizer(steane_stabilizer_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        d["code"]["logical_operators"]["X"][0] = "IIIIXXZ"

    findings = mutate_and_validate(steane_stabilizer_qecx_dict, mutate)
    assert not any(f.rule_id == "CSS_LOGICAL_PURITY" for f in findings)


# Registers


def test_reg_data_qreg_size(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # data_qreg.size = 5 disagrees with code.n = 7
        d["register_template"]["per_code_block"]["data_qreg"]["size"] = 5

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    # Shrinking the template data_qreg invalidates every QASM string that
    # declares q_data with the original size, so QASM_REGISTER_SIZE cascades
    # across every variant referencing data_qreg.
    qasm_paths = [
        "operations.syndrome_measurement.variants.non_ft.qasm",
        "operations.state_preparation.0.variants.non_ft.qasm",
        "operations.data_measurement.Z.variants.direct.qasm",
        "operations.reset.0.variants.non_ft.qasm",
        "operations.logical_gates.h[0].variants.transversal.qasm",
        "operations.logical_gates.s[0].variants.transversal.qasm",
        "operations.logical_gates.cx[0].variants.transversal.qasm",
        "operations.logical_gates.cx[0].variants.transversal.qasm",
    ]
    assert triples(findings) == [
        ("REG_DATA_QREG_SIZE",
         "register_template.per_code_block.data_qreg.size", "error"),
        *[("QASM_REGISTER_SIZE", p, "error") for p in qasm_paths],
    ]


def test_reg_data_qreg_purpose(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # purpose is enum-valid but must be 'logical_data' on data_qreg
        d["register_template"]["per_code_block"]["data_qreg"]["purpose"] = "syndrome"

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("REG_DATA_QREG_PURPOSE",
         "register_template.per_code_block.data_qreg.purpose", "error"),
    ]


@pytest.mark.parametrize(
    "comp_type, outer_key, variant_key",
    [("state_preparation", "0", "non_ft"),
     ("reset", "0", "non_ft"),
     ("data_measurement", "Z", "direct")],
    ids=["state_preparation", "reset", "data_measurement"],
)
def test_reg_data_qreg_binding(
        steane_qecx_dict: dict, comp_type: str, outer_key: str, variant_key: str) -> None:
    def mutate(d: dict) -> None:
        # A same-width scratch register in place of the inherited data register
        # drops the binding while keeping the QASM declaration consistent, and the
        # inserted reset first touches every qubit of the new scratch register (no co-fire).
        variant = d["operations"][comp_type][outer_key]["variants"][variant_key]
        variant["qregs"]["q_data"] = {"scope": "scratch", "size": 7}
        variant["qasm"] = variant["qasm"].replace("qubit[7] q_data;", "qubit[7] q_data;\nreset q_data;", 1)

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("REG_DATA_QREG_BINDING",
         f"operations.{comp_type}.{outer_key}.variants.{variant_key}", "error"),
    ]


def test_reg_name_uniqueness(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # adding an ancilla_qreg literally named "data_qreg" collides with
        # the per_code_block data_qreg, which is tracked under that name
        d["register_template"]["per_code_block"]["ancilla_qregs"][
            "data_qreg"] = {"size": 1, "purpose": "syndrome"}

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("REG_NAME_UNIQUENESS", "register_template", "error"),
    ]


def test_reg_inherited_ref(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # ref names a template register that does not exist
        d["operations"]["state_preparation"]["0"]["variants"]["non_ft"][
            "qregs"]["q_data"]["ref"] = "no_such_template_reg"

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("REG_INHERITED_REF",
         "operations.state_preparation.0.variants.non_ft.qregs.q_data",
         "error"),
    ]


def test_reg_inherited_ref_flavor_creg_to_quantum(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # An inherited classical register whose ref names a quantum template
        # register (the reserved data_qreg) is a flavor mismatch.
        d["operations"]["state_preparation"]["0"]["variants"]["non_ft"][
            "cregs"] = {"c_bad": {"scope": "block", "ref": "data_qreg"}}

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    # The unused-creg qasm cross-check fires alongside; assert the flavor rule
    # is present at its register path and the missing-ref rule does not also
    # fire (the ref exists, so this is a flavor mismatch, not a missing ref).
    path = "operations.state_preparation.0.variants.non_ft.cregs.c_bad"
    assert any(
        f.rule_id == "REG_INHERITED_REF_FLAVOR"
        and f.path == path
        and f.severity == "error"
        for f in findings
    )
    assert not any(f.rule_id == "REG_INHERITED_REF" for f in findings)


def test_reg_inherited_ref_flavor_qreg_to_creg(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # An inherited quantum register whose ref names a classical template
        # creg is the mirror flavor mismatch.
        d["register_template"]["per_code_block"]["cregs"] = {"flag": {"size": 1}}
        d["operations"]["state_preparation"]["0"]["variants"]["non_ft"][
            "qregs"]["q_bad"] = {"scope": "block", "ref": "flag"}

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    path = "operations.state_preparation.0.variants.non_ft.qregs.q_bad"
    assert any(
        f.rule_id == "REG_INHERITED_REF_FLAVOR"
        and f.path == path
        and f.severity == "error"
        for f in findings
    )


def test_reg_inherited_purpose_override(
        steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # inherited (scope=block, ref) qreg must not redeclare purpose
        d["operations"]["state_preparation"]["0"]["variants"]["non_ft"][
            "qregs"]["q_data"]["purpose"] = "logical_data"

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("REG_INHERITED_PURPOSE_OVERRIDE",
         "operations.state_preparation.0.variants.non_ft.qregs.q_data",
         "error"),
    ]


def test_reg_dynamic_name_unique(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # Adding a creg named "q_data" collides with the qreg of the same
        # name in the same variant. Every variant qasm declares q_data, so
        # the qasm-side cross-check fires alongside; relocating doesn't help.
        d["operations"]["data_measurement"]["Z"]["variants"]["direct"][
            "cregs"]["q_data"] = {"scope": "output", "size": 1}

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("REG_DYNAMIC_NAME_UNIQUE",
         "operations.data_measurement.Z.variants.direct.cregs.q_data",
         "error"),
        ("QASM_REGISTER_SIZE",
         "operations.data_measurement.Z.variants.direct.qasm",
         "error"),
    ]


def test_reg_dynamic_syndrome_scope(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # A scratch creg is discarded when the operation returns, so it cannot
        # carry syndrome outcomes.
        variant = d["operations"]["syndrome_measurement"]["variants"]["non_ft"]
        variant["cregs"]["c_scratch"] = {
            "scope": "scratch", "size": 2, "purpose": "syndrome"}
        variant["qasm"] = variant["qasm"].replace(
            "bit[3] c_z_syndrome;", "bit[3] c_z_syndrome;\nbit[2] c_scratch;")

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("REG_DYNAMIC_SYNDROME_SCOPE",
         "operations.syndrome_measurement.variants.non_ft.cregs.c_scratch",
         "error"),
    ]


@pytest.mark.parametrize(
    ("scope", "rules_fired"),
    [("scratch", ["REG_DYNAMIC_TRANSVERSAL_READOUT_SCOPE"]), ("output", [])],
    ids=["scratch", "output"])
def test_reg_dynamic_transversal_readout_scope(readouts_qecx_dict: dict, scope: str, rules_fired: list[str]) -> None:
    """A creg carrying ``"transversal_readout"`` is flagged at its entry when scratch-scoped, whether or not a field names it.

    The added 2-bit ``c_scr`` of the ``sequential`` syndrome measurement is
    named in no readout field, so no name rule co-fires. A scratch register
    is discarded when the operation returns and cannot carry readouts; an
    output-scoped one carries the purpose without a field naming it, the
    purpose being neither reserved nor required. A check left on registers
    named in a field gives no finding for the scratch case; one requiring
    such a register to be named flags the output case.
    """
    def mutate(d: dict) -> None:
        variant = readouts_variant(d, "syndrome_measurement", None, "sequential")
        variant["cregs"]["c_scr"] = {"scope": scope, "size": 2, "purpose": "transversal_readout"}
        variant["qasm"] = variant["qasm"].replace("bit[3] c_x_syndrome;", "bit[3] c_x_syndrome;\nbit[2] c_scr;")

    findings = mutate_and_validate(readouts_qecx_dict, mutate)

    assert triples(findings) == [
        (rule, "operations.syndrome_measurement.variants.sequential.cregs.c_scr", "error") for rule in rules_fired]


def test_reg_readout_purpose_reserved(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # A dynamic register carrying a logical-readout purpose seizes the
        # logical-outcome role from the register that should carry it.
        variant = d["operations"]["syndrome_measurement"]["variants"]["non_ft"]
        variant["cregs"]["c_readout"] = {
            "scope": "scratch", "size": 2, "purpose": "logical_data"}
        variant["qasm"] = variant["qasm"].replace(
            "bit[3] c_z_syndrome;", "bit[3] c_z_syndrome;\nbit[2] c_readout;")

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("REG_READOUT_PURPOSE_RESERVED",
         "operations.syndrome_measurement.variants.non_ft.cregs.c_readout",
         "error"),
    ]


def test_reg_readout_purpose_reserved_exempts_result_creg(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # The data-measurement result register legitimately carries logical_data.
        d["operations"]["data_measurement"]["Z"]["variants"]["direct"][
            "cregs"]["c_data_meas"]["purpose"] = "logical_data"

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == []


def test_reg_readout_purpose_reserved_not_double_reported_on_result_creg(
        steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # A result register with the wrong readout purpose is RESULT_CREG_PURPOSE's
        # concern; the reservation rule must not double-report it.
        d["operations"]["data_measurement"]["Z"]["variants"]["direct"][
            "cregs"]["c_data_meas"]["purpose"] = "logical_measurement"

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("RESULT_CREG_PURPOSE",
         "operations.data_measurement.Z.variants.direct.cregs.c_data_meas.purpose",
         "error"),
    ]


def test_reg_readout_purpose_reserved_flags_sibling_of_result_creg(
        steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # A sibling dynamic creg seizes a readout purpose in a variant that
        # already designates a result_creg: only the sibling is flagged.
        variant = d["operations"]["data_measurement"]["Z"]["variants"]["direct"]
        variant["cregs"]["c_seize"] = {
            "scope": "scratch", "size": 2, "purpose": "logical_data"}
        variant["qasm"] = variant["qasm"].replace(
            "bit[7] c_data_meas;", "bit[7] c_data_meas;\nbit[2] c_seize;")

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("REG_READOUT_PURPOSE_RESERVED",
         "operations.data_measurement.Z.variants.direct.cregs.c_seize",
         "error"),
    ]


def test_reg_readout_purpose_reserved_flags_output_scoped_seizer(
        steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # An output-scoped seizer is caught, not only a scratch-scoped one.
        variant = d["operations"]["syndrome_measurement"]["variants"]["non_ft"]
        variant["cregs"]["c_readout"] = {
            "scope": "output", "size": 2, "purpose": "logical_data"}
        variant["qasm"] = variant["qasm"].replace(
            "bit[3] c_z_syndrome;", "bit[3] c_z_syndrome;\nbit[2] c_readout;")

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("REG_READOUT_PURPOSE_RESERVED",
         "operations.syndrome_measurement.variants.non_ft.cregs.c_readout",
         "error"),
    ]


def test_reg_template_purpose_block_ancilla_logical_data(
        steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # logical_data belongs to data_qreg, not a block ancilla register
        d["register_template"]["per_code_block"]["ancilla_qregs"][
            "syndrome"]["purpose"] = "logical_data"

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("REG_TEMPLATE_PURPOSE",
         "register_template.per_code_block.ancilla_qregs.syndrome.purpose",
         "error"),
    ]


def test_reg_template_purpose_global_ancilla_logical_data(
        steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # logical_data belongs to data_qreg, not a global ancilla register
        d["register_template"]["global"] = {
            "ancilla_qregs": {"gdat": {"size": 1, "purpose": "logical_data"}}
        }

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("REG_TEMPLATE_PURPOSE",
         "register_template.global.ancilla_qregs.gdat.purpose",
         "error"),
    ]


def test_reg_template_purpose_global_creg_cat(
        steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # cat is a quantum-state purpose with no classical meaning
        d["register_template"]["global"] = {
            "cregs": {"gcat": {"size": 1, "purpose": "cat"}}
        }

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("REG_TEMPLATE_PURPOSE",
         "register_template.global.cregs.gcat.purpose",
         "error"),
    ]


def test_reg_template_purpose_block_creg_magic_state(
        steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # magic_state is a quantum-state purpose with no classical meaning
        d["register_template"]["per_code_block"]["cregs"] = {
            "mcr": {"size": 1, "purpose": "magic_state"}
        }

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("REG_TEMPLATE_PURPOSE",
         "register_template.per_code_block.cregs.mcr.purpose",
         "error"),
    ]


def test_reg_template_purpose_global_ancilla_allowed(
        steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # verification is a valid global ancilla purpose; no purpose error here
        d["register_template"]["global"] = {
            "ancilla_qregs": {"gver": {"size": 1, "purpose": "verification"}}
        }

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert not any(f.rule_id == "REG_TEMPLATE_PURPOSE" for f in findings)


def test_reg_template_purpose_admits_syndrome_on_a_global_ancilla(
        steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # syndrome names an extraction ancilla at either tier, shared or per block
        d["register_template"]["global"] = {
            "ancilla_qregs": {"gsyn": {"size": 1, "purpose": "syndrome"}}
        }

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert not any(f.rule_id == "REG_TEMPLATE_PURPOSE" for f in findings)


def test_reg_template_purpose_block_creg_syndrome(
        steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # syndrome outcomes live on a variant's output creg, never on a
        # persistent template creg
        d["register_template"]["per_code_block"]["cregs"] = {
            "csyn": {"size": 1, "purpose": "syndrome"}
        }

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("REG_TEMPLATE_PURPOSE",
         "register_template.per_code_block.cregs.csyn.purpose",
         "error"),
    ]


def test_reg_template_purpose_non_string_does_not_crash(
        steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # A non-string purpose is a schema-type error; the purpose rule must
        # skip it (not crash on the unhashable value) and leave it to schema.
        d["register_template"]["per_code_block"]["ancilla_qregs"][
            "syndrome"]["purpose"] = ["weird"]

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert not any(f.rule_id == "REG_TEMPLATE_PURPOSE" for f in findings)
    assert any(f.rule_id == "JSON_SCHEMA" for f in findings)


def test_reg_template_purpose_unknown_string_defers_to_schema(
        steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # An out-of-enum purpose is the schema's responsibility; the rule fires
        # only for recognized purposes, so it must not also flag this one.
        d["register_template"]["per_code_block"]["ancilla_qregs"][
            "syndrome"]["purpose"] = "bogus"

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert not any(f.rule_id == "REG_TEMPLATE_PURPOSE" for f in findings)
    assert any(f.rule_id == "JSON_SCHEMA" for f in findings)


def test_reg_name_pattern(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        ancilla = d["register_template"]["per_code_block"]["ancilla_qregs"]
        # Leading digit cannot sanitize to a valid PhysicalRegisterName logical
        # component; an underscore name is adapter-safe and must not fire.
        ancilla["1bad"] = {"size": 1, "purpose": "syndrome"}
        ancilla["verify_global"] = {"size": 1, "purpose": "verification"}

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    pattern_findings = [f for f in findings if f.rule_id == "REG_NAME_PATTERN"]
    assert triples(pattern_findings) == [
        ("REG_NAME_PATTERN",
         "register_template.per_code_block.ancilla_qregs.1bad",
         "error"),
    ]


# References


def test_ref_key_unique(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # Append a duplicate of an existing reference; overwriting an existing
        # entry's key would also break any citation that points at the old key.
        d["properties"]["references"].append(
            copy.deepcopy(d["properties"]["references"][0]))

    # The duplicate lands at the end, so its index tracks the reference count.
    dup_index = len(steane_qecx_dict["properties"]["references"])
    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("REF_KEY_UNIQUE", f"properties.references[{dup_index}].key", "error"),
    ]


def test_ref_key_resolve(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # variant cites a reference key absent from properties.references
        d["operations"]["state_preparation"]["0"]["variants"]["non_ft"][
            "references"] = ["unknown_citation"]

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("REF_KEY_RESOLVE",
         "operations.state_preparation.0.variants.non_ft.references[0]",
         "error"),
    ]


def test_ref_key_resolve_ecc_variant(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # ec cycle variant cites a reference key absent from properties.references
        d["error_correction_cycle"]["variants"]["non_ft"][
            "references"] = ["unknown_citation"]

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("REF_KEY_RESOLVE",
         "error_correction_cycle.variants.non_ft.references[0]",
         "error"),
    ]


# Version


def test_version_major(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # major 99 is unsupported by the loader; representative of all three
        # VERSION_MAJOR raise sites (parse failure, int-parse failure,
        # unsupported-major).
        d["qec_version"] = "99.0"

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [("VERSION_MAJOR", "qec_version", "error")]


def test_version_minor(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # minor newer than loader minor is a forward-compat warning
        d["qec_version"] = "0.99"

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [("VERSION_MINOR", "qec_version", "warning")]


def test_a_document_declaring_the_current_version_validates_without_findings(steane_qecx_dict: dict) -> None:
    """A valid document that declares the newest format version the package supports yields no finding."""
    def mutate(d: dict) -> None:
        d["qec_version"] = CURRENT_QECX_VERSION

    assert mutate_and_validate(steane_qecx_dict, mutate) == []


# Format features and required features
#
# The cases install the test-only features of ``sample_format_features``:
# valid/color_488_d5.qecx uses both, trivial/subsystem_css.qecx only the
# feature readers need not understand, valid/steane_7_1_3.qecx neither. Only
# the findings of the three feature rules are compared, since the version
# rules also report a declared version newer than the package's own.

_FEATURE_RULES = frozenset({"VERSION_FEATURES", "REQUIRED_FEATURES_KNOWN", "REQUIRED_FEATURES_COMPLETE"})

# A feature name no feature table holds.
_UNKNOWN_FEATURE = "unknown_feature"

# Marks a top-level field the mutation removes.
_ABSENT = object()


def _validate_listing(
        base_dict: dict, sample: SampleFormatFeatures, qec_version: str,
        required: Any = _ABSENT) -> list[ValidationError]:
    """The findings for ``base_dict`` declaring ``qec_version`` and listing ``required``.

    In a ``required`` list the tokens ``"must_understand"`` and
    ``"optional"`` stand for the names of the sample features; ``_ABSENT``
    removes the field.
    """
    tokens = {"must_understand": sample.must_understand.name, "optional": sample.optional.name}

    def mutate(d: dict) -> None:
        d["qec_version"] = qec_version
        if required is _ABSENT:
            d.pop("required_features", None)
        elif isinstance(required, list):
            d["required_features"] = [tokens.get(entry, entry) if isinstance(entry, str) else entry
                                      for entry in required]
        else:
            d["required_features"] = required

    return mutate_and_validate(base_dict, mutate)


def _feature_findings(
        base_dict: dict, sample: SampleFormatFeatures, qec_version: str,
        required: Any = _ABSENT) -> list[tuple[str, str, str]]:
    """The feature-rule findings of ``_validate_listing`` as ``(rule_id, path, severity)`` triples."""
    return [t for t in triples(_validate_listing(base_dict, sample, qec_version, required)) if t[0] in _FEATURE_RULES]


@pytest.mark.parametrize(
    ("base", "required"),
    [("subsystem_css_qecx_dict", _ABSENT), ("color_code_qecx_dict", ["must_understand"])],
    ids=["one_feature", "two_features"])
def test_version_features_flags_a_declared_version_older_than_a_used_feature(
        sample_format_features: SampleFormatFeatures, request: pytest.FixtureRequest, base: str,
        required: Any) -> None:
    """A declared version older than the features a document uses needs is one ``VERSION_FEATURES`` error at ``qec_version``."""
    findings = _feature_findings(request.getfixturevalue(base), sample_format_features, "0.1", required)

    assert findings == [("VERSION_FEATURES", "qec_version", "error")]


@pytest.mark.parametrize("qec_version", ["0.2", "0.10"])
def test_version_features_accepts_a_declared_version_covering_the_used_features(
        sample_format_features: SampleFormatFeatures, subsystem_css_qecx_dict: dict, qec_version: str) -> None:
    """A declared version at or after the version a used feature needs, minor numbers compared as numbers, is no finding."""
    assert _feature_findings(subsystem_css_qecx_dict, sample_format_features, qec_version) == []


def test_version_features_ignores_features_the_document_does_not_use(
        sample_format_features: SampleFormatFeatures, steane_qecx_dict: dict) -> None:
    """A document using no format feature may declare a version older than the features in the table."""
    assert _feature_findings(steane_qecx_dict, sample_format_features, "0.1") == []


def test_version_features_ignores_a_malformed_declared_version(
        sample_format_features: SampleFormatFeatures, subsystem_css_qecx_dict: dict) -> None:
    """A ``qec_version`` that is not a ``"major.minor"`` string yields no ``VERSION_FEATURES`` finding."""
    assert _feature_findings(subsystem_css_qecx_dict, sample_format_features, "two") == []


def test_version_features_accepts_a_very_long_declared_version(
        sample_format_features: SampleFormatFeatures, subsystem_css_qecx_dict: dict) -> None:
    """A ``qec_version`` with more digits than Python converts to a number does not raise and yields no feature finding."""
    assert _feature_findings(subsystem_css_qecx_dict, sample_format_features, "0." + "9" * 5000) == []


def test_required_features_known_flags_each_unknown_entry(
        sample_format_features: SampleFormatFeatures, steane_qecx_dict: dict) -> None:
    """Each ``required_features`` entry naming an unknown feature is one ``REQUIRED_FEATURES_KNOWN`` error at that entry."""
    findings = _feature_findings(
        steane_qecx_dict, sample_format_features, "0.2", [_UNKNOWN_FEATURE, "another_unknown_feature"])

    assert findings == [
        ("REQUIRED_FEATURES_KNOWN", "required_features[0]", "error"),
        ("REQUIRED_FEATURES_KNOWN", "required_features[1]", "error"),
    ]


def test_required_features_reports_an_unknown_name_only_as_unknown(
        sample_format_features: SampleFormatFeatures, color_code_qecx_dict: dict) -> None:
    """An unknown name beside the complete list of used must-understand features is a ``REQUIRED_FEATURES_KNOWN`` error only."""
    findings = _feature_findings(
        color_code_qecx_dict, sample_format_features, "0.2", ["must_understand", _UNKNOWN_FEATURE])

    assert findings == [("REQUIRED_FEATURES_KNOWN", "required_features[1]", "error")]


@pytest.mark.parametrize("required", [_ABSENT, []], ids=["absent", "empty"])
def test_required_features_complete_flags_a_missing_feature(
        sample_format_features: SampleFormatFeatures, color_code_qecx_dict: dict, required: Any) -> None:
    """A ``required_features`` omitting a used must-understand feature is a ``REQUIRED_FEATURES_COMPLETE`` error.

    An absent list counts as an empty one; the color code uses the
    must-understand feature.
    """
    findings = _feature_findings(color_code_qecx_dict, sample_format_features, "0.2", required)

    assert findings == [("REQUIRED_FEATURES_COMPLETE", "required_features", "error")]


@pytest.mark.parametrize(
    ("base", "required"),
    [("steane_qecx_dict", ["must_understand"]),
     ("subsystem_css_qecx_dict", ["optional"]),
     ("color_code_qecx_dict", ["must_understand", "optional"])],
    ids=["unused_feature", "used_optional_feature", "beside_the_used_feature"])
def test_required_features_complete_flags_an_extra_feature(
        sample_format_features: SampleFormatFeatures, request: pytest.FixtureRequest, base: str,
        required: list[str]) -> None:
    """A listed known feature other than a must-understand feature the document uses is a ``REQUIRED_FEATURES_COMPLETE`` error."""
    findings = _feature_findings(request.getfixturevalue(base), sample_format_features, "0.2", required)

    assert findings == [("REQUIRED_FEATURES_COMPLETE", "required_features", "error")]


@pytest.mark.parametrize(
    ("base", "required"),
    [("color_code_qecx_dict", ["must_understand"]),
     ("subsystem_css_qecx_dict", _ABSENT),
     ("steane_qecx_dict", _ABSENT),
     ("steane_qecx_dict", [])],
    ids=["must_understand_feature", "optional_feature", "no_feature", "no_feature_empty_list"])
def test_required_features_accepts_the_used_must_understand_features(
        sample_format_features: SampleFormatFeatures, request: pytest.FixtureRequest, base: str,
        required: Any) -> None:
    """A ``required_features`` naming exactly the used must-understand features is no finding.

    With no such feature, an absent and an empty list both qualify.
    """
    assert _feature_findings(request.getfixturevalue(base), sample_format_features, "0.2", required) == []


# The color code uses the must-understand feature, so a non-list read as an empty list would report it
# missing, and a repeated name counted twice would not match the one used feature.
@pytest.mark.parametrize(
    ("base", "required"),
    [("color_code_qecx_dict", _UNKNOWN_FEATURE),
     ("color_code_qecx_dict", {}),
     ("color_code_qecx_dict", ["must_understand", 5]),
     ("steane_qecx_dict", [5]),
     ("color_code_qecx_dict", ["must_understand", "must_understand"])],
    ids=["string", "object", "non_string_beside_used_feature", "non_string_only", "repeated_name"])
def test_required_features_shape_reports_a_schema_error_and_no_feature_finding(
        sample_format_features: SampleFormatFeatures, request: pytest.FixtureRequest, base: str,
        required: Any) -> None:
    """A ``required_features`` not an array of distinct strings is a ``JSON_SCHEMA`` error in it and no feature-rule finding."""
    found = triples(_validate_listing(request.getfixturevalue(base), sample_format_features, "0.2", required))
    schema = [t for t in found if t[0] == "JSON_SCHEMA"]

    assert schema
    assert all(severity == "error" for _, _, severity in schema)
    assert all(path == "required_features" or path.startswith("required_features.") for _, path, _ in schema)
    assert [t for t in found if t[0] in _FEATURE_RULES] == []


def test_validate_qecx_file_reports_an_unknown_required_feature(tmp_path: Path) -> None:
    """An unknown ``required_features`` entry of an archive is one ``REQUIRED_FEATURES_KNOWN`` error of ``validate_qecx_file``."""
    findings = validate_qecx_file(listing_required_features(STEANE_ARCHIVE, tmp_path, [_UNKNOWN_FEATURE]))

    assert triples(findings) == [("REQUIRED_FEATURES_KNOWN", "required_features[0]", "error")]


# A reader of a document newer than it needs the names of the features it
# lacks, and the versions that introduced them, so the findings name them: the
# tests lock the names and versions as tokens, not the wording.


@pytest.mark.parametrize(
    ("optional_since", "must_understand_since", "qec_version"),
    [((0, 2), (0, 2), "0.1"), ((0, 2), (0, 10), "0.2")],
    ids=["both_uncovered", "one_covered"])
def test_version_features_finding_names_each_uncovered_feature_with_its_version(
        sample_format_features: SampleFormatFeatures, monkeypatch: pytest.MonkeyPatch, color_code_qecx_dict: dict,
        optional_since: tuple[int, int], must_understand_since: tuple[int, int], qec_version: str) -> None:
    """The ``VERSION_FEATURES`` finding names each uncovered used feature with its version, and no covered feature.

    The color code uses both sample features, which the cases move to the
    given versions.
    """
    table = (replace(sample_format_features.optional, since=optional_since),
             replace(sample_format_features.must_understand, since=must_understand_since))
    monkeypatch.setattr(features, "FORMAT_FEATURES", table)
    declared = tuple(int(number) for number in qec_version.split("."))
    uncovered = [feature for feature in table if feature.since > declared]
    covered = [feature for feature in table if feature.since <= declared]

    messages = [f.message for f in _validate_listing(
        color_code_qecx_dict, sample_format_features, qec_version, ["must_understand"])
        if f.rule_id == "VERSION_FEATURES"]

    assert len(messages) == 1
    assert all(feature.name in messages[0] and feature_version(feature) in messages[0] for feature in uncovered)
    assert all(feature.name not in messages[0] for feature in covered)


def test_required_features_known_finding_names_the_unknown_feature(
        sample_format_features: SampleFormatFeatures, steane_qecx_dict: dict) -> None:
    """The ``REQUIRED_FEATURES_KNOWN`` finding names the unknown feature."""
    messages = [f.message for f in _validate_listing(
        steane_qecx_dict, sample_format_features, "0.2", [_UNKNOWN_FEATURE])
        if f.rule_id == "REQUIRED_FEATURES_KNOWN"]

    assert len(messages) == 1
    assert _UNKNOWN_FEATURE in messages[0]


def test_required_features_complete_finding_names_the_omitted_and_extra_features(
        sample_format_features: SampleFormatFeatures, color_code_qecx_dict: dict) -> None:
    """The ``REQUIRED_FEATURES_COMPLETE`` finding names the used must-understand feature omitted and the extra feature listed.

    The color code uses both features and lists only the one readers need
    not understand.
    """
    messages = [f.message for f in _validate_listing(
        color_code_qecx_dict, sample_format_features, feature_version(sample_format_features.optional), ["optional"])
        if f.rule_id == "REQUIRED_FEATURES_COMPLETE"]

    assert len(messages) == 1
    assert sample_format_features.must_understand.name in messages[0]
    assert sample_format_features.optional.name in messages[0]


# Mutation: code-type field gating


def test_stabilizer_gens_code_type(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # CSS code with stabilizer_generators is forbidden
        d["code"]["stabilizer_generators"] = ["XXXXIII"]

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("STABILIZER_GENS_CODE_TYPE", "code.stabilizer_generators", "error"),
    ]


def test_gauge_gens_code_type(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # CSS code with gauge_generators is forbidden
        d["code"]["gauge_generators"] = ["XXXXIII"]

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("GAUGE_GENS_CODE_TYPE", "code.gauge_generators", "error"),
    ]


# File-level


def test_file_not_found(tmp_path: Path) -> None:
    findings = validate_qecx_file(tmp_path / "nope.qecx")

    assert [(f.rule_id, f.severity) for f in findings] == [("FILE_NOT_FOUND", "error")]


def test_json_parse_error(tmp_path: Path) -> None:
    target = tmp_path / "garbage.qecx"
    target.write_bytes(b"not json at all")

    findings = validate_qecx_file(target)

    assert [(f.rule_id, f.severity) for f in findings] == [("JSON_PARSE_ERROR", "error")]


def test_json_schema(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # dropping a top-level required field must surface as JSON_SCHEMA
        d.pop("qec_version")

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [("JSON_SCHEMA", "<root>", "error")]


def test_ref_in_inline(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # Inject a $ref dict at a fresh top-level key so the existing required
        # sections stay schema-valid; refs are only legal in an archive container.
        d["extra_section"] = {"$ref": "x.json"}

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [("REF_IN_INLINE", "extra_section", "error")]


# Code, registers, gates


def test_css_orthogonality(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # Flip H_X[0][6] from 0 to 1 so H_X @ H_Z^T != 0 mod 2.
        d["code"]["H_X"][0][6] = 1

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [("CSS_ORTHOGONALITY", "code", "error")]


def test_matrix_columns(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # Drop the last column of H_X so it has 6 columns instead of n=7.
        d["code"]["H_X"] = [row[:6] for row in d["code"]["H_X"]]

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [("MATRIX_COLUMNS", "code.H_X", "error")]


def test_stabilizer_gen_length(
        steane_stabilizer_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # 6 characters instead of code.n = 7.
        d["code"]["stabilizer_generators"][2] = "IIXXIX"

    findings = mutate_and_validate(
        steane_stabilizer_qecx_dict, mutate)

    assert triples(findings) == [
        ("STABILIZER_GEN_LENGTH", "code.stabilizer_generators[2]", "error"),
    ]


def test_reg_block_index_gate_map(
        steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # logical-addressing scope='block' qregs must declare block_index.
        d["operations"]["logical_gates"]["h"][0]["variants"]["transversal"][
            "qregs"]["q_data"].pop("block_index", None)

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("REG_BLOCK_INDEX_GATE_MAP",
         "operations.logical_gates.h[0].variants.transversal.qregs.q_data",
         "error"),
    ]


def test_gate_block_index_consistency(
        steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # block_index=5 but the gate's operands list only contains block 0.
        d["operations"]["logical_gates"]["h"][0]["variants"]["transversal"][
            "qregs"]["q_data"]["block_index"] = 5

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("GATE_BLOCK_INDEX_CONSISTENCY",
         "operations.logical_gates.h[0].variants.transversal.qregs.q_data",
         "error"),
    ]


@pytest.mark.parametrize(
    "bad_index", [0, 1], ids=["unhashable_first", "unhashable_second"])
def test_gate_block_index_consistency_partial_blocks_reports_schema_only(
        steane_qecx_dict: dict, bad_index: int) -> None:
    def mutate(d: dict) -> None:
        # The unhashable block-0 label is dropped from the collected blocks,
        # leaving block_index 0 unmatched by the surviving block 1 alone.
        operands = [{"block": 1, "logical_qubit": None}]
        operands.insert(bad_index, {"block": [0], "logical_qubit": None})
        d["operations"]["logical_gates"]["h"][0]["operands"] = operands

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("JSON_SCHEMA",
         f"operations.logical_gates.h.0.operands.{bad_index}.block", "error"),
    ]


def test_gate_block_index_consistency_bool_block_reports_schema_only(
        steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # A bool block must not be read as block 1: excluding it keeps the
        # consistency check from firing block_index 0 against a phantom block.
        d["operations"]["logical_gates"]["h"][0]["operands"][0]["block"] = True

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("JSON_SCHEMA", "operations.logical_gates.h.0.operands.0.block",
         "error"),
    ]


def test_gate_block_index_consistency_non_dict_operand_reports_schema_only(
        steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # A non-dict operand entry leaves an incomplete block view; the
        # consistency check must skip rather than fire block_index 0 against
        # the surviving sibling's block 1.
        d["operations"]["logical_gates"]["h"][0]["operands"] = [
            {"block": 1, "logical_qubit": None},
            "not-an-operand",
        ]

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("JSON_SCHEMA", "operations.logical_gates.h.0.operands.1", "error"),
    ]


def test_reg_block_index_gate_map_with_unhashable_operand_block(
        steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # The block_index presence rule reads no operand blocks, so an
        # unhashable one must not suppress it.
        group = d["operations"]["logical_gates"]["h"][0]
        group["operands"] = [
            {"block": [0], "logical_qubit": None},
            {"block": 1, "logical_qubit": None},
        ]
        group["variants"]["transversal"]["qregs"]["q_data"].pop(
            "block_index", None)

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("JSON_SCHEMA", "operations.logical_gates.h.0.operands.0.block",
         "error"),
        ("REG_BLOCK_INDEX_GATE_MAP",
         "operations.logical_gates.h[0].variants.transversal.qregs.q_data",
         "error"),
    ]


def test_gate_group_signature_unique(
        steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # Append a duplicate operand group; two groups under "h" then share
        # the same (block, logical_qubit) signature.
        h = d["operations"]["logical_gates"]["h"]
        h.append(copy.deepcopy(h[0]))

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("GATE_GROUP_SIGNATURE_UNIQUE",
         "operations.logical_gates.h[1]", "error"),
    ]


@pytest.mark.parametrize(
    "logical_qubit", [None, 0], ids=["wildcard", "concrete"])
def test_gate_group_signature_unique_up_to_block_relabelling(
        steane_qecx_dict: dict, logical_qubit: int | None) -> None:
    def mutate(d: dict) -> None:
        # Append a duplicate operand group relabelled to block 1; the two
        # groups under "h" then share one signature up to that renaming.
        h = d["operations"]["logical_gates"]["h"]
        h[0]["operands"][0]["logical_qubit"] = logical_qubit
        relabelled = copy.deepcopy(h[0])
        relabelled["operands"][0]["block"] = 1
        relabelled["variants"]["transversal"]["qregs"]["q_data"][
            "block_index"] = 1
        h.append(relabelled)

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("GATE_GROUP_SIGNATURE_UNIQUE",
         "operations.logical_gates.h[1]", "error"),
    ]


@pytest.mark.parametrize(
    "block", [[0], {"nested": 0}], ids=["list", "dict"])
def test_operand_block_unhashable_reports_schema_only(
        steane_qecx_dict: dict, block: list | dict) -> None:
    def mutate(d: dict) -> None:
        # An unhashable block cannot key the signature or per-block
        # bookkeeping the semantic operand rules build.
        d["operations"]["logical_gates"]["h"][0]["operands"][0][
            "block"] = block

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("JSON_SCHEMA", "operations.logical_gates.h.0.operands.0.block",
         "error"),
    ]


def test_gate_group_signature_unique_with_unhashable_sibling_group(
        steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # Two well-typed groups duplicating up to block relabelling, plus a
        # third group carrying an unhashable block.
        h = d["operations"]["logical_gates"]["h"]
        relabelled = copy.deepcopy(h[0])
        relabelled["operands"][0]["block"] = 1
        relabelled["variants"]["transversal"]["qregs"]["q_data"][
            "block_index"] = 1
        h.append(relabelled)
        unhashable = copy.deepcopy(h[0])
        unhashable["operands"][0]["block"] = [0]
        h.append(unhashable)

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("JSON_SCHEMA", "operations.logical_gates.h.2.operands.0.block",
         "error"),
        ("GATE_GROUP_SIGNATURE_UNIQUE",
         "operations.logical_gates.h[1]", "error"),
    ]


def test_gate_group_signature_unique_non_dict_sibling_reports_schema_only(
        steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # A non-dict operand in a sibling group must not be filtered down to a
        # signature that falsely collides with h[0]: the group is skipped, and
        # only the malformed entry's schema error remains.
        h = d["operations"]["logical_gates"]["h"]
        sibling = copy.deepcopy(h[0])
        sibling["operands"].append("not-an-operand")
        h.append(sibling)

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("JSON_SCHEMA", "operations.logical_gates.h.1.operands.1", "error"),
    ]


def test_gate_logical_qubit_range_bool_reports_schema_only(
        steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # A bool logical_qubit must not be read as the index 1 and range-checked
        # against k; only its schema type error remains.
        d["operations"]["logical_gates"]["h"][0]["operands"][0][
            "logical_qubit"] = True

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("JSON_SCHEMA",
         "operations.logical_gates.h.0.operands.0.logical_qubit", "error"),
    ]


def test_gate_group_signature_unique_list_logical_qubit_reports_schema_only(
        steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # A list-valued logical_qubit leaves the operand signature unhashable;
        # the uniqueness check must skip the group, not raise on the lookup.
        d["operations"]["logical_gates"]["h"][0]["operands"][0][
            "logical_qubit"] = [0]

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("JSON_SCHEMA",
         "operations.logical_gates.h.0.operands.0.logical_qubit", "error"),
    ]


def test_gate_group_wildcard_tie(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # Mirror-image wildcards on the two-block cx: each group pins one
        # position and wildcards the other, on opposite blocks. A call pinning
        # both positions is accepted by both groups with one pinned position
        # each, so neither is the most specific. No third group pins more, so
        # nothing outranks the pair and the tie is unavoidable.
        cx = d["operations"]["logical_gates"]["cx"]
        cx[0]["operands"][1]["logical_qubit"] = 0
        mirrored = copy.deepcopy(cx[0])
        mirrored["operands"][0]["logical_qubit"] = 0
        mirrored["operands"][1]["logical_qubit"] = None
        cx.append(mirrored)

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("GATE_GROUP_WILDCARD_TIE",
         "operations.logical_gates.cx[1]", "error"),
    ]


def test_gate_group_wildcard_tie_warns_when_a_third_group_outranks_the_pair(
        css_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # The tied mirror-image pair, plus a third group pinning both blocks in
        # agreement with the pair. It outranks the pair on the calls they tie
        # on, so lookup still resolves those calls and the finding is a warning.
        # This split is non-degenerate only at k >= 2: at k == 1 the outranking
        # group would instead render the pair unreachable (GATE_GROUP_WILDCARD_
        # SHADOWED), so this case lives on the trivial k=2 css code.
        swap = d["operations"]["logical_gates"]["swap"]
        first = copy.deepcopy(swap[2])
        first["operands"] = [
            {"block": 0, "logical_qubit": None},
            {"block": 0, "logical_qubit": None},
            {"block": 1, "logical_qubit": 0},
            {"block": 1, "logical_qubit": 1},
        ]
        second = copy.deepcopy(first)
        second["operands"] = [
            {"block": 0, "logical_qubit": 0},
            {"block": 0, "logical_qubit": 1},
            {"block": 1, "logical_qubit": None},
            {"block": 1, "logical_qubit": None},
        ]
        agreeing = copy.deepcopy(first)
        agreeing["operands"] = [
            {"block": 0, "logical_qubit": 0},
            {"block": 0, "logical_qubit": 1},
            {"block": 1, "logical_qubit": 0},
            {"block": 1, "logical_qubit": 1},
        ]
        swap[2:] = [first, second, agreeing]

    findings = mutate_and_validate(css_qecx_dict, mutate)

    assert triples(findings) == [
        ("GATE_GROUP_WILDCARD_TIE",
         "operations.logical_gates.swap[3]", "warning"),
    ]


def test_gate_group_wildcard_tie_errors_when_the_outranking_group_disagrees(
        css_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # A third group pins more positions but pins block 0 in the opposite
        # order to the second, so it accepts none of the calls the pair ties
        # on and cannot outrank them. The finding stays an error.
        swap = d["operations"]["logical_gates"]["swap"]
        first = copy.deepcopy(swap[2])
        first["operands"] = [
            {"block": 0, "logical_qubit": None},
            {"block": 0, "logical_qubit": None},
            {"block": 1, "logical_qubit": 0},
            {"block": 1, "logical_qubit": 1},
        ]
        second = copy.deepcopy(first)
        second["operands"] = [
            {"block": 0, "logical_qubit": 0},
            {"block": 0, "logical_qubit": 1},
            {"block": 1, "logical_qubit": None},
            {"block": 1, "logical_qubit": None},
        ]
        disagreeing = copy.deepcopy(first)
        disagreeing["operands"] = [
            {"block": 0, "logical_qubit": 1},
            {"block": 0, "logical_qubit": 0},
            {"block": 1, "logical_qubit": 0},
            {"block": 1, "logical_qubit": 1},
        ]
        swap[2:] = [first, second, disagreeing]

    findings = mutate_and_validate(css_qecx_dict, mutate)

    assert triples(findings) == [
        ("GATE_GROUP_WILDCARD_TIE",
         "operations.logical_gates.swap[3]", "error"),
    ]


def test_gate_group_wildcard_tie_errors_when_the_outranking_group_disagrees_with_the_prior(
        css_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # The outranking group agrees with the later member of the pair but
        # pins block 1 in the opposite order to the earlier one, so it accepts
        # none of the calls that pair ties on.
        swap = d["operations"]["logical_gates"]["swap"]
        first = copy.deepcopy(swap[2])
        first["operands"] = [
            {"block": 0, "logical_qubit": None},
            {"block": 0, "logical_qubit": None},
            {"block": 1, "logical_qubit": 0},
            {"block": 1, "logical_qubit": 1},
        ]
        second = copy.deepcopy(first)
        second["operands"] = [
            {"block": 0, "logical_qubit": 0},
            {"block": 0, "logical_qubit": 1},
            {"block": 1, "logical_qubit": None},
            {"block": 1, "logical_qubit": None},
        ]
        outranking = copy.deepcopy(first)
        outranking["operands"] = [
            {"block": 0, "logical_qubit": 0},
            {"block": 0, "logical_qubit": 1},
            {"block": 1, "logical_qubit": 1},
            {"block": 1, "logical_qubit": 0},
        ]
        swap[2:] = [first, second, outranking]

    findings = mutate_and_validate(css_qecx_dict, mutate)

    assert triples(findings) == [
        ("GATE_GROUP_WILDCARD_TIE",
         "operations.logical_gates.swap[3]", "error"),
    ]


def test_gate_group_wildcard_tie_errors_when_only_a_later_prior_is_unresolved(
        css_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # The third group ties with both earlier ones. The outranking group
        # rescues only the first pair, so the severity is decided by the second,
        # which no declared group can rank above.
        swap = d["operations"]["logical_gates"]["swap"]
        first = copy.deepcopy(swap[2])
        first["operands"] = [
            {"block": 0, "logical_qubit": 0},
            {"block": 0, "logical_qubit": 1},
            {"block": 1, "logical_qubit": None},
            {"block": 1, "logical_qubit": None},
        ]
        second = copy.deepcopy(first)
        second["operands"] = [
            {"block": 0, "logical_qubit": 1},
            {"block": 0, "logical_qubit": 0},
            {"block": 1, "logical_qubit": None},
            {"block": 1, "logical_qubit": None},
        ]
        third = copy.deepcopy(first)
        third["operands"] = [
            {"block": 0, "logical_qubit": None},
            {"block": 0, "logical_qubit": None},
            {"block": 1, "logical_qubit": 0},
            {"block": 1, "logical_qubit": 1},
        ]
        outranking = copy.deepcopy(first)
        outranking["operands"] = [
            {"block": 0, "logical_qubit": 0},
            {"block": 0, "logical_qubit": 1},
            {"block": 1, "logical_qubit": 0},
            {"block": 1, "logical_qubit": 1},
        ]
        swap[2:] = [first, second, third, outranking]

    findings = mutate_and_validate(css_qecx_dict, mutate)

    assert triples(findings) == [
        ("GATE_GROUP_WILDCARD_TIE",
         "operations.logical_gates.swap[4]", "error"),
    ]


def test_gate_group_wildcard_tie_absent_for_groups_no_call_can_match(
        css_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # Two groups that would tie by every structural condition, each pinning
        # one logical qubit twice on a single block. A call's operands on one
        # block are distinct logical qubits, so neither group matches any call
        # and the tie between them is unreachable.
        swap = d["operations"]["logical_gates"]["swap"]
        group = copy.deepcopy(swap[2])
        group["operands"] = [
            {"block": 0, "logical_qubit": 0},
            {"block": 0, "logical_qubit": 0},
            {"block": 1, "logical_qubit": None},
            {"block": 1, "logical_qubit": None},
        ]
        other = copy.deepcopy(group)
        other["operands"] = [
            {"block": 0, "logical_qubit": None},
            {"block": 0, "logical_qubit": None},
            {"block": 1, "logical_qubit": 0},
            {"block": 1, "logical_qubit": 0},
        ]
        swap[2:] = [group, other]

    findings = mutate_and_validate(css_qecx_dict, mutate)

    assert not any(
        f.rule_id == "GATE_GROUP_WILDCARD_TIE" for f in findings
    )


def test_gate_group_wildcard_tie_absent_for_distinct_specificity(
        steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # One group pins both positions, the other only the second. Every call
        # both accept ranks the two-position group strictly higher, so the
        # most-specific-wins ranking resolves them. The wildcard-bearing group
        # is declared second, so the pair is compared on its pinned counts.
        cx = d["operations"]["logical_gates"]["cx"]
        cx[0]["operands"][1]["logical_qubit"] = 0
        pinned = copy.deepcopy(cx[0])
        pinned["operands"][0]["logical_qubit"] = 0
        cx.insert(0, pinned)

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert not any(
        f.rule_id == "GATE_GROUP_WILDCARD_TIE" for f in findings
    )


def test_gate_group_wildcard_tie_absent_for_distinct_block_partitions(
        css_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # Equal operand and pinned counts, but the blocks fall in a different
        # order, so no one call matches both structure patterns and the pair
        # never ranks against each other.
        swap = d["operations"]["logical_gates"]["swap"]
        group = copy.deepcopy(swap[2])
        group["operands"] = [
            {"block": 0, "logical_qubit": None},
            {"block": 0, "logical_qubit": None},
            {"block": 1, "logical_qubit": 0},
        ]
        other = copy.deepcopy(group)
        other["operands"] = [
            {"block": 0, "logical_qubit": None},
            {"block": 1, "logical_qubit": 0},
            {"block": 0, "logical_qubit": None},
        ]
        swap[2:] = [group, other]

    findings = mutate_and_validate(css_qecx_dict, mutate)

    assert not any(
        f.rule_id == "GATE_GROUP_WILDCARD_TIE" for f in findings
    )


def test_gate_group_wildcard_tie_absent_when_pinned_positions_disagree(
        css_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # Two groups pinning the same position to different logical qubits: no
        # call is accepted by both, so no call ties them. Placing a wildcard
        # beside a pinned position takes two blocks at k=2, since a wildcard
        # covers its block's full logical-qubit set.
        swap = d["operations"]["logical_gates"]["swap"]
        group = copy.deepcopy(swap[2])
        group["operands"] = [
            {"block": 0, "logical_qubit": None},
            {"block": 0, "logical_qubit": None},
            {"block": 1, "logical_qubit": 0},
        ]
        other = copy.deepcopy(group)
        other["operands"][2]["logical_qubit"] = 1
        swap[2:] = [group, other]

    findings = mutate_and_validate(css_qecx_dict, mutate)

    assert not any(
        f.rule_id == "GATE_GROUP_WILDCARD_TIE" for f in findings
    )


def test_gate_group_wildcard_shadowed(steane_qecx_dict: dict) -> None:
    """At k=1 a wildcard group beside a more-pinned concrete sibling is unreachable."""
    def mutate(d: dict) -> None:
        # Steane has code.k=1, so the single logical qubit is 0. The base h
        # group wildcards its one operand; a sibling pinning that operand to 0
        # always outranks it, so the wildcard group is selected by no call.
        h = d["operations"]["logical_gates"]["h"]
        concrete = copy.deepcopy(h[0])
        concrete["operands"][0]["logical_qubit"] = 0
        h.append(concrete)

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("GATE_GROUP_WILDCARD_SHADOWED",
         "operations.logical_gates.h[0]", "warning"),
    ]


def test_gate_group_wildcard_shadowed_partial_pin(steane_qecx_dict: dict) -> None:
    """A partially-pinned wildcard group is shadowed too, not only a fully-wildcard one."""
    def mutate(d: dict) -> None:
        # Steane has code.k=1. A cx group pinning block 0 but wildcarding block 1
        # (pinned=1 of 2) is outranked by a sibling that also pins block 1, so
        # the partially-pinned group is unreachable. Locks the pinned<len
        # predicate against a regression to pinned==0.
        cx = d["operations"]["logical_gates"]["cx"]
        cx[0]["operands"][0]["logical_qubit"] = 0
        cx[0]["operands"][1]["logical_qubit"] = None
        concrete = copy.deepcopy(cx[0])
        concrete["operands"][1]["logical_qubit"] = 0
        cx.append(concrete)

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("GATE_GROUP_WILDCARD_SHADOWED",
         "operations.logical_gates.cx[0]", "warning"),
    ]


def test_gate_group_wildcard_shadowed_absent_without_a_pinning_sibling(
        steane_qecx_dict: dict) -> None:
    """A lone operand group at k=1 has no sibling to outrank it, so nothing is shadowed."""
    def mutate(d: dict) -> None:
        # Pin the single h group's operand, leaving one group under h. With no
        # sibling pinning more, the group is the most specific and reachable.
        d["operations"]["logical_gates"]["h"][0]["operands"][0][
            "logical_qubit"] = 0

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert not any(
        f.rule_id == "GATE_GROUP_WILDCARD_SHADOWED" for f in findings
    )


def test_gate_group_wildcard_shadowed_absent_above_one_logical_qubit(
        css_qecx_dict: dict) -> None:
    """The same wildcard-and-more-pinned shape draws no shadowed finding at k>1."""
    def mutate(d: dict) -> None:
        # css has code.k=2. An all-null block covers both logical qubits, while
        # the concrete sibling pins both; the wildcard ranges over calls the
        # sibling does not name, so neither shadows the other and the k=1-only
        # check stays silent.
        swap = d["operations"]["logical_gates"]["swap"]
        wildcard = copy.deepcopy(swap[2])
        wildcard["operands"] = [
            {"block": 0, "logical_qubit": None},
            {"block": 0, "logical_qubit": None},
        ]
        concrete = copy.deepcopy(swap[2])
        concrete["operands"] = [
            {"block": 0, "logical_qubit": 0},
            {"block": 0, "logical_qubit": 1},
        ]
        swap[:] = [wildcard, concrete]

    findings = mutate_and_validate(css_qecx_dict, mutate)

    assert not any(
        f.rule_id == "GATE_GROUP_WILDCARD_SHADOWED" for f in findings
    )


def test_gate_id_adapter_implicit(steane_qecx_dict: dict) -> None:
    """A logical_gates entry keyed "id" draws one adapter-implicit warning."""
    def mutate(d: dict) -> None:
        # The adapter supplies identity itself and never reads a declared "id"
        # gate. Re-key a copy of the well-formed single-qubit h group under
        # "id" so it is otherwise structurally clean and only the warning fires.
        lg = d["operations"]["logical_gates"]
        lg["id"] = copy.deepcopy(lg["h"])

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("GATE_ID_ADAPTER_IMPLICIT",
         "operations.logical_gates.id", "warning"),
    ]


def test_gate_id_adapter_implicit_absent_for_non_id_gate(
        steane_qecx_dict: dict) -> None:
    """A non-"id" gate name draws no adapter-implicit finding, so the check is name-scoped."""
    # The clean base carries h, s, and cx logical gates; none is keyed "id".
    findings = validate_qecx(steane_qecx_dict)

    assert not any(
        f.rule_id == "GATE_ID_ADAPTER_IMPLICIT" for f in findings
    )


def test_operand_duplicate_pin(steane_qecx_dict: dict) -> None:
    """A group pinning the same (block, logical_qubit) twice matches no call and is rejected."""
    def mutate(d: dict) -> None:
        # Two operands on block 0 both name logical qubit 0; a call's operands
        # on one block are distinct logical qubits, so no call selects the group.
        d["operations"]["logical_gates"]["h"][0]["operands"] = [
            {"block": 0, "logical_qubit": 0},
            {"block": 0, "logical_qubit": 0},
        ]

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("OPERAND_DUPLICATE_PIN",
         "operations.logical_gates.h[0]", "error"),
    ]


def test_operand_duplicate_pin_absent_for_distinct_pins(
        steane_qecx_dict: dict) -> None:
    """Operands naming one logical qubit on two different blocks are distinct pins and draw no finding."""
    def mutate(d: dict) -> None:
        # The same logical-qubit index on two different blocks is not a repeated
        # pin: each (block, logical_qubit) pair is distinct.
        d["operations"]["logical_gates"]["cx"][0]["operands"] = [
            {"block": 0, "logical_qubit": 0, "role": "control"},
            {"block": 1, "logical_qubit": 0, "role": "target"},
        ]

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert not any(
        f.rule_id == "OPERAND_DUPLICATE_PIN" for f in findings
    )


def test_gate_logical_qubit_range(
        steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # Steane has code.k=1, so any logical_qubit >= 1 is out of range.
        d["operations"]["logical_gates"]["h"][0]["operands"][0][
            "logical_qubit"] = 2

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("GATE_LOGICAL_QUBIT_RANGE",
         "operations.logical_gates.h[0].operands[0].logical_qubit",
         "error"),
    ]


# Operand wildcard soundness


def test_operand_wildcard_unsound_mixed_null_concrete(
        css_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # Mixed null + concrete on the same k=2 block: position 0 concrete,
        # position 1 wildcard. Distinct signature from every other swap
        # group, so the only new finding is the wildcard-soundness one.
        d["operations"]["logical_gates"]["swap"][2]["operands"] = [
            {"block": 0, "logical_qubit": 0},
            {"block": 0, "logical_qubit": None},
        ]

    findings = mutate_and_validate(css_qecx_dict, mutate)

    assert triples(findings) == [
        ("OPERAND_WILDCARD_UNSOUND",
         "operations.logical_gates.swap[2]", "error"),
    ]


def test_operand_wildcard_unsound_all_null_wrong_count(
        css_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # A single all-null operand on a k=2 block: count 1 != code.k = 2, so
        # the wildcard does not cover the block's full logical-qubit set.
        d["operations"]["logical_gates"]["swap"][2]["operands"] = [
            {"block": 0, "logical_qubit": None},
        ]

    findings = mutate_and_validate(css_qecx_dict, mutate)

    assert triples(findings) == [
        ("OPERAND_WILDCARD_UNSOUND",
         "operations.logical_gates.swap[2]", "error"),
    ]


def test_operand_wildcard_sound_full_block_null_coverage(
        css_qecx_dict: dict) -> None:
    # Negative control: css.qecx's swap[2] is already two nulls on a k=2 block
    # (count 2 == code.k), a sound full-block coverage. It must stay clean.
    findings = mutate_and_validate(css_qecx_dict, lambda d: None)

    assert not any(f.rule_id == "OPERAND_WILDCARD_UNSOUND" for f in findings)


def test_operand_wildcard_sound_single_null_at_k1(
        steane_qecx_dict: dict) -> None:
    # steane's h gate already declares a single null operand at code.k = 1,
    # where count 1 == k is full-block coverage and a sound alias for logical
    # qubit 0; the rule must not fire on it.
    findings = mutate_and_validate(steane_qecx_dict, lambda d: None)

    assert not any(f.rule_id == "OPERAND_WILDCARD_UNSOUND" for f in findings)


def test_operand_wildcard_unhashable_block_reports_schema_only(
        css_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # One unhashable block among two nulls on a k=2 block: dropping only
        # the offending operand would leave a count-1 false unsoundness.
        d["operations"]["logical_gates"]["swap"][2]["operands"] = [
            {"block": 0, "logical_qubit": None},
            {"block": [0], "logical_qubit": None},
        ]

    findings = mutate_and_validate(css_qecx_dict, mutate)

    assert triples(findings) == [
        ("JSON_SCHEMA", "operations.logical_gates.swap.2.operands.1.block",
         "error"),
    ]


def test_operand_wildcard_non_dict_operand_reports_schema_only(
        css_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # One non-dict operand among a null on a k=2 block: dropping only the
        # offending entry would leave a count-1 false unsoundness.
        d["operations"]["logical_gates"]["swap"][2]["operands"] = [
            {"block": 0, "logical_qubit": None},
            "not-an-operand",
        ]

    findings = mutate_and_validate(css_qecx_dict, mutate)

    assert triples(findings) == [
        ("JSON_SCHEMA", "operations.logical_gates.swap.2.operands.1", "error"),
    ]


# QASM


def test_qasm_parsability(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        d["operations"]["state_preparation"]["0"]["variants"]["non_ft"][
            "qasm"] = "@@@ not valid qasm @@@;"

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("QASM_PARSABILITY",
         "operations.state_preparation.0.variants.non_ft.qasm", "error"),
    ]


def test_qasm_register_size(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # qasm declares qubit[8] q_data while the variant inherits
        # data_qreg of size 7.
        v = d["operations"]["state_preparation"]["0"]["variants"]["non_ft"]
        v["qasm"] = v["qasm"].replace("qubit[7] q_data", "qubit[8] q_data")

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("QASM_REGISTER_SIZE",
         "operations.state_preparation.0.variants.non_ft.qasm", "error"),
    ]


def test_qasm_boundary_barrier_leading(
        steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # Insert a barrier as the first non-declaration statement.
        sp = d["operations"]["state_preparation"]["0"]["variants"]["non_ft"]
        sp["qasm"] = sp["qasm"].replace(
            "qubit[7] q_data;\n",
            "qubit[7] q_data;\nbarrier q_data;\n",
            1,
        )

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("QASM_BOUNDARY_BARRIER",
         "operations.state_preparation.0.variants.non_ft.qasm", "error"),
    ]


def test_qasm_boundary_barrier_trailing(
        steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # Append a barrier as the last statement.
        dm = d["operations"]["data_measurement"]["Z"]["variants"][
            "direct"]
        dm["qasm"] = dm["qasm"] + "\nbarrier q_data;"

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("QASM_BOUNDARY_BARRIER",
         "operations.data_measurement.Z.variants.direct.qasm",
         "error"),
    ]


def _append_statement(variant: dict, statement: str) -> None:
    """Add a one-bit scratch register to ``variant``'s declarations and append ``statement`` to its fragment."""
    variant.setdefault("cregs", {})["c_flag"] = {"scope": "scratch", "size": 1}
    variant["qasm"] = variant["qasm"].replace(
        "qubit[7] q_data;", "qubit[7] q_data;\nbit[1] c_flag;", 1
    ) + f"\n{statement}"


def test_qasm_boundary_barrier_inside_a_trailing_branch_body(
        steane_qecx_dict: dict) -> None:
    """A barrier closing the else branch of a trailing if-else ends the fragment, so the rule reports one error."""
    def mutate(d: dict) -> None:
        v = d["operations"]["state_preparation"]["0"]["variants"]["non_ft"]
        _append_statement(v, (
            "if (c_flag[0] == true) {\n"
            "  x q_data[0];\n"
            "} else {\n"
            "  z q_data[0];\n"
            "  barrier q_data;\n"
            "}"
        ))

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("QASM_BOUNDARY_BARRIER",
         "operations.state_preparation.0.variants.non_ft.qasm", "error"),
    ]


def test_qasm_boundary_barrier_text_scan_without_the_importer(
        steane_qecx_dict: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    """With the importer absent, the text-scan fallback still reports a barrier appended to a flat fragment."""
    monkeypatch.setattr(validator_module, "_HAS_QASM3", False)

    def mutate(d: dict) -> None:
        dm = d["operations"]["data_measurement"]["Z"]["variants"]["direct"]
        dm["qasm"] = dm["qasm"] + "\nbarrier q_data;"

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    # Every fragment also carries the profile rule's unevaluated warning.
    assert [t for t in triples(findings) if t[0] == "QASM_BOUNDARY_BARRIER"] == [
        ("QASM_BOUNDARY_BARRIER",
         "operations.data_measurement.Z.variants.direct.qasm", "error"),
    ]


def test_qasm_register_name_undeclared(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # qasm declares q_extra while variant.qregs does not.
        v = d["operations"]["state_preparation"]["0"]["variants"]["non_ft"]
        v["qasm"] = v["qasm"].replace(
            "qubit[7] q_data;",
            "qubit[7] q_data;\nqubit[1] q_extra;",
            1,
        )

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("QASM_REGISTER_NAME_UNDECLARED",
         "operations.state_preparation.0.variants.non_ft.qasm", "error"),
    ]


def test_qasm_register_name_unused(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # variant.qregs declares q_orphan while the qasm body does not.
        v = d["operations"]["state_preparation"]["0"]["variants"]["non_ft"]
        v["qregs"]["q_orphan"] = {"scope": "scratch", "size": 2}

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("QASM_REGISTER_NAME_UNUSED",
         "operations.state_preparation.0.variants.non_ft.qasm", "error"),
    ]


def test_qasm_register_name_leading_underscore_matches(
        steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # qasm3 escapes a leading-underscore register name to esc__data.
        v = d["operations"]["state_preparation"]["0"]["variants"]["non_ft"]
        v["qregs"]["_data"] = {"scope": "scratch", "size": 1}
        v["qasm"] = v["qasm"].replace(
            "qubit[7] q_data;",
            "qubit[7] q_data;\nqubit[1] _data;",
            1,
        )
        v["qasm"] = v["qasm"].rstrip() + "\nh _data[0];"

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    rule_ids = {f.rule_id for f in findings}
    assert "QASM_REGISTER_NAME_UNDECLARED" not in rule_ids
    assert "QASM_REGISTER_NAME_UNUSED" not in rule_ids


def test_qasm_register_size_escaped_name(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # qasm3 escapes _data to esc__data.
        v = d["operations"]["state_preparation"]["0"]["variants"]["non_ft"]
        v["qregs"]["_data"] = {"scope": "scratch", "size": 1}
        v["qasm"] = v["qasm"].replace(
            "qubit[7] q_data;",
            "qubit[7] q_data;\nqubit[2] _data;",
            1,
        )
        v["qasm"] = v["qasm"].rstrip() + "\nreset _data[0];"

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("QASM_REGISTER_SIZE",
         "operations.state_preparation.0.variants.non_ft.qasm", "error"),
    ]


def test_qasm_loose_bit(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # A bare `qubit q;` is a loose qubit in no register; it is not a
        # register, so it must not co-fire the name-set checks.
        v = d["operations"]["state_preparation"]["0"]["variants"]["non_ft"]
        v["qasm"] = v["qasm"].replace(
            "qubit[7] q_data;",
            "qubit[7] q_data;\nqubit q;",
            1,
        )

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("QASM_LOOSE_BIT",
         "operations.state_preparation.0.variants.non_ft.qasm", "error"),
    ]


def test_qasm_loose_clbit(steane_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # A bare `bit c;` is a loose clbit in no register; exercises the
        # clbit branch of the rule without co-firing the name-set checks.
        v = d["operations"]["state_preparation"]["0"]["variants"]["non_ft"]
        v["qasm"] = v["qasm"].replace(
            "qubit[7] q_data;",
            "qubit[7] q_data;\nbit c;",
            1,
        )

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("QASM_LOOSE_BIT",
         "operations.state_preparation.0.variants.non_ft.qasm", "error"),
    ]


def _qasm_fragment_count(node: object) -> int:
    """Return how many ``qasm`` fragments a parsed document carries, at any depth."""
    if isinstance(node, dict):
        return sum(
            1 if key == "qasm" and isinstance(value, str) else _qasm_fragment_count(value)
            for key, value in node.items()
        )
    if isinstance(node, list):
        return sum(_qasm_fragment_count(item) for item in node)
    return 0


@pytest.mark.parametrize("variant_path, loops, loop_count", [
    pytest.param(
        ("state_preparation", "0", "variants", "non_ft"),
        "c_flag[0] = measure q_data[0];\n"
        "while (c_flag[0]) { x q_data[0]; c_flag[0] = measure q_data[0]; }\n"
        "c_flag[0] = measure q_data[1];\n"
        "while (c_flag[0]) { x q_data[1]; c_flag[0] = measure q_data[1]; }",
        2,
        id="two_while_loops_in_a_preparation_fragment",
    ),
    pytest.param(
        ("syndrome_measurement", "variants", "non_ft"),
        "for uint i in [0:1] { id q_data[0]; }",
        1,
        id="for_loop_in_a_syndrome_fragment",
    ),
])
def test_qasm_condition_profile_reports_each_loop(
        steane_qecx_dict: dict, variant_path: tuple[str, ...], loops: str, loop_count: int) -> None:
    """Each loop appended to a fragment reports one profile error on that fragment and nothing else."""
    def mutate(d: dict) -> None:
        variant = d["operations"]
        for key in variant_path:
            variant = variant[key]
        _append_statement(variant, loops)

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    fragment_path = ".".join(("operations", *variant_path, "qasm"))
    assert triples(findings) == [("QASM_CONDITION_PROFILE", fragment_path, "error")] * loop_count


@pytest.mark.parametrize("statement", [
    pytest.param(
        "switch (c_flag) { case 1 { x q_data[0]; } default { } }", id="switch"),
    pytest.param("if (c_flag != 3) { x q_data[0]; }", id="register_inequality"),
    pytest.param(
        "if (c_flag[0] && c_flag[1]) { x q_data[0]; }", id="compound_condition"),
])
def test_qasm_form_outside_the_grammar_reports_parsability_only(
        steane_qecx_dict: dict, statement: str) -> None:
    """An out-of-profile form the importer cannot parse surfaces under parsability, the profile rule staying silent."""
    def mutate(d: dict) -> None:
        v = d["operations"]["state_preparation"]["0"]["variants"]["non_ft"]
        v["cregs"] = {"c_flag": {"scope": "scratch", "size": 2}}
        v["qasm"] = v["qasm"].replace(
            "qubit[7] q_data;", "qubit[7] q_data;\nbit[2] c_flag;", 1
        ) + f"\n{statement}"

    findings = mutate_and_validate(steane_qecx_dict, mutate)

    assert triples(findings) == [
        ("QASM_PARSABILITY",
         "operations.state_preparation.0.variants.non_ft.qasm", "error"),
    ]


def test_qasm_condition_profile_undecided_without_the_importer(
        steane_qecx_dict: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    """With the importer absent, every fragment carries one warning saying the profile went unchecked."""
    monkeypatch.setattr(validator_module, "_HAS_QASM3", False)

    findings = validate_qecx(steane_qecx_dict)

    assert {f.rule_id for f in findings} == {"QASM_CONDITION_PROFILE"}
    assert {f.severity for f in findings} == {"warning"}
    assert len(findings) == _qasm_fragment_count(steane_qecx_dict)


# Helper reset mutations of the readouts fixture's logical measurement Z[0]:
# (variant name, text replacements applied in order, quantum register
# entries updated). In encoded_helper a_result[0] is first touched by its
# reset, preceded by barriers over a_result, and then inside three if
# bodies; in bare_ancilla_with_z_checks a_meas[0] and each a_check qubit are
# first touched by their resets.
_HELPER_RESET_VIOLATIONS = {
    "reset_deleted": ("bare_ancilla_with_z_checks", [("reset a_meas[0];\n", "")], {}),
    "reset_deleted_first_touch_inside_if": ("encoded_helper", [("reset a_result[0];\n", "")], {}),
    "reset_moved_into_if": (
        "encoded_helper",
        [("reset a_result[0];\n", ""), ("if (c_check[4]) {\n", "if (c_check[4]) {\n  reset a_result[0];\n")], {}),
    "output_scoped_register": (
        "bare_ancilla_with_z_checks", [("reset a_meas[0];\n", "")], {"a_meas": {"scope": "output"}}),
    "two_qubits_of_one_register": (
        "bare_ancilla_with_z_checks", [("reset a_check[0];\n", ""), ("reset a_check[1];\n", "")], {}),
    "escaped_register_name": (
        "bare_ancilla_with_z_checks",
        [("qubit[3] a_check;", "qubit[3] a_check;\nqubit[1] _aux;"),
         ("c_z_checks[2] = measure a_check[2];", "c_z_checks[2] = measure a_check[2];\nh _aux[0];")],
        {"_aux": {"scope": "scratch", "size": 1}}),
}

# Helper reset mutations giving no finding: (kind, key, then as above). The
# if statement reads c_check[0], measured before it, and spans a_result
# through its barrier alone; the widened a_result gains a second qubit that
# only barriers name; sequential's a_syndrome is a block-scoped register
# inherited from the template.
_HELPER_RESET_ACCEPTED = {
    "barrier_inside_if_before_reset": (
        "logical_measurement", "Z", "encoded_helper",
        [("reset a_result[0];\n", "if (c_check[0]) {\n  barrier a_result;\n}\nreset a_result[0];\n")], {}),
    "untouched_qubit": (
        "logical_measurement", "Z", "encoded_helper", [("qubit[1] a_result;", "qubit[2] a_result;")],
        {"a_result": {"size": 2}}),
    "persistent_register_unreset": (
        "syndrome_measurement", None, "sequential", [("reset a_syndrome[0];\n", "")], {}),
}


@pytest.mark.parametrize("case", list(_HELPER_RESET_VIOLATIONS), ids=list(_HELPER_RESET_VIOLATIONS))
def test_qasm_helper_reset_violation(readouts_qecx_dict: dict, case: str) -> None:
    """A scratch or output quantum register whose touched qubit is not first touched by a top-level reset gives one finding.

    A first touch by a gate, by a gate inside an ``if`` body, or by a
    ``reset`` inside an ``if`` body is no reset. The output-scoped case is
    covered as the scratch ones are; two unreset qubits of one register give
    one finding; a register whose leading underscore the QASM importer
    escapes is matched to its declaration. A check covering scratch
    registers only gives no finding for the output case; one counting a
    ``reset`` anywhere gives none for the moved reset; one reporting per
    qubit gives two findings for the two-qubit case; one matching the
    importer's register names to the declarations unescaped gives none for
    the escaped case.
    """
    variant_name, replacements, qreg_updates = _HELPER_RESET_VIOLATIONS[case]

    def mutate(d: dict) -> None:
        _mutate_fragment(readouts_variant(d, "logical_measurement", "Z", variant_name), replacements, qreg_updates)

    findings = mutate_and_validate(readouts_qecx_dict, mutate)

    path = f"operations.logical_measurement.Z[0].variants.{variant_name}.qasm"
    assert triples(findings) == [("QASM_HELPER_RESET", path, "error")]


@pytest.mark.parametrize("case", list(_HELPER_RESET_ACCEPTED), ids=list(_HELPER_RESET_ACCEPTED))
def test_qasm_helper_reset_accepted(readouts_qecx_dict: dict, case: str) -> None:
    """A barrier inside an ``if`` before the reset, an untouched helper qubit, and an unreset persistent register give no finding.

    A check counting a barrier as a touch, or an ``if`` statement as a
    touch of every qubit its body names, flags the first case; one
    requiring every qubit of a helper to be reset flags the widened
    register; one covering inherited registers flags the syndrome round.
    """
    kind, key, variant_name, replacements, qreg_updates = _HELPER_RESET_ACCEPTED[case]

    def mutate(d: dict) -> None:
        _mutate_fragment(readouts_variant(d, kind, key, variant_name), replacements, qreg_updates)

    assert triples(mutate_and_validate(readouts_qecx_dict, mutate)) == []


# Layout


def test_layout_cc_edge_vertex_range(
        color_code_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # Cite vertex 99 >= num_vertices in the first edge.
        d["qubit_layout"]["cell_complex"]["edges"][0] = [99, 1]

    findings = mutate_and_validate(color_code_qecx_dict, mutate)

    assert triples(findings) == [
        ("LAYOUT_CC_EDGE_VERTEX_RANGE",
         "qubit_layout.cell_complex.edges[0]", "error"),
    ]


def test_layout_cc_face_vertex_range(
        color_code_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        d["qubit_layout"]["cell_complex"]["faces"][0]["vertices"][0] = 99

    findings = mutate_and_validate(color_code_qecx_dict, mutate)

    assert triples(findings) == [
        ("LAYOUT_CC_FACE_VERTEX_RANGE",
         "qubit_layout.cell_complex.faces[0].vertices", "error"),
    ]


def test_layout_embed_requires_cc(
        color_code_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # Drop both cell_complex and qubit_placement; keeping the syndrome
        # placement (cell='face') without faces would also trip
        # LAYOUT_PLACEMENT_FACE_REQUIRED.
        del d["qubit_layout"]["cell_complex"]
        del d["qubit_layout"]["qubit_placement"]
        # decoder_config refs this layout path; drop it to isolate the layout rule.
        del d["decoder_config"]

    findings = mutate_and_validate(color_code_qecx_dict, mutate)

    assert triples(findings) == [
        ("LAYOUT_EMBED_REQUIRES_CC", "qubit_layout.embedding", "error"),
    ]


def test_layout_embed_coord_count(
        color_code_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # One fewer entry than num_vertices.
        d["qubit_layout"]["embedding"]["vertex_coordinates"].pop()

    findings = mutate_and_validate(color_code_qecx_dict, mutate)

    assert triples(findings) == [
        ("LAYOUT_EMBED_COORD_COUNT",
         "qubit_layout.embedding.vertex_coordinates", "error"),
    ]


def test_layout_embed_tuple_len(
        color_code_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # Append a third component to vertex 0; embedding.dimension = 2.
        d["qubit_layout"]["embedding"]["vertex_coordinates"][0].append(99)

    findings = mutate_and_validate(color_code_qecx_dict, mutate)

    assert triples(findings) == [
        ("LAYOUT_EMBED_TUPLE_LEN",
         "qubit_layout.embedding.vertex_coordinates[0]", "error"),
    ]


def test_layout_placement_required(
        color_code_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        del d["qubit_layout"]["qubit_placement"]

    findings = mutate_and_validate(color_code_qecx_dict, mutate)

    # A bare complex is acceptable on its own, so the finding is a lint: the
    # exhaustive list holds nothing at error severity, leaving the file loadable.
    assert triples(findings) == [
        ("LAYOUT_PLACEMENT_REQUIRED", "qubit_layout", "warning"),
    ]


def test_layout_placement_required_fires_on_empty_placement(
        color_code_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # An empty mapping places no qubit, so it leaves the complex as
        # unplaced as an absent qubit_placement does.
        d["qubit_layout"]["qubit_placement"] = {}

    findings = mutate_and_validate(color_code_qecx_dict, mutate)

    assert triples(findings) == [
        ("LAYOUT_PLACEMENT_REQUIRED", "qubit_layout", "warning"),
    ]


def test_layout_placement_reg_name(
        color_code_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        d["qubit_layout"]["qubit_placement"]["no_such_reg"] = {
            "cell": "vertex", "mapping": [0]}

    findings = mutate_and_validate(color_code_qecx_dict, mutate)

    assert triples(findings) == [
        ("LAYOUT_PLACEMENT_REG_NAME",
         "qubit_layout.qubit_placement.no_such_reg", "error"),
    ]


def test_layout_placement_mapping_len(
        color_code_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # data_qreg has size 17; truncate the mapping to length 2.
        d["qubit_layout"]["qubit_placement"]["data_qreg"]["mapping"] = [0, 1]

    findings = mutate_and_validate(color_code_qecx_dict, mutate)

    assert triples(findings) == [
        ("LAYOUT_PLACEMENT_MAPPING_LEN",
         "qubit_layout.qubit_placement.data_qreg.mapping", "error"),
    ]


def test_layout_placement_vertex_range(
        color_code_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # Set one vertex index out of num_vertices range.
        d["qubit_layout"]["qubit_placement"]["data_qreg"]["mapping"][0] = 99

    findings = mutate_and_validate(color_code_qecx_dict, mutate)

    assert triples(findings) == [
        ("LAYOUT_PLACEMENT_VERTEX_RANGE",
         "qubit_layout.qubit_placement.data_qreg.mapping", "error"),
    ]


def test_layout_placement_edge_range(
        color_code_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # Re-purpose the syndrome placement (already a known register) onto
        # edge cells with one out-of-range mapping value. Adding a fresh
        # placement keyed on a new name would also trip
        # LAYOUT_PLACEMENT_REG_NAME.
        syn = d["qubit_layout"]["qubit_placement"]["syndrome"]
        syn["cell"] = "edge"
        syn["mapping"][0] = 999

    findings = mutate_and_validate(color_code_qecx_dict, mutate)

    assert triples(findings) == [
        ("LAYOUT_PLACEMENT_EDGE_RANGE",
         "qubit_layout.qubit_placement.syndrome.mapping", "error"),
    ]


def test_layout_placement_face_required(
        color_code_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # Empty the faces list while the syndrome placement still uses
        # cell='face'.
        d["qubit_layout"]["cell_complex"]["faces"] = []
        # decoder_config refs this layout path; drop it to isolate the layout rule.
        del d["decoder_config"]

    findings = mutate_and_validate(color_code_qecx_dict, mutate)

    assert triples(findings) == [
        ("LAYOUT_PLACEMENT_FACE_REQUIRED",
         "qubit_layout.qubit_placement.syndrome", "error"),
    ]


def test_layout_placement_edge_required(
        color_code_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # Re-purpose the syndrome placement onto edge cells, then empty the
        # edges list so the placement targets a cell kind the complex omits.
        d["qubit_layout"]["qubit_placement"]["syndrome"]["cell"] = "edge"
        d["qubit_layout"]["cell_complex"]["edges"] = []
        # decoder_config refs this layout path; drop it to isolate the layout rule.
        del d["decoder_config"]

    findings = mutate_and_validate(color_code_qecx_dict, mutate)

    assert triples(findings) == [
        ("LAYOUT_PLACEMENT_EDGE_REQUIRED",
         "qubit_layout.qubit_placement.syndrome", "error"),
    ]


def test_layout_placement_face_range(
        color_code_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        d["qubit_layout"]["qubit_placement"]["syndrome"]["mapping"][0] = 999

    findings = mutate_and_validate(color_code_qecx_dict, mutate)

    assert triples(findings) == [
        ("LAYOUT_PLACEMENT_FACE_RANGE",
         "qubit_layout.qubit_placement.syndrome.mapping", "error"),
    ]


def test_layout_placement_coord_dim(
        color_code_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # 16 valid 2D coords + one bad 3D coord at index 0; the schema's
        # constraint on coordinate-tuple length co-fires alongside the
        # targeted rule (same pattern as STATE_KEY_VALUE / DEST_BASIS_KEY).
        d["qubit_layout"]["qubit_placement"]["data_qreg"][
            "coordinates"] = [[1, 2, 3]] + [[0, 0]] * 16

    findings = mutate_and_validate(color_code_qecx_dict, mutate)

    assert triples(findings) == [
        ("JSON_SCHEMA",
         "qubit_layout.qubit_placement.data_qreg", "error"),
        ("LAYOUT_PLACEMENT_COORD_DIM",
         "qubit_layout.qubit_placement.data_qreg.coordinates[0]", "error"),
    ]


def test_layout_placement_cell_requires_cc(
        subsystem_css_qecx_dict: dict) -> None:
    # A cell placement without a cell_complex is rejected; the coordinate
    # placement is exempt. Removing the cell_complex cascades other layout
    # findings, so assert the target rule and path by presence.
    def mutate(d: dict) -> None:
        # data_qreg/synd/flagq stay cell-placed once cell_complex is gone;
        # corner is placed by coordinates and is exempt.
        del d["qubit_layout"]["cell_complex"]

    findings = mutate_and_validate(subsystem_css_qecx_dict, mutate)

    assert any(
        f.rule_id == "LAYOUT_PLACEMENT_CELL_REQUIRES_CC"
        and f.path == "qubit_layout.qubit_placement.data_qreg"
        and f.severity == "error"
        for f in findings
    )
    # The coordinate placement is exempt.
    assert not any(
        f.rule_id == "LAYOUT_PLACEMENT_CELL_REQUIRES_CC"
        and f.path == "qubit_layout.qubit_placement.corner"
        for f in findings
    )

    # Passing neighbour: cell placements with the cell_complex present are clean.
    base_findings = mutate_and_validate(subsystem_css_qecx_dict, lambda d: None)
    assert not any(
        f.rule_id == "LAYOUT_PLACEMENT_CELL_REQUIRES_CC" for f in base_findings
    )


def test_layout_placement_coord_count(
        subsystem_css_qecx_dict: dict) -> None:
    # A coordinate placement whose tuple count differs from the register size
    # is rejected; the size-matching placement is clean.
    def mutate(d: dict) -> None:
        # corner has size 1; give it two coordinate tuples.
        d["qubit_layout"]["qubit_placement"]["corner"]["coordinates"] = [
            [0.5, 0.5], [0.6, 0.6]]

    findings = mutate_and_validate(subsystem_css_qecx_dict, mutate)

    assert triples(findings) == [
        ("LAYOUT_PLACEMENT_COORD_COUNT",
         "qubit_layout.qubit_placement.corner.coordinates", "error"),
    ]

    # Passing neighbour: the unmutated size-matching placement is clean.
    base_findings = mutate_and_validate(subsystem_css_qecx_dict, lambda d: None)
    assert not any(
        f.rule_id == "LAYOUT_PLACEMENT_COORD_COUNT" for f in base_findings
    )


# Static fixtures: archives


def test_qecx_bad_archive() -> None:
    # Bytes start with the ZIP magic so the loader takes the .qecx branch,
    # but the archive itself is corrupt; zipfile raises BadZipFile, which
    # the validator surfaces as QECX_BAD_ARCHIVE on the synthetic <file> path.
    findings = validate_qecx_file(BROKEN_DIR / "QECX_BAD_ARCHIVE.qecx")

    assert triples(findings) == [("QECX_BAD_ARCHIVE", "<file>", "error")]


def test_qecx_manifest_missing() -> None:
    # Valid ZIP archive but no manifest.json entry; the validator distinguishes
    # this from QECX_BAD_ARCHIVE by reading the central directory successfully
    # before failing on the missing entry.
    findings = validate_qecx_file(BROKEN_DIR / "QECX_MANIFEST_MISSING.qecx")

    assert triples(findings) == [("QECX_MANIFEST_MISSING", "<file>", "error")]


def test_archive_completeness() -> None:
    # The archive is a Steane qecx with H_X outsourced to code/H_X.json,
    # and that file omitted. The targeted ref fails with no schema cascade
    # (every other top-level field stays valid).
    findings = validate_qecx_file(BROKEN_DIR / "ARCHIVE_COMPLETENESS.qecx")

    assert triples(findings) == [
        ("ARCHIVE_COMPLETENESS", "code.H_X", "error"),
    ]


def test_archive_ref_parse() -> None:
    # Same Steane qecx with H_X outsourced; here code/H_X.json exists but
    # contains malformed JSON. The targeted ref fails to parse.
    findings = validate_qecx_file(BROKEN_DIR / "ARCHIVE_REF_PARSE.qecx")

    assert triples(findings) == [
        ("ARCHIVE_REF_PARSE", "code.H_X", "error"),
    ]


# Multi-rule kitchen-sink


def test_multiple_violations_findings() -> None:
    # MULTIPLE_VIOLATIONS.qecx is a Steane-derived fixture with four
    # deliberate independent defects (one matrix, one logical operator,
    # one logical-gate operand, one QASM string). It pins the validator's
    # multi-defect emission contract and is the same fixture exercised by
    # the qecx CLI smoke test in test_main.py.
    findings = validate_qecx_file(BROKEN_DIR / "MULTIPLE_VIOLATIONS.qecx")

    assert triples(findings) == [
        ("CSS_ORTHOGONALITY", "code", "error"),
        ("LOGICAL_OP_LENGTH", "code.logical_operators.X[0]", "error"),
        ("QASM_PARSABILITY",
         "operations.state_preparation.0.variants.non_ft.qasm", "error"),
        ("GATE_LOGICAL_QUBIT_RANGE",
         "operations.logical_gates.h[0].operands[0].logical_qubit", "error"),
    ]


# Decoder config: step-1 (decoder-agnostic) rules

def _has_decoder_finding(
        findings: list[ValidationError],
        rule_id: str,
        severity: str = "error") -> bool:
    return any(
        f.rule_id == rule_id and f.severity == severity and f.path.startswith("decoder_config")
        for f in findings
    )


def _assert_only_decoder_error(
        findings: list[ValidationError],
        rule_id: str) -> None:
    # A single-defect probe fires exactly one error-severity decoder rule; the
    # target rule is present and no other decoder error co-fires (an impl that
    # over-fires a second rule would pass a presence-only check). The
    # DECODER_UNKNOWN_SLUG warning is separate and not in scope here.
    assert _has_decoder_finding(findings, rule_id)
    decoder_error_rules = {
        f.rule_id for f in findings
        if f.severity == "error" and f.path.startswith("decoder_config")
    }
    assert decoder_error_rules == {rule_id}


def test_decoder_tag_anchor(color_code_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # H_BOGUS is neither a css source (H_X/H_Z) nor the reserved
        # syndrome_measurement anchor.
        d["decoder_config"] = {"chromobius": {"color": {"H_BOGUS": [0] * 8}}}

    findings = mutate_and_validate(color_code_qecx_dict, mutate)

    _assert_only_decoder_error(findings, "DECODER_TAG_ANCHOR")


def test_decoder_source_length(color_code_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # The H_X source value resolves to length 3, but code.H_X has 8
        # syndrome operators.
        d["decoder_config"] = {"chromobius": {"color": {"H_X": [0, 0, 0]}}}

    findings = mutate_and_validate(color_code_qecx_dict, mutate)

    _assert_only_decoder_error(findings, "DECODER_SOURCE_LENGTH")


def test_decoder_syndrome_variant(color_code_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # bogus_variant is not a key in operations.syndrome_measurement.variants.
        d["decoder_config"] = {
            "chromobius": {
                "color": {
                    "syndrome_measurement": {
                        "bogus_variant": {"c_x_syndrome": [0] * 8}
                    }
                }
            }
        }

    findings = mutate_and_validate(color_code_qecx_dict, mutate)

    _assert_only_decoder_error(findings, "DECODER_SYNDROME_VARIANT")


def test_decoder_syndrome_creg(color_code_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # sequential is a real variant, but no_such_creg is not declared in it.
        d["decoder_config"] = {
            "chromobius": {
                "color": {
                    "syndrome_measurement": {
                        "sequential": {"no_such_creg": [0] * 8}
                    }
                }
            }
        }

    findings = mutate_and_validate(color_code_qecx_dict, mutate)

    _assert_only_decoder_error(findings, "DECODER_SYNDROME_CREG")


# Declared override registers of the readouts fixture's syndrome measurement
# that their variant does not list: (variant, register, syndrome_cregs entries
# kept). steane_ec declares c_x but lists no syndrome_cregs; sequential
# declares c_x_syndrome and here lists c_z_syndrome only.
_OVERRIDE_REGISTER_CASES = {
    "declared_on_transversal_only_variant": ("steane_ec", "c_x", None),
    "declared_but_unlisted": ("sequential", "c_x_syndrome", 1),
}


@pytest.mark.parametrize("case", list(_OVERRIDE_REGISTER_CASES), ids=list(_OVERRIDE_REGISTER_CASES))
def test_decoder_override_register_outside_syndrome_cregs(readouts_qecx_dict: dict, case: str) -> None:
    """An override naming a declared register its variant's ``syndrome_cregs`` does not list gives one finding.

    The value has one entry per register bit, so no length rule co-fires,
    and the register is declared, so ``DECODER_SYNDROME_CREG`` stays silent;
    whether the variant declares its checks through
    ``transversal_readout_cregs`` only or lists other registers,
    ``DECODER_SYNDROME_CREG_DECLARED`` is the one finding. A check reading
    only whether the variant has ``syndrome_cregs`` gives no finding for the
    second case; one reading only whether the register is declared gives
    none for either.
    """
    variant_name, register, kept = _OVERRIDE_REGISTER_CASES[case]

    def mutate(d: dict) -> None:
        variant = readouts_variant(d, "syndrome_measurement", None, variant_name)
        if kept is not None:
            variant["syndrome_cregs"] = variant["syndrome_cregs"][:kept]
        size = variant["cregs"][register]["size"]
        d["decoder_config"]["chromobius"]["color"]["syndrome_measurement"] = {variant_name: {register: [0] * size}}

    findings = mutate_and_validate(readouts_qecx_dict, mutate)

    path = f"decoder_config.chromobius.color.syndrome_measurement.{variant_name}.{register}"
    assert triples(findings) == [("DECODER_SYNDROME_CREG_DECLARED", path, "error")]


def test_decoder_syndrome_creg_length(color_code_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # The override for c_x_syndrome resolves to length 2, but the creg has
        # size 8. This is distinct from DECODER_SOURCE_LENGTH: the length rule
        # here is creg size, not source-operator count.
        d["decoder_config"] = {
            "chromobius": {
                "color": {
                    "syndrome_measurement": {
                        "sequential": {"c_x_syndrome": [0, 0]}
                    }
                }
            }
        }

    findings = mutate_and_validate(color_code_qecx_dict, mutate)

    _assert_only_decoder_error(findings, "DECODER_SYNDROME_CREG_LENGTH")


def test_decoder_ref(color_code_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # code.does_not_exist is not a dot-path into the document.
        d["decoder_config"] = {
            "chromobius": {"color": {"H_X": {"ref": "code.does_not_exist"}}}
        }

    findings = mutate_and_validate(color_code_qecx_dict, mutate)

    _assert_only_decoder_error(findings, "DECODER_REF")


def test_decoder_ref_out_of_anchor_section(color_code_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # The path exists, but its leading section is outside the anchor set.
        d["properties"]["h_x_values"] = [0] * 8
        d["decoder_config"] = {
            "chromobius": {"color": {"H_X": {"ref": "properties.h_x_values"}}}
        }

    findings = mutate_and_validate(color_code_qecx_dict, mutate)

    _assert_only_decoder_error(findings, "DECODER_REF")


# Paths into the color-code fixture that resolve to a value other than a list.
_NON_LIST_REFS = {"string": "code.code_type", "integer": "code.d", "object": "code.logical_operators"}

# Where a tag value sits: its key path under the chromobius color tag.
_TAG_VALUE_SITES = {
    "source_anchor": ("H_X",),
    "override": ("syndrome_measurement", "sequential", "c_x_syndrome"),
}


@pytest.mark.parametrize("site", list(_TAG_VALUE_SITES), ids=list(_TAG_VALUE_SITES))
@pytest.mark.parametrize("kind", list(_NON_LIST_REFS), ids=list(_NON_LIST_REFS))
def test_decoder_ref_whole_value_not_a_list(color_code_qecx_dict: dict, site: str, kind: str) -> None:
    """A whole-value tag reference resolving to a string, an integer or an object is a ``DECODER_REF`` finding.

    The path resolves, so only the requirement that a whole-value reference
    stand for a list is violated, on a source anchor and on an override alike.
    """
    keys = _TAG_VALUE_SITES[site]
    anchor_map: dict = {"ref": _NON_LIST_REFS[kind]}
    for key in reversed(keys):
        anchor_map = {key: anchor_map}

    def mutate(d: dict) -> None:
        d["decoder_config"] = {"chromobius": {"color": anchor_map}}

    findings = mutate_and_validate(color_code_qecx_dict, mutate)

    path = "decoder_config.chromobius.color." + ".".join(keys)
    assert triples(findings) == [("DECODER_REF", path, "error")]


def test_decoder_override_whole_value_list_ref_is_clean(color_code_qecx_dict: dict) -> None:
    """A whole-value override reference resolving to a list of the register's size gives no decoder finding."""
    def mutate(d: dict) -> None:
        # The fixture's eight face colors match the eight bits of c_x_syndrome.
        d["decoder_config"]["chromobius"]["color"]["syndrome_measurement"] = {
            "sequential": {"c_x_syndrome": {"ref": "qubit_layout.cell_complex.faces.*.color"}}
        }

    findings = mutate_and_validate(color_code_qecx_dict, mutate)

    assert not any(f.path.startswith("decoder_config") for f in findings)


def test_decoder_unknown_slug(color_code_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # my_unknown_decoder is not in the reserved decoder set, so generic
        # validation runs and step 2 is skipped, at warning severity.
        d["decoder_config"] = {"my_unknown_decoder": {}}

    findings = mutate_and_validate(color_code_qecx_dict, mutate)

    assert _has_decoder_finding(findings, "DECODER_UNKNOWN_SLUG", severity="warning")
    # An unknown slug is accepted (generic validation only), so no decoder error fires.
    assert not any(
        f.severity == "error" and f.path.startswith("decoder_config") for f in findings
    )


def test_decoder_step1_dispatches_to_step2_validator(color_code_qecx_dict: dict) -> None:
    def mutate(d: dict) -> None:
        # chromobius present with no anchors passes step 1, so step 2 runs and
        # flags the missing required color tag: proof of the step-1 -> step-2
        # dispatch to the registered chromobius validator.
        d["decoder_config"] = {"chromobius": {}}

    findings = mutate_and_validate(color_code_qecx_dict, mutate)

    assert any(
        f.rule_id == "DECODER_REQUIRED_TAG"
        and f.severity == "error"
        and f.path.startswith("decoder_config.chromobius")
        for f in findings
    )


def test_decoder_tag_empty(color_code_qecx_dict: dict) -> None:
    # An empty tag anchor map is rejected; a populated tag and an empty
    # config body (a slug declaring no tags) are accepted.
    def mutate(d: dict) -> None:
        # chromobius.color is a populated tag; empty its anchor map.
        d["decoder_config"]["chromobius"]["color"] = {}

    findings = mutate_and_validate(color_code_qecx_dict, mutate)

    _assert_only_decoder_error(findings, "DECODER_TAG_EMPTY")
    assert any(
        f.rule_id == "DECODER_TAG_EMPTY"
        and f.path == "decoder_config.chromobius.color"
        for f in findings
    )

    # The unmutated base carries a populated chromobius.color tag and an empty
    # tesseract body; neither is an empty tag, so the rule stays silent.
    base_findings = mutate_and_validate(color_code_qecx_dict, lambda d: None)
    assert not any(f.rule_id == "DECODER_TAG_EMPTY" for f in base_findings)
