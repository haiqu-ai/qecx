"""Construction contracts for the register vocabulary."""
from __future__ import annotations

import dataclasses

import pytest

from qecx.model import (
    CheckFrame,
    DynamicRegisterDecl,
    GlobalTemplate,
    InheritedRegisterDecl,
    PerCodeBlockTemplate,
    RegisterDecl,
    RegisterPurpose,
    RegisterScope,
    RegisterTemplate,
    RegisterTemplateEntry,
    SyndromeCregDecl,
    SyndromeSource,
    TransversalReadoutCregDecl,
)

from ..conftest import readouts_variant
from .conftest import assert_construction_engine_agreement

_REG_NAME_PATTERN = "REG_NAME_PATTERN"
_REG_NAME_UNIQUENESS = "REG_NAME_UNIQUENESS"
_REG_DATA_QREG_PURPOSE = "REG_DATA_QREG_PURPOSE"
_REG_TEMPLATE_PURPOSE = "REG_TEMPLATE_PURPOSE"
_TRO_QUBITS_DISTINCT = "TRO_QUBITS_DISTINCT"
_TRO_INDICES_ORDER = "TRO_INDICES_ORDER"


# ---------------------------------------------------------------------------
# SyndromeSource / CheckFrame (string form)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "member",
    [*SyndromeSource, *CheckFrame],
    ids=lambda member: f"{type(member).__name__}.{member.name}",
)
def test_syndrome_source_and_check_frame_print_as_their_values(member: SyndromeSource | CheckFrame) -> None:
    """``str()`` and f-string formatting of a member give its value."""
    assert str(member) == member.value
    assert f"{member}" == member.value


# ---------------------------------------------------------------------------
# RegisterTemplateEntry
# ---------------------------------------------------------------------------


def test_register_template_entry_rejects_non_positive_size() -> None:
    """A ``size`` below one is rejected with ``ValueError``."""
    with pytest.raises(ValueError):
        RegisterTemplateEntry("q_data", 0)


def test_register_template_entry_rejects_bad_name(steane_qecx_dict: dict) -> None:
    """A name off ``^[A-Za-z][A-Za-z0-9_]*$`` is rejected, agreeing with REG_NAME_PATTERN."""
    def mutate(d: dict) -> None:
        ancilla = d["register_template"]["per_code_block"]["ancilla_qregs"]
        ancilla["1bad"] = {"size": 1, "purpose": "syndrome"}

    assert_construction_engine_agreement(
        lambda: RegisterTemplateEntry("1bad", 1),
        steane_qecx_dict, mutate, _REG_NAME_PATTERN)


def test_register_template_entry_accepts_valid_fields() -> None:
    """A well-formed entry records its name, size, and purpose."""
    entry = RegisterTemplateEntry("q_data", 2, RegisterPurpose.LOGICAL_DATA)
    assert (entry.name, entry.size, entry.purpose) == (
        "q_data", 2, RegisterPurpose.LOGICAL_DATA)


# ---------------------------------------------------------------------------
# PerCodeBlockTemplate / GlobalTemplate (mapping fields frozen at construction)
# ---------------------------------------------------------------------------


def test_per_code_block_template_freezes_mapping_fields() -> None:
    """``ancilla_qregs`` and ``cregs`` are read-only after construction, rejecting item assignment."""
    template = PerCodeBlockTemplate(
        data_qreg=RegisterTemplateEntry("data_qreg", 2, RegisterPurpose.LOGICAL_DATA),
        ancilla_qregs={"synd": RegisterTemplateEntry("synd", 1, RegisterPurpose.SYNDROME)},
        cregs={"flagc": RegisterTemplateEntry("flagc", 1, RegisterPurpose.FLAG)},
    )
    with pytest.raises(TypeError):
        template.ancilla_qregs["extra"] = RegisterTemplateEntry(
            "extra", 1, RegisterPurpose.SYNDROME)
    with pytest.raises(TypeError):
        template.cregs["extra"] = RegisterTemplateEntry(
            "extra", 1, RegisterPurpose.FLAG)


def test_global_template_defaults_to_empty_frozen_mappings() -> None:
    """A default ``GlobalTemplate`` carries empty mapping fields that reject item assignment."""
    template = GlobalTemplate()
    assert dict(template.ancilla_qregs) == {} and dict(template.cregs) == {}
    with pytest.raises(TypeError):
        template.ancilla_qregs["extra"] = RegisterTemplateEntry(
            "extra", 1, RegisterPurpose.SYNDROME)


def test_per_code_block_template_rejects_non_reserved_data_name() -> None:
    """A data entry named other than the reserved ``data_qreg`` key is rejected with ``ValueError``."""
    with pytest.raises(ValueError):
        PerCodeBlockTemplate(
            data_qreg=RegisterTemplateEntry("q_data", 2, RegisterPurpose.LOGICAL_DATA),
            ancilla_qregs={},
            cregs={},
        )


def test_per_code_block_template_rejects_non_data_purpose(steane_qecx_dict: dict) -> None:
    """A data entry carrying another purpose is rejected, agreeing with REG_DATA_QREG_PURPOSE."""
    def build_bad() -> PerCodeBlockTemplate:
        return PerCodeBlockTemplate(
            data_qreg=RegisterTemplateEntry("data_qreg", 2, RegisterPurpose.SYNDROME),
            ancilla_qregs={},
            cregs={},
        )

    def mutate(d: dict) -> None:
        d["register_template"]["per_code_block"]["data_qreg"]["purpose"] = "syndrome"

    assert_construction_engine_agreement(
        build_bad, steane_qecx_dict, mutate, _REG_DATA_QREG_PURPOSE)


def test_per_code_block_template_accepts_absent_data_purpose() -> None:
    """A data entry with no purpose set constructs."""
    template = PerCodeBlockTemplate(
        data_qreg=RegisterTemplateEntry("data_qreg", 2),
        ancilla_qregs={},
        cregs={},
    )
    assert template.data_qreg.purpose is None


# An ancilla mapping keyed by ``key`` around one entry named "anc"; a template
# tier is well-formed only when the key equals the entry's name.
_KEY_NAME_TEMPLATES = [
    pytest.param(
        lambda key: PerCodeBlockTemplate(
            data_qreg=RegisterTemplateEntry("data_qreg", 2, RegisterPurpose.LOGICAL_DATA),
            ancilla_qregs={key: RegisterTemplateEntry("anc", 1, RegisterPurpose.SYNDROME)},
            cregs={}),
        id="per_code_block"),
    pytest.param(
        lambda key: GlobalTemplate(
            ancilla_qregs={key: RegisterTemplateEntry("anc", 1, RegisterPurpose.VERIFICATION)}),
        id="global"),
]


@pytest.mark.parametrize("build", _KEY_NAME_TEMPLATES)
def test_template_rejects_ancilla_key_name_mismatch(build) -> None:
    """An ancilla-mapping key unequal to its entry's ``name`` is rejected with ``ValueError``."""
    with pytest.raises(ValueError):
        build("mismatch")


@pytest.mark.parametrize("build", _KEY_NAME_TEMPLATES)
def test_template_accepts_matching_ancilla_key_name(build) -> None:
    """An ancilla-mapping key equal to its entry's ``name`` constructs."""
    template = build("anc")
    assert "anc" in template.ancilla_qregs


def test_per_code_block_template_rejects_non_ancilla_purpose(steane_qecx_dict: dict) -> None:
    """An ancilla entry carrying the data register's purpose is rejected, agreeing with REG_TEMPLATE_PURPOSE."""
    def build_bad() -> PerCodeBlockTemplate:
        return PerCodeBlockTemplate(
            data_qreg=RegisterTemplateEntry("data_qreg", 2, RegisterPurpose.LOGICAL_DATA),
            ancilla_qregs={"anc": RegisterTemplateEntry(
                "anc", 1, RegisterPurpose.LOGICAL_DATA)},
            cregs={},
        )

    def mutate(d: dict) -> None:
        d["register_template"]["per_code_block"]["ancilla_qregs"][
            "syndrome"]["purpose"] = "logical_data"

    assert_construction_engine_agreement(
        build_bad, steane_qecx_dict, mutate, _REG_TEMPLATE_PURPOSE)


def test_per_code_block_template_rejects_syndrome_creg(steane_qecx_dict: dict) -> None:
    """A classical entry carrying the syndrome purpose is rejected, agreeing with REG_TEMPLATE_PURPOSE."""
    def build_bad() -> PerCodeBlockTemplate:
        return PerCodeBlockTemplate(
            data_qreg=RegisterTemplateEntry("data_qreg", 2, RegisterPurpose.LOGICAL_DATA),
            ancilla_qregs={},
            cregs={"csyn": RegisterTemplateEntry("csyn", 1, RegisterPurpose.SYNDROME)},
        )

    def mutate(d: dict) -> None:
        d["register_template"]["per_code_block"]["cregs"] = {
            "csyn": {"size": 1, "purpose": "syndrome"}}

    assert_construction_engine_agreement(
        build_bad, steane_qecx_dict, mutate, _REG_TEMPLATE_PURPOSE)


def test_per_code_block_template_accepts_verification_creg() -> None:
    """A classical entry carrying the verification purpose constructs."""
    template = PerCodeBlockTemplate(
        data_qreg=RegisterTemplateEntry("data_qreg", 2, RegisterPurpose.LOGICAL_DATA),
        ancilla_qregs={},
        cregs={"cver": RegisterTemplateEntry("cver", 1, RegisterPurpose.VERIFICATION)},
    )
    assert template.cregs["cver"].purpose is RegisterPurpose.VERIFICATION


def test_global_template_rejects_non_classical_purpose(steane_qecx_dict: dict) -> None:
    """A classical entry carrying a quantum-state purpose is rejected, agreeing with REG_TEMPLATE_PURPOSE."""
    def build_bad() -> GlobalTemplate:
        return GlobalTemplate(
            cregs={"gcat": RegisterTemplateEntry("gcat", 1, RegisterPurpose.CAT)})

    def mutate(d: dict) -> None:
        d["register_template"]["global"] = {
            "cregs": {"gcat": {"size": 1, "purpose": "cat"}}}

    assert_construction_engine_agreement(
        build_bad, steane_qecx_dict, mutate, _REG_TEMPLATE_PURPOSE)


def test_global_template_accepts_syndrome_ancilla() -> None:
    """A shared ancilla entry carrying the syndrome purpose constructs."""
    template = GlobalTemplate(
        ancilla_qregs={"gsyn": RegisterTemplateEntry("gsyn", 1, RegisterPurpose.SYNDROME)})
    assert template.ancilla_qregs["gsyn"].purpose is RegisterPurpose.SYNDROME


# ---------------------------------------------------------------------------
# RegisterTemplate (constructs + equality + cross-tier name uniqueness)
# ---------------------------------------------------------------------------


def _template(data_size: int = 2) -> RegisterTemplate:
    """A minimal two-tier register template with one data register of ``data_size``."""
    return RegisterTemplate(
        per_code_block=PerCodeBlockTemplate(
            data_qreg=RegisterTemplateEntry("data_qreg", data_size, RegisterPurpose.LOGICAL_DATA),
            ancilla_qregs={},
            cregs={},
        ),
        globals=GlobalTemplate(),
    )


def _two_tier_template(global_ancilla_name: str) -> RegisterTemplate:
    """A template with one per-block syndrome ancilla and one global ancilla of the given name."""
    return RegisterTemplate(
        per_code_block=PerCodeBlockTemplate(
            data_qreg=RegisterTemplateEntry("data_qreg", 2, RegisterPurpose.LOGICAL_DATA),
            ancilla_qregs={
                "syndrome": RegisterTemplateEntry("syndrome", 1, RegisterPurpose.SYNDROME)},
            cregs={},
        ),
        globals=GlobalTemplate(
            ancilla_qregs={global_ancilla_name: RegisterTemplateEntry(
                global_ancilla_name, 1, RegisterPurpose.VERIFICATION)}),
    )


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("syndrome", id="per_block_ancilla"),
        pytest.param("data_qreg", id="data_register"),
    ],
)
def test_register_template_rejects_duplicate_name_across_tiers(
        steane_qecx_dict: dict, name: str) -> None:
    """A global ancilla reusing a per-block ancilla or data-register name is rejected, agreeing with REG_NAME_UNIQUENESS."""
    def mutate(d: dict) -> None:
        d["register_template"]["global"] = {
            "ancilla_qregs": {name: {"size": 1, "purpose": "verification"}}}

    assert_construction_engine_agreement(
        lambda: _two_tier_template(name),
        steane_qecx_dict, mutate, _REG_NAME_UNIQUENESS)


def test_register_template_accepts_distinct_tier_names() -> None:
    """Tiers declaring distinct register names construct a ``RegisterTemplate``."""
    template = _two_tier_template("cat")
    assert set(template.globals.ancilla_qregs) == {"cat"}


def test_register_template_equality_is_structural() -> None:
    """Templates with equal tiers are equal; a differing data register makes them unequal."""
    # Drift guard: RegisterTemplate keeps the default eq=True; document-level
    # equality and dedup rely on structural comparison of its tiers.
    assert _template(2) == _template(2)
    assert _template(2) != _template(3)


# ---------------------------------------------------------------------------
# InheritedRegisterDecl (scope guard + read-through properties)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "scope",
    [
        pytest.param(RegisterScope.SCRATCH, id="scratch"),
        pytest.param(RegisterScope.OUTPUT, id="output"),
    ],
)
def test_inherited_register_decl_rejects_non_persistent_scope(scope: RegisterScope) -> None:
    """An inherited declaration must be block- or global-scoped, not transient."""
    with pytest.raises(ValueError):
        InheritedRegisterDecl(
            scope=scope,
            target=RegisterTemplateEntry("q_data", 1, RegisterPurpose.LOGICAL_DATA))


def test_inherited_register_decl_reads_through_to_target() -> None:
    """``size``, ``purpose``, and ``purpose_description`` read through to the target entry."""
    target = RegisterTemplateEntry("cat", 3, RegisterPurpose.CUSTOM, "cat ancilla")
    decl = InheritedRegisterDecl(scope=RegisterScope.BLOCK, target=target)
    assert (decl.size, decl.purpose, decl.purpose_description) == (
        3, RegisterPurpose.CUSTOM, "cat ancilla")
    assert isinstance(decl, RegisterDecl)


# ---------------------------------------------------------------------------
# DynamicRegisterDecl (scope + size guards)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "scope",
    [
        pytest.param(RegisterScope.BLOCK, id="block"),
        pytest.param(RegisterScope.GLOBAL, id="global"),
    ],
)
def test_dynamic_register_decl_rejects_persistent_scope(scope: RegisterScope) -> None:
    """A dynamic declaration must be scratch- or output-scoped, not persistent."""
    with pytest.raises(ValueError):
        DynamicRegisterDecl(scope=scope, size=1)


def test_dynamic_register_decl_rejects_non_positive_size() -> None:
    """A ``size`` below one is rejected with ``ValueError``."""
    with pytest.raises(ValueError):
        DynamicRegisterDecl(scope=RegisterScope.OUTPUT, size=0)


def test_dynamic_register_decl_accepts_valid_output_register() -> None:
    """An output-scoped declaration of positive width constructs."""
    decl = DynamicRegisterDecl(scope=RegisterScope.OUTPUT, size=2)
    assert (decl.scope, decl.size) == (RegisterScope.OUTPUT, 2)


# ---------------------------------------------------------------------------
# SyndromeCregDecl (index normalization; no validation)
# ---------------------------------------------------------------------------


def test_syndrome_creg_decl_normalizes_indices_to_tuple() -> None:
    """A sequence ``indices`` input is normalized to a tuple at construction."""
    decl = SyndromeCregDecl(name="c_syn", source=SyndromeSource.H_Z, indices=[0, 2, 4])
    assert decl.indices == (0, 2, 4)


def test_syndrome_creg_decl_keeps_none_indices() -> None:
    """A ``None`` ``indices`` (all rows) is left unchanged."""
    decl = SyndromeCregDecl(name="c_syn", source=SyndromeSource.H_X)
    assert decl.indices is None


def test_syndrome_creg_decl_accepts_positional_name_source_indices() -> None:
    """The positional ``(name, source, indices)`` form constructs with those three fields.

    A field added before ``indices``, or one without a default, would break
    this three-argument form.
    """
    decl = SyndromeCregDecl("c_syn", SyndromeSource.H_Z, [0, 2])
    assert (decl.name, decl.source, decl.indices) == ("c_syn", SyndromeSource.H_Z, (0, 2))


# ---------------------------------------------------------------------------
# Readout declarations (both declaration types)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "decl_cls", [SyndromeCregDecl, TransversalReadoutCregDecl], ids=lambda c: c.__name__)
def test_readout_decl_optional_fields_default_to_absent(decl_cls: type) -> None:
    """A declaration given only ``name`` and ``source`` leaves every other field ``None``.

    ``None`` carries meaning on each field (every row, block qubit ``i`` for bit
    ``i``, no block, the kind's frame), so a default of ``()`` or ``0`` would
    change what the declaration says. The expected set is derived from the
    class's fields.
    """
    decl = decl_cls(name="c_read", source=SyndromeSource.H_Z)
    optional = [f.name for f in dataclasses.fields(decl_cls) if f.name not in ("name", "source")]
    assert {name: getattr(decl, name) for name in optional} == dict.fromkeys(optional)


# ---------------------------------------------------------------------------
# TransversalReadoutCregDecl (sequence normalization, qubit and index shape)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("field_name", "value"),
    [pytest.param("indices", [0, 2], id="indices"),
     pytest.param("qubits", [3, 0, 2], id="qubits")],
)
def test_transversal_readout_creg_decl_normalizes_sequence_to_tuple(field_name: str, value: list[int]) -> None:
    """A list ``indices`` or ``qubits`` is stored as a tuple in the given order."""
    decl = TransversalReadoutCregDecl(
        name="c_read", source=SyndromeSource.H_Z, **{field_name: value})
    assert getattr(decl, field_name) == tuple(value)
    assert isinstance(getattr(decl, field_name), tuple)


# A malformed qubits or indices value per rule, with the readouts fixture's
# data-measurement entry mutation mirroring it: (declaration keys, entry
# keys, rule). The entry's indices [0, 1] keep its declared rows within the
# qubits it reads.
_TRANSVERSAL_SHAPE_CASES = {
    "repeated_qubit": (
        {"qubits": [0, 1, 1]}, {"qubits": [0, 1, 2, 3, 4, 5, 5], "indices": [0, 1]}, _TRO_QUBITS_DISTINCT),
    "decreasing_indices": ({"indices": [1, 0]}, {"indices": [1, 0]}, _TRO_INDICES_ORDER),
}


@pytest.mark.parametrize("case", list(_TRANSVERSAL_SHAPE_CASES), ids=list(_TRANSVERSAL_SHAPE_CASES))
def test_transversal_readout_creg_decl_rejects_malformed_shape(readouts_qecx_dict: dict, case: str) -> None:
    """A repeated qubit, or decreasing indices, are rejected, agreeing with the engine's rule.

    A check refusing repeated indices only accepts the decrease.
    """
    decl_keys, entry_keys, rule = _TRANSVERSAL_SHAPE_CASES[case]

    def mutate(d: dict) -> None:
        readouts_variant(d, "data_measurement", "Z", "direct")["transversal_readout_cregs"][0].update(entry_keys)

    assert_construction_engine_agreement(
        lambda: TransversalReadoutCregDecl(name="c_read", source=SyndromeSource.H_Z, **decl_keys),
        readouts_qecx_dict, mutate, rule)


def test_transversal_readout_creg_decl_rejects_repeated_index() -> None:
    """A repeated index is rejected, ``indices`` being strictly increasing.

    A check comparing ``indices`` with its sorted copy accepts it.
    """
    with pytest.raises(ValueError):
        TransversalReadoutCregDecl(name="c_read", source=SyndromeSource.H_Z, indices=[0, 0])
