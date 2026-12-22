"""
rules.py

First-class registry of the QECX validation rule inventory, with each rule
id carrying its enforcement classification.

Contents
--------
- Tier: Coarse origin of a validation rule (semantic engine or load pipeline).
- Enforcement: Where a rule is enforced in the typed layer, if anywhere.
- Rule: A validation rule id carrying its tier, enforcement, and the format
  requirement ids it enforces.
- SCHEMA_STRUCTURAL: Requirements marker for the generic JSON Schema layer.
- ALL_RULES: Read-only registry mapping each rule id to its Rule.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from enum import Enum
from types import MappingProxyType

from beartype import beartype


class Tier(Enum):
    """Coarse origin of a validation rule.

    SEMANTIC - raised by the semantic validation engine.
    IO       - raised by the load pipeline before the engine runs.
    """
    SEMANTIC = "semantic"
    IO = "io"


class Enforcement(Enum):
    """Where a validation rule is enforced in the typed layer, if anywhere.

    CONSTRUCTION   - a model dataclass rejects the same violation at construction.
    EDIT_CONTEXT   - a document editing method rejects the same violation.
    DOCUMENT_ONLY  - enforced only at document validation; no typed counterpart.
    LOAD_EXCEPTION - surfaced as a load-pipeline finding before the engine runs.
    """
    CONSTRUCTION = "construction"
    EDIT_CONTEXT = "edit_context"
    DOCUMENT_ONLY = "document_only"
    LOAD_EXCEPTION = "load_exception"


_SEMANTIC_ENFORCEMENTS = frozenset(
    {Enforcement.CONSTRUCTION, Enforcement.EDIT_CONTEXT, Enforcement.DOCUMENT_ONLY}
)

# The form a cited format-requirement id takes in the specification.
_REQUIREMENT_ID_PATTERN = re.compile(r"^FMT_[A-Z][A-Z0-9]*(_[A-Z0-9]+)+$")

# Requirements marker for JSON_SCHEMA: the JSON Schema layer enforces format
# requirements diffusely, not one named requirement per rule. Exempt from the FMT form.
SCHEMA_STRUCTURAL = "SCHEMA_STRUCTURAL"

# Rule id -> Rule; populated by Rule.__new__ and exposed read-only as ALL_RULES.
_REGISTRY: dict[str, Rule] = {}


class Rule(str):
    """A validation rule id carrying its enforcement classification.

    Attributes:
        (str value): The rule id, so a Rule compares equal to the literal id
            and works unchanged as a dict key, in messages, and in equality
            checks against untyped rule-id strings.
        tier: Whether the rule originates in the semantic engine or the load
            pipeline.
        enforcement: Where the rule is enforced in the typed layer, if anywhere.
        requirements: The format-requirement ids the rule enforces. A
            Tier.SEMANTIC rule cites at least one; a Tier.IO rule cites none.

    Every declaration must classify the rule: a Tier.IO rule carries
    Enforcement.LOAD_EXCEPTION and no other tier does, and a Tier.SEMANTIC rule
    carries one of CONSTRUCTION, EDIT_CONTEXT, or DOCUMENT_ONLY. Constructing a
    rule registers it under its id in ALL_RULES; re-declaring the same id with
    the same classification and requirements returns the existing rule, so a
    defensive re-import is idempotent.
    """

    tier: Tier
    enforcement: Enforcement
    requirements: tuple[str, ...]

    @beartype
    def __new__(
        cls,
        id: str,
        tier: Tier,
        enforcement: Enforcement,
        *,
        requirements: tuple[str, ...] = (),
    ) -> Rule:
        """Create or return the rule for ``id`` with the given classification.

        Each cited requirement id matches the ``FMT_`` requirement-id form,
        except the SCHEMA_STRUCTURAL marker, which is exempt.

        Raises:
            ValueError: If the tier and enforcement form an illegal combination;
                if ``id`` uses the ``FMT_`` requirement-id prefix; if the
                requirements do not match the tier (a Tier.SEMANTIC rule cites at
                least one, a Tier.IO rule cites none); if a cited id is neither
                the SCHEMA_STRUCTURAL marker nor a well-formed requirement id; or
                if ``id`` is already registered with a different classification or
                requirements.
        """
        if (tier is Tier.IO) != (enforcement is Enforcement.LOAD_EXCEPTION):
            raise ValueError(
                "Enforcement.LOAD_EXCEPTION classifies exactly the Tier.IO rules."
            )
        # Forward-defense for a future Enforcement member: today the biconditional
        # above already rejects the only SEMANTIC-illegal enforcement (LOAD_EXCEPTION).
        if tier is Tier.SEMANTIC and enforcement not in _SEMANTIC_ENFORCEMENTS:
            raise ValueError(
                "A Tier.SEMANTIC rule must carry a CONSTRUCTION, EDIT_CONTEXT, "
                "or DOCUMENT_ONLY enforcement."
            )
        if id.startswith("FMT_"):
            raise ValueError(
                f"Rule id {id!r} must not use the FMT_ requirement-id prefix."
            )
        if (tier is Tier.SEMANTIC) != (len(requirements) >= 1):
            raise ValueError(
                "A Tier.SEMANTIC rule cites at least one format requirement and "
                "a Tier.IO rule cites none."
            )
        for requirement in requirements:
            if requirement != SCHEMA_STRUCTURAL and not _REQUIREMENT_ID_PATTERN.match(requirement):
                raise ValueError(
                    f"Cited requirement id {requirement!r} is not a well-formed "
                    f"FMT_ requirement id."
                )
        existing = _REGISTRY.get(id)
        if existing is not None:
            if (
                existing.tier is tier
                and existing.enforcement is enforcement
                and existing.requirements == requirements
            ):
                return existing
            raise ValueError(
                f"Rule id {id!r} is already registered with a different "
                f"classification or requirements."
            )
        rule = str.__new__(cls, id)
        rule.tier = tier
        rule.enforcement = enforcement
        rule.requirements = requirements
        _REGISTRY[id] = rule
        return rule


# --- Semantic rules enforced by a model construction check ---
QASM_REGISTER_NAME_UNDECLARED = Rule("QASM_REGISTER_NAME_UNDECLARED", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                                     requirements=("FMT_OP_QASM_REGISTER_NAME_DECLARED",))
QASM_REGISTER_NAME_UNUSED = Rule("QASM_REGISTER_NAME_UNUSED", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                                 requirements=("FMT_OP_QASM_REGISTER_NAME_USED",))
QASM_REGISTER_SIZE = Rule("QASM_REGISTER_SIZE", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                          requirements=("FMT_OP_QASM_REGISTER_SIZE_MATCH",))
QASM_BOUNDARY_BARRIER = Rule("QASM_BOUNDARY_BARRIER", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                             requirements=("FMT_OP_QASM_NO_BOUNDARY_BARRIER",))
QASM_LOOSE_BIT = Rule("QASM_LOOSE_BIT", Tier.SEMANTIC, Enforcement.CONSTRUCTION, requirements=("FMT_OP_QASM_NO_LOOSE_BITS",))
QASM_CONDITION_PROFILE = Rule("QASM_CONDITION_PROFILE", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                              requirements=("FMT_OP_QASM_CONDITION_PROFILE",))
QASM_HELPER_RESET = Rule("QASM_HELPER_RESET", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                         requirements=("FMT_OP_QASM_HELPER_RESET_BEFORE_USE",))
STATE_KEY_VALUE = Rule("STATE_KEY_VALUE", Tier.SEMANTIC, Enforcement.CONSTRUCTION, requirements=("FMT_OP_STATE_KEY_CHARSET",))
DEST_RESULT_CREG = Rule("DEST_RESULT_CREG", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                        requirements=("FMT_OP_DATA_MEASUREMENT_RESULT_CREG_REF",))
RESULT_CREG_PURPOSE = Rule("RESULT_CREG_PURPOSE", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                           requirements=("FMT_REG_READOUT_PURPOSE_RESERVATION",))
OPERAND_WILDCARD_UNSOUND = Rule("OPERAND_WILDCARD_UNSOUND", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                                requirements=("FMT_OP_OPERAND_WILDCARD_SOUND",))
OPERAND_DUPLICATE_PIN = Rule("OPERAND_DUPLICATE_PIN", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                             requirements=("FMT_OP_OPERAND_GROUP_NO_DUPLICATE_PIN",))
REG_BLOCK_INDEX_GATE_MAP = Rule("REG_BLOCK_INDEX_GATE_MAP", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                                requirements=("FMT_OP_BLOCK_INDEX_REQUIRED_LOGICAL_ADDRESSING",))
GATE_BLOCK_INDEX_CONSISTENCY = Rule("GATE_BLOCK_INDEX_CONSISTENCY", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                                    requirements=("FMT_OP_BLOCK_INDEX_OPERAND_CONSISTENCY",))
REG_BLOCK_INDEX_NOT_MULTIBLOCK = Rule("REG_BLOCK_INDEX_NOT_MULTIBLOCK", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                                      requirements=("FMT_OP_BLOCK_INDEX_ONLY_ON_MULTIBLOCK",))
MEAS_OBSERVABLE_LENGTH = Rule("MEAS_OBSERVABLE_LENGTH", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                              requirements=("FMT_OP_OBSERVABLE_KEY_LENGTH",))
MEAS_RESULT_CREG = Rule("MEAS_RESULT_CREG", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                        requirements=("FMT_OP_LOGICAL_MEASUREMENT_RESULT_CREG_REF",))
SYN_CREG_NAME = Rule("SYN_CREG_NAME", Tier.SEMANTIC, Enforcement.CONSTRUCTION, requirements=("FMT_OP_SYNDROME_CREG_NAME",))
TRO_CREG_NAME = Rule("TRO_CREG_NAME", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                     requirements=("FMT_OP_TRANSVERSAL_READOUT_CREG_NAME",))
SYN_CREG_UNIQUE = Rule("SYN_CREG_UNIQUE", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                       requirements=("FMT_OP_SYNDROME_CREG_NAME_UNIQUE",))
READOUT_ONE_FIELD = Rule("READOUT_ONE_FIELD", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                         requirements=("FMT_OP_READOUT_ONE_FIELD_PER_REGISTER",))
READOUT_PURPOSE_CROSSED = Rule("READOUT_PURPOSE_CROSSED", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                               requirements=("FMT_OP_READOUT_PURPOSE_NOT_CROSSED",))
READOUT_RESULT_CREG = Rule("READOUT_RESULT_CREG", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                           requirements=("FMT_OP_READOUT_RESULT_CREG_PLACEMENT",))
READOUT_BITS_MEASURED = Rule("READOUT_BITS_MEASURED", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                             requirements=("FMT_OP_READOUT_BITS_MEASURED",))
TRO_CHECK_UNIQUE = Rule("TRO_CHECK_UNIQUE", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                        requirements=("FMT_OP_TRANSVERSAL_READOUT_CHECK_UNIQUE",))
TRO_SHARED_REGISTER = Rule("TRO_SHARED_REGISTER", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                           requirements=("FMT_OP_TRANSVERSAL_READOUT_SHARED_REGISTER_AGREE",))
READOUT_BLOCK_INDEX_REQUIRED = Rule("READOUT_BLOCK_INDEX_REQUIRED", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                                    requirements=("FMT_OP_READOUT_BLOCK_INDEX_REQUIRED_LOGICAL_ADDRESSING",))
READOUT_BLOCK_INDEX_FORBIDDEN = Rule("READOUT_BLOCK_INDEX_FORBIDDEN", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                                     requirements=("FMT_OP_READOUT_BLOCK_INDEX_ONLY_ON_MULTIBLOCK",))
READOUT_BLOCK_INDEX_OPERAND = Rule("READOUT_BLOCK_INDEX_OPERAND", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                                   requirements=("FMT_OP_READOUT_BLOCK_INDEX_OPERAND_CONSISTENCY",))
READOUT_FRAME_REQUIRED = Rule("READOUT_FRAME_REQUIRED", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                              requirements=("FMT_OP_READOUT_FRAME_REQUIRED_ON_RESET",))
TRO_QUBITS_DISTINCT = Rule("TRO_QUBITS_DISTINCT", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                           requirements=("FMT_OP_TRANSVERSAL_READOUT_QUBITS_DISTINCT",))
TRO_INDICES_ORDER = Rule("TRO_INDICES_ORDER", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                         requirements=("FMT_OP_TRANSVERSAL_READOUT_INDICES_INCREASING",))
REG_NAME_PATTERN = Rule("REG_NAME_PATTERN", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                        requirements=("FMT_REG_NAME_IDENTIFIER_PATTERN",))
REG_NAME_UNIQUENESS = Rule("REG_NAME_UNIQUENESS", Tier.SEMANTIC, Enforcement.CONSTRUCTION, requirements=("FMT_REG_NAME_UNIQUE",))
REG_DATA_QREG_PURPOSE = Rule("REG_DATA_QREG_PURPOSE", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                             requirements=("FMT_REG_DATA_QREG_PURPOSE",))
REG_TEMPLATE_PURPOSE = Rule("REG_TEMPLATE_PURPOSE", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                            requirements=("FMT_REG_TEMPLATE_PURPOSE_VALID_FOR_KIND",))
REG_DYNAMIC_NAME_UNIQUE = Rule("REG_DYNAMIC_NAME_UNIQUE", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                               requirements=("FMT_OP_DYNAMIC_REGISTER_NAME_UNIQUE",))
REG_DYNAMIC_SYNDROME_SCOPE = Rule("REG_DYNAMIC_SYNDROME_SCOPE", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                                  requirements=("FMT_OP_SYNDROME_PURPOSE_OUTPUT_SCOPED",))
REG_DYNAMIC_TRANSVERSAL_READOUT_SCOPE = Rule("REG_DYNAMIC_TRANSVERSAL_READOUT_SCOPE", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                                             requirements=("FMT_OP_TRANSVERSAL_READOUT_PURPOSE_OUTPUT_SCOPED",))
REG_READOUT_PURPOSE_RESERVED = Rule("REG_READOUT_PURPOSE_RESERVED", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                                    requirements=("FMT_REG_READOUT_PURPOSE_RESERVATION",))
DECODER_TAG_EMPTY = Rule("DECODER_TAG_EMPTY", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                         requirements=("FMT_DECODER_TAG_ANCHOR_MAP_NONEMPTY",))
CSS_ORTHOGONALITY = Rule("CSS_ORTHOGONALITY", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                         requirements=("FMT_CODE_CSS_ORTHOGONALITY",))
MATRIX_COLUMNS = Rule("MATRIX_COLUMNS", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                      requirements=("FMT_CODE_MATRIX_COLUMNS", "FMT_CODE_SPARSE_MATRIX_SHAPE"))
LOGICAL_OP_COUNT = Rule("LOGICAL_OP_COUNT", Tier.SEMANTIC, Enforcement.CONSTRUCTION, requirements=("FMT_CODE_LOGICAL_OP_COUNT",))
LOGICAL_OP_LENGTH = Rule("LOGICAL_OP_LENGTH", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                         requirements=("FMT_CODE_LOGICAL_OP_LENGTH",))
STABILIZER_GEN_LENGTH = Rule("STABILIZER_GEN_LENGTH", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                             requirements=("FMT_CODE_STABILIZER_GEN_LENGTH",))
LAYOUT_EMBED_REQUIRES_CC = Rule("LAYOUT_EMBED_REQUIRES_CC", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                                requirements=("FMT_LAYOUT_EMBEDDING_REQUIRES_CELL_COMPLEX",))
LAYOUT_EMBED_COORD_COUNT = Rule("LAYOUT_EMBED_COORD_COUNT", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                                requirements=("FMT_LAYOUT_EMBEDDING_VERTEX_COUNT",))
LAYOUT_EMBED_TUPLE_LEN = Rule("LAYOUT_EMBED_TUPLE_LEN", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                              requirements=("FMT_LAYOUT_EMBEDDING_COORD_TUPLE_LENGTH",))
LAYOUT_CC_EDGE_VERTEX_RANGE = Rule("LAYOUT_CC_EDGE_VERTEX_RANGE", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                                   requirements=("FMT_LAYOUT_CC_EDGE_VERTEX_RANGE",))
LAYOUT_CC_FACE_VERTEX_RANGE = Rule("LAYOUT_CC_FACE_VERTEX_RANGE", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                                   requirements=("FMT_LAYOUT_CC_FACE_VERTEX_RANGE",))
LAYOUT_PLACEMENT_CELL_REQUIRES_CC = Rule("LAYOUT_PLACEMENT_CELL_REQUIRES_CC", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                                         requirements=("FMT_LAYOUT_PLACEMENT_CELL_REQUIRES_CELL_COMPLEX",))
LAYOUT_PLACEMENT_MAPPING_LEN = Rule("LAYOUT_PLACEMENT_MAPPING_LEN", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                                    requirements=("FMT_LAYOUT_PLACEMENT_MAPPING_LENGTH",))
LAYOUT_PLACEMENT_COORD_COUNT = Rule("LAYOUT_PLACEMENT_COORD_COUNT", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                                    requirements=("FMT_LAYOUT_PLACEMENT_COORDINATE_COUNT",))
LAYOUT_PLACEMENT_VERTEX_RANGE = Rule("LAYOUT_PLACEMENT_VERTEX_RANGE", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                                     requirements=("FMT_LAYOUT_PLACEMENT_VERTEX_RANGE",))
LAYOUT_PLACEMENT_EDGE_RANGE = Rule("LAYOUT_PLACEMENT_EDGE_RANGE", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                                   requirements=("FMT_LAYOUT_PLACEMENT_EDGE_RANGE",))
LAYOUT_PLACEMENT_FACE_RANGE = Rule("LAYOUT_PLACEMENT_FACE_RANGE", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                                   requirements=("FMT_LAYOUT_PLACEMENT_FACE_RANGE",))
LAYOUT_PLACEMENT_EDGE_REQUIRED = Rule("LAYOUT_PLACEMENT_EDGE_REQUIRED", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                                      requirements=("FMT_LAYOUT_PLACEMENT_EDGE_REQUIRES_EDGES",))
LAYOUT_PLACEMENT_FACE_REQUIRED = Rule("LAYOUT_PLACEMENT_FACE_REQUIRED", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                                      requirements=("FMT_LAYOUT_PLACEMENT_FACE_REQUIRES_FACES",))
LAYOUT_PLACEMENT_COORD_DIM = Rule("LAYOUT_PLACEMENT_COORD_DIM", Tier.SEMANTIC, Enforcement.CONSTRUCTION,
                                  requirements=("FMT_LAYOUT_PLACEMENT_COORDINATE_DIMENSION",))

# --- Semantic rules enforced by a document editing method ---
REG_INHERITED_REF = Rule("REG_INHERITED_REF", Tier.SEMANTIC, Enforcement.EDIT_CONTEXT,
                         requirements=("FMT_OP_INHERITED_REGISTER_REF",))
REG_DATA_QREG_BINDING = Rule("REG_DATA_QREG_BINDING", Tier.SEMANTIC, Enforcement.EDIT_CONTEXT,
                             requirements=("FMT_OP_DATA_QREG_BOUND",))
GATE_GROUP_SIGNATURE_UNIQUE = Rule("GATE_GROUP_SIGNATURE_UNIQUE", Tier.SEMANTIC, Enforcement.EDIT_CONTEXT,
                                   requirements=("FMT_OP_OPERAND_GROUP_SIGNATURE_UNIQUE",))
STATE_KEY_LENGTH = Rule("STATE_KEY_LENGTH", Tier.SEMANTIC, Enforcement.EDIT_CONTEXT, requirements=("FMT_OP_STATE_KEY_LENGTH",))
GATE_LOGICAL_QUBIT_RANGE = Rule("GATE_LOGICAL_QUBIT_RANGE", Tier.SEMANTIC, Enforcement.EDIT_CONTEXT,
                                requirements=("FMT_OP_LOGICAL_QUBIT_RANGE",))
DEST_RESULT_SIZE = Rule("DEST_RESULT_SIZE", Tier.SEMANTIC, Enforcement.EDIT_CONTEXT,
                        requirements=("FMT_OP_DATA_MEASUREMENT_RESULT_CREG_SIZE",))
SYN_CREG_SOURCE = Rule("SYN_CREG_SOURCE", Tier.SEMANTIC, Enforcement.EDIT_CONTEXT, requirements=("FMT_OP_SYNDROME_CREG_SOURCE",))
TRO_CREG_SOURCE = Rule("TRO_CREG_SOURCE", Tier.SEMANTIC, Enforcement.EDIT_CONTEXT,
                       requirements=("FMT_OP_TRANSVERSAL_READOUT_CREG_SOURCE",))
SYN_REG_SIZE = Rule("SYN_REG_SIZE", Tier.SEMANTIC, Enforcement.EDIT_CONTEXT, requirements=("FMT_OP_SYNDROME_REGISTER_SIZE",))
SYN_INDICES_RANGE = Rule("SYN_INDICES_RANGE", Tier.SEMANTIC, Enforcement.EDIT_CONTEXT,
                         requirements=("FMT_OP_SYNDROME_INDICES_RANGE",))
TRO_REG_SIZE = Rule("TRO_REG_SIZE", Tier.SEMANTIC, Enforcement.EDIT_CONTEXT,
                    requirements=("FMT_OP_TRANSVERSAL_READOUT_REGISTER_SIZE",))
TRO_QUBITS_RANGE = Rule("TRO_QUBITS_RANGE", Tier.SEMANTIC, Enforcement.EDIT_CONTEXT,
                        requirements=("FMT_OP_TRANSVERSAL_READOUT_QUBITS_RANGE",))
TRO_INDICES_RANGE = Rule("TRO_INDICES_RANGE", Tier.SEMANTIC, Enforcement.EDIT_CONTEXT,
                         requirements=("FMT_OP_TRANSVERSAL_READOUT_INDICES_RANGE",))
TRO_COVERAGE = Rule("TRO_COVERAGE", Tier.SEMANTIC, Enforcement.EDIT_CONTEXT,
                    requirements=("FMT_OP_TRANSVERSAL_READOUT_COVERAGE",))
ECC_MEASUREMENT_REF = Rule("ECC_MEASUREMENT_REF", Tier.SEMANTIC, Enforcement.EDIT_CONTEXT,
                           requirements=("FMT_CYCLE_STEP_MEASUREMENT_REF",))
ECC_REF_RESOLVE = Rule("ECC_REF_RESOLVE", Tier.SEMANTIC, Enforcement.EDIT_CONTEXT, requirements=("FMT_CYCLE_REF_RESOLVES",))
ECC_REF_TYPE = Rule("ECC_REF_TYPE", Tier.SEMANTIC, Enforcement.EDIT_CONTEXT, requirements=("FMT_CYCLE_REF_INTEGER_TYPE",))
DECODER_REF = Rule("DECODER_REF", Tier.SEMANTIC, Enforcement.EDIT_CONTEXT, requirements=("FMT_DECODER_REF_RESOLVES",))
DECODER_TAG_ANCHOR = Rule("DECODER_TAG_ANCHOR", Tier.SEMANTIC, Enforcement.EDIT_CONTEXT,
                          requirements=("FMT_DECODER_ANCHOR_KEY_VALID",))
DECODER_SOURCE_LENGTH = Rule("DECODER_SOURCE_LENGTH", Tier.SEMANTIC, Enforcement.EDIT_CONTEXT,
                             requirements=("FMT_DECODER_SOURCE_ANCHOR_LENGTH",))
DECODER_SYNDROME_VARIANT = Rule("DECODER_SYNDROME_VARIANT", Tier.SEMANTIC, Enforcement.EDIT_CONTEXT,
                                requirements=("FMT_DECODER_SYNDROME_OVERRIDE_VARIANT_REF",))
DECODER_SYNDROME_CREG = Rule("DECODER_SYNDROME_CREG", Tier.SEMANTIC, Enforcement.EDIT_CONTEXT,
                             requirements=("FMT_DECODER_SYNDROME_OVERRIDE_CREG_REF",))
DECODER_SYNDROME_CREG_DECLARED = Rule("DECODER_SYNDROME_CREG_DECLARED", Tier.SEMANTIC, Enforcement.EDIT_CONTEXT,
                                      requirements=("FMT_DECODER_SYNDROME_OVERRIDE_CREG_DECLARED",))
DECODER_SYNDROME_CREG_LENGTH = Rule("DECODER_SYNDROME_CREG_LENGTH", Tier.SEMANTIC, Enforcement.EDIT_CONTEXT,
                                    requirements=("FMT_DECODER_SYNDROME_OVERRIDE_LENGTH",))
REF_KEY_UNIQUE = Rule("REF_KEY_UNIQUE", Tier.SEMANTIC, Enforcement.EDIT_CONTEXT, requirements=("FMT_PROP_REFERENCE_KEY_UNIQUE",))
REF_KEY_RESOLVE = Rule("REF_KEY_RESOLVE", Tier.SEMANTIC, Enforcement.EDIT_CONTEXT,
                       requirements=("FMT_PROP_REFERENCE_KEY_RESOLVES",))
LAYOUT_PLACEMENT_REG_NAME = Rule("LAYOUT_PLACEMENT_REG_NAME", Tier.SEMANTIC, Enforcement.EDIT_CONTEXT,
                                 requirements=("FMT_LAYOUT_PLACEMENT_REGISTER_NAME",))

# --- Semantic rules enforced only at document validation ---
JSON_SCHEMA = Rule("JSON_SCHEMA", Tier.SEMANTIC, Enforcement.DOCUMENT_ONLY, requirements=(SCHEMA_STRUCTURAL,))
VERSION_MAJOR = Rule("VERSION_MAJOR", Tier.SEMANTIC, Enforcement.DOCUMENT_ONLY, requirements=("FMT_DOC_VERSION_MAJOR_SUPPORTED",))
VERSION_MINOR = Rule("VERSION_MINOR", Tier.SEMANTIC, Enforcement.DOCUMENT_ONLY, requirements=("FMT_DOC_VERSION_MINOR_SUPPORTED",))
VERSION_FEATURES = Rule("VERSION_FEATURES", Tier.SEMANTIC, Enforcement.DOCUMENT_ONLY,
                        requirements=("FMT_DOC_VERSION_COVERS_FEATURES",))
REQUIRED_FEATURES_KNOWN = Rule("REQUIRED_FEATURES_KNOWN", Tier.SEMANTIC, Enforcement.DOCUMENT_ONLY,
                               requirements=("FMT_DOC_REQUIRED_FEATURES_KNOWN",))
REQUIRED_FEATURES_COMPLETE = Rule("REQUIRED_FEATURES_COMPLETE", Tier.SEMANTIC, Enforcement.DOCUMENT_ONLY,
                                  requirements=("FMT_DOC_REQUIRED_FEATURES_COMPLETE",))
REF_IN_INLINE = Rule("REF_IN_INLINE", Tier.SEMANTIC, Enforcement.DOCUMENT_ONLY, requirements=("FMT_ARCHIVE_NO_REF_IN_INLINE",))
REG_DATA_QREG_SIZE = Rule("REG_DATA_QREG_SIZE", Tier.SEMANTIC, Enforcement.DOCUMENT_ONLY,
                          requirements=("FMT_REG_DATA_QREG_SIZE",))
CSS_LOGICAL_PURITY = Rule("CSS_LOGICAL_PURITY", Tier.SEMANTIC, Enforcement.DOCUMENT_ONLY,
                          requirements=("FMT_CODE_CSS_LOGICAL_PURITY",))
STABILIZER_GENS_CODE_TYPE = Rule("STABILIZER_GENS_CODE_TYPE", Tier.SEMANTIC, Enforcement.DOCUMENT_ONLY,
                                 requirements=("FMT_CODE_STABILIZER_GENS_CODE_TYPE",))
GAUGE_GENS_CODE_TYPE = Rule("GAUGE_GENS_CODE_TYPE", Tier.SEMANTIC, Enforcement.DOCUMENT_ONLY,
                            requirements=("FMT_CODE_GAUGE_GENS_CODE_TYPE",))
DECODER_UNKNOWN_SLUG = Rule("DECODER_UNKNOWN_SLUG", Tier.SEMANTIC, Enforcement.DOCUMENT_ONLY,
                            requirements=("FMT_DECODER_SLUG_RECOGNIZED",))
DEST_BASIS_KEY = Rule("DEST_BASIS_KEY", Tier.SEMANTIC, Enforcement.DOCUMENT_ONLY,
                      requirements=("FMT_OP_DATA_MEASUREMENT_BASIS_KEY",))
MEAS_OBSERVABLE_FORMAT = Rule("MEAS_OBSERVABLE_FORMAT", Tier.SEMANTIC, Enforcement.DOCUMENT_ONLY,
                              requirements=("FMT_OP_OBSERVABLE_KEY_FORMAT",))
COMP_DEFAULT_REF = Rule("COMP_DEFAULT_REF", Tier.SEMANTIC, Enforcement.DOCUMENT_ONLY,
                        requirements=("FMT_OP_DEFAULT_VARIANT_REF",))
GATE_GROUP_WILDCARD_TIE = Rule("GATE_GROUP_WILDCARD_TIE", Tier.SEMANTIC, Enforcement.DOCUMENT_ONLY,
                               requirements=("FMT_OP_OPERAND_GROUP_WILDCARD_TIE",))
GATE_ID_ADAPTER_IMPLICIT = Rule("GATE_ID_ADAPTER_IMPLICIT", Tier.SEMANTIC, Enforcement.DOCUMENT_ONLY,
                                requirements=("FMT_OP_IDENTITY_GATE_ADAPTER_IMPLICIT",))
GATE_GROUP_WILDCARD_SHADOWED = Rule("GATE_GROUP_WILDCARD_SHADOWED", Tier.SEMANTIC, Enforcement.DOCUMENT_ONLY,
                                    requirements=("FMT_OP_OPERAND_GROUP_WILDCARD_NOT_SHADOWED",))
REG_INHERITED_REF_FLAVOR = Rule("REG_INHERITED_REF_FLAVOR", Tier.SEMANTIC, Enforcement.DOCUMENT_ONLY,
                                requirements=("FMT_OP_INHERITED_REGISTER_REF_FLAVOR_MATCH",))
REG_INHERITED_PURPOSE_OVERRIDE = Rule("REG_INHERITED_PURPOSE_OVERRIDE", Tier.SEMANTIC, Enforcement.DOCUMENT_ONLY,
                                      requirements=("FMT_OP_INHERITED_REGISTER_PURPOSE_NOT_OVERRIDDEN",))
QASM_PARSABILITY = Rule("QASM_PARSABILITY", Tier.SEMANTIC, Enforcement.DOCUMENT_ONLY, requirements=("FMT_OP_QASM_PARSABILITY",))
LAYOUT_PLACEMENT_REQUIRED = Rule("LAYOUT_PLACEMENT_REQUIRED", Tier.SEMANTIC, Enforcement.DOCUMENT_ONLY,
                                 requirements=("FMT_LAYOUT_PLACEMENT_EXPECTED_WITH_CELL_COMPLEX",))
ECC_DEFAULT_REF = Rule("ECC_DEFAULT_REF", Tier.SEMANTIC, Enforcement.DOCUMENT_ONLY,
                       requirements=("FMT_CYCLE_DEFAULT_VARIANT_REF",))
DECODER_REQUIRED_TAG = Rule("DECODER_REQUIRED_TAG", Tier.SEMANTIC, Enforcement.DOCUMENT_ONLY,
                            requirements=("FMT_DECODER_REQUIRED_TAG_PRESENT",))
DECODER_TAG_TYPE = Rule("DECODER_TAG_TYPE", Tier.SEMANTIC, Enforcement.DOCUMENT_ONLY,
                        requirements=("FMT_DECODER_TAG_VALUE_TYPE",))

# --- IO rules surfaced by the load pipeline ---
FILE_NOT_FOUND = Rule("FILE_NOT_FOUND", Tier.IO, Enforcement.LOAD_EXCEPTION)
QECX_MANIFEST_MISSING = Rule("QECX_MANIFEST_MISSING", Tier.IO, Enforcement.LOAD_EXCEPTION)
JSON_PARSE_ERROR = Rule("JSON_PARSE_ERROR", Tier.IO, Enforcement.LOAD_EXCEPTION)
QECX_BAD_ARCHIVE = Rule("QECX_BAD_ARCHIVE", Tier.IO, Enforcement.LOAD_EXCEPTION)
ARCHIVE_COMPLETENESS = Rule("ARCHIVE_COMPLETENESS", Tier.IO, Enforcement.LOAD_EXCEPTION)
ARCHIVE_REF_PARSE = Rule("ARCHIVE_REF_PARSE", Tier.IO, Enforcement.LOAD_EXCEPTION)


# Read-only live view over the registry; reflects every declaration above.
ALL_RULES: Mapping[str, Rule] = MappingProxyType(_REGISTRY)
