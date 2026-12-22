"""
test_public_api.py

Public-API stability tests for qecx (locks ``__all__`` membership and
ordering of the package and of its public helper modules).
"""
from __future__ import annotations

import qecx as qecx_pkg
import qecx.algebra
import qecx.examples
import qecx.model.markers


# Duplicated on purpose -- this tuple is the pinned contract; do not refactor to import from the source.
EXPECTED_ALL: tuple[str, ...] = (
    "CodeData",
    "AsymmetricDistance",
    "CSSCodeData",
    "StabilizerCodeData",
    "SubsystemCSSCodeData",
    "SubsystemStabilizerCodeData",
    "PauliProductOperator",
    "RegisterPurpose",
    "RegisterScope",
    "SyndromeSource",
    "CheckFrame",
    "RegisterTemplateEntry",
    "PerCodeBlockTemplate",
    "GlobalTemplate",
    "RegisterTemplate",
    "RegisterDecl",
    "InheritedRegisterDecl",
    "DynamicRegisterDecl",
    "SyndromeCregDecl",
    "TransversalReadoutCregDecl",
    "MeasurementBasis",
    "Operand",
    "OperationVariant",
    "StatePreparationVariant",
    "ResetVariant",
    "DataMeasurementVariant",
    "LogicalGateVariant",
    "LogicalMeasurementVariant",
    "SyndromeMeasurementVariant",
    "VariantGroup",
    "ParametricRef",
    "ScalarRef",
    "SequenceRef",
    "ref",
    "ECCycleStep",
    "ECCycleVariant",
    "DecoderTag",
    "DecoderEntry",
    "Reference",
    "CellType",
    "Face",
    "CellComplex",
    "Embedding",
    "CellPlacement",
    "CoordinatePlacement",
    "QubitLayout",
    "Properties",
    "QECXDocument",
    "qecx_creator",
    "load_qecx",
    "dump_qecx",
    "QECXFile",
    "validate_qecx",
    "validate_qecx_file",
    "QECXSemanticValidator",
    "ValidationError",
    "DecoderConfigValidator",
    "CURRENT_QECX_VERSION",
    "minimum_version",
    "required_features",
    "QECXViewer",
    "ViewerConfig",
    "DEFAULT_VIEWER_CONFIG",
    "QECXError",
    "QECXLoadError",
    "QECXValidatorError",
    "QECXValidationFailedError",
    "QECXAuthoringError",
    "examples",
)


def test_all_equals_expected_tuple() -> None:
    # Compare as tuples to catch both membership and ordering drift.
    # Ordering is part of the contract here because docs and __init__
    # narrative list symbols in a deliberate grouping (code data,
    # register vocabulary, operation variants, parametric references,
    # cycles and decoders, bibliography, layout, and properties, document,
    # io, validation, viewer, exceptions, example files).
    assert tuple(qecx_pkg.__all__) == EXPECTED_ALL


# Pinned contract for ``qecx.algebra``; duplicated on purpose, as above.
EXPECTED_ALGEBRA_ALL: tuple[str, ...] = (
    "paulis_to_symplectic",
    "symplectic_to_paulis",
    "binary_rows_to_paulis",
    "gf2_rref",
    "gf2_left_null_space",
    "gf2_solve_left",
    "gf2_symplectic_inner_product",
)


# Pinned contract for ``qecx.examples``; duplicated on purpose, as above.
EXPECTED_EXAMPLES_ALL: tuple[str, ...] = (
    "names",
    "path",
)


# Pinned contract for ``qecx.model.markers``; duplicated on purpose, as above.
EXPECTED_MARKERS_ALL: tuple[str, ...] = (
    "DataMeasVariant",
    "LogicalGateVariant",
    "LogicalMeasVariant",
    "ResetVariant",
    "StatePrepVariant",
    "SyndromeMeasVariant",
)


def test_algebra_all_equals_expected_tuple() -> None:
    assert tuple(qecx.algebra.__all__) == EXPECTED_ALGEBRA_ALL


def test_examples_all_equals_expected_tuple() -> None:
    assert tuple(qecx.examples.__all__) == EXPECTED_EXAMPLES_ALL


def test_markers_all_equals_expected_tuple() -> None:
    assert tuple(qecx.model.markers.__all__) == EXPECTED_MARKERS_ALL
