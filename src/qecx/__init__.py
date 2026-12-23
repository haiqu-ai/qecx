"""
__init__.py

QEC Exchange Format (QECX) package.

Provides validation, loading, viewing, authoring vocabulary, and writing
for the QEC Exchange Format.

Contents
--------
- CodeData: Nominal base shared by every algebraic code-data class.
- AsymmetricDistance: Separate X- and Z-distances for codes where d_X != d_Z.
- CSSCodeData: Algebraic surface for a CSS code.
- StabilizerCodeData: Algebraic surface for a general stabilizer code.
- SubsystemCSSCodeData: Algebraic surface for a subsystem CSS code.
- SubsystemStabilizerCodeData: Algebraic surface for a subsystem stabilizer code.
- PauliProductOperator: Endianness-typed wrapper for a single Pauli product over ``{I, X, Y, Z}``.
- RegisterPurpose: Role a physical register plays in the QEC protocol.
- RegisterScope: Lifetime / location classification for a physical register.
- SyndromeSource: Identifier of a source of checks a readout declaration names.
- CheckFrame: Moment of an operation at which a readout declaration names its checks.
- RegisterTemplateEntry: One named register declaration with size and purpose metadata.
- PerCodeBlockTemplate: Register declarations instantiated once per code block.
- GlobalTemplate: Register declarations shared across all code blocks.
- RegisterTemplate: Composite of the per-block and global declaration tiers.
- RegisterDecl: Base class for register declarations attached to operation variant bodies.
- InheritedRegisterDecl: Declaration referencing a canonical register template entry.
- DynamicRegisterDecl: Declaration of a register allocated on demand at compile time.
- SyndromeCregDecl: Declaration of one syndrome classical register.
- TransversalReadoutCregDecl: Declaration of checks read from one classical register
  holding one bit per block qubit.
- MeasurementBasis: Measurement basis for a whole-block data measurement (X / Y / Z).
- Operand: One logical-qubit argument of a logical operation.
- OperationVariant: Shared base of the six operation-variant kinds.
- StatePreparationVariant: State-preparation variant for one target logical state.
- ResetVariant: Reset variant for one target logical state.
- DataMeasurementVariant: Data-measurement variant for one measurement basis.
- LogicalGateVariant: Logical-gate variant for one gate and operand shape.
- LogicalMeasurementVariant: Logical-measurement variant for one observable and operand shape.
- SyndromeMeasurementVariant: Syndrome-measurement variant writing syndrome bits to output classical registers.
- VariantGroup: Frozen read view of one variant group.
- ParametricRef: Dot-notation reference to another field of the same
  document; extendable base of the reference-node family.
- ScalarRef: Parametric reference resolving to one value.
- SequenceRef: Parametric reference resolving to a list of values.
- ref: Entry point opening a reference chain anchored at a document section.
- ECCycleStep: One syndrome-measurement step of an error-correction cycle.
- ECCycleVariant: Named error-correction-cycle variant composing
  syndrome-measurement steps.
- DecoderTag: Per-detector tag assigning decoder metadata to syndrome bits.
- DecoderEntry: Declaration of one supported syndrome decoder with its
  parameters and tags.
- Reference: Bibliography entry with a stable citation key; compares all fields, hashes on the key.
- CellType: Cell-complex element type for register placements (vertex / edge / face).
- Face: Single face (2-cell) of a cell complex, with an optional color.
- CellComplex: Combinatorial cell complex of vertices, edges, and optional faces.
- Embedding: Geometric embedding of a cell complex into Euclidean space.
- CellPlacement: Register placement on cell-complex elements.
- CoordinatePlacement: Register placement at explicit coordinates.
- QubitLayout: Spatial layout of the code: descriptive labels, geometry, and
  register placements.
- Properties: Document provenance metadata with free-form extras.
- QECXDocument: Single mutable, typed representation of a QECX document:
  reader classmethods, frozen-graph accessors, registration and editing
  methods, document-validation points, and persistence.
- qecx_creator: Return the creator stamp for saved documents (producing tool
  and version), resolved lazily at call time.
- load_qecx: Load a QECX file and return a ``QECXFile``.
- dump_qecx: Write a ``QECXDocument`` to a path or binary stream, as inline
  JSON text or a ZIP archive.
- QECXFile: Dataclass wrapper around a resolved document with read-only
  accessors; obtain a viewer via ``QECXFile.view()``.
- validate_qecx: Validate an already-parsed QECX document.
- validate_qecx_file: Load and validate a QECX file from disk.
- QECXSemanticValidator: Two-pass validator class (schema + semantic).
- ValidationError: Dataclass representing a single validation finding.
- DecoderConfigValidator: ABC for decoder-specific ``decoder_config`` validation.
- CURRENT_QECX_VERSION: The current QECX exchange format version string.
- minimum_version: Return the lowest format version that covers every format feature
  a serialised document uses.
- required_features: Return the names of the must-understand format features a
  serialised document uses.
- QECXViewer: Display surface for a QECXFile; terminal summary, Jupyter HTML,
  Qiskit circuit rendering, layout drawing.
- ViewerConfig: Render-tuning fields (mode, scales, thresholds).
- DEFAULT_VIEWER_CONFIG: Module-level mutable singleton; new viewers carry a copy.
- QECXError: Base for all qecx domain errors.
- QECXLoadError: Raised when a QECX file cannot be parsed or resolved.
- QECXValidatorError: Raised when the validator machinery itself cannot run
  (distinct from ``ValidationError`` findings, which are returned not raised).
- QECXValidationFailedError: Raised when validation ran and produced one or
  more ``error``-severity findings (e.g. by ``load_qecx`` under the
  default ``validate=True``).
- QECXAuthoringError: Raised when a document-authoring step cannot be applied
  (add-time document-consistency failure or build-time incompleteness).
- examples: Example QECX files distributed with the package, listed by
  ``examples.names()`` and resolved by ``examples.path(name)``.
"""
from __future__ import annotations

from .model import (
    AsymmetricDistance,
    CellComplex,
    CellPlacement,
    CellType,
    CheckFrame,
    CodeData,
    CoordinatePlacement,
    CSSCodeData,
    DataMeasurementVariant,
    DecoderEntry,
    DecoderTag,
    DynamicRegisterDecl,
    ECCycleStep,
    ECCycleVariant,
    Embedding,
    Face,
    GlobalTemplate,
    InheritedRegisterDecl,
    LogicalGateVariant,
    LogicalMeasurementVariant,
    MeasurementBasis,
    Operand,
    OperationVariant,
    ParametricRef,
    PauliProductOperator,
    PerCodeBlockTemplate,
    Properties,
    QubitLayout,
    ref,
    Reference,
    RegisterDecl,
    RegisterPurpose,
    RegisterScope,
    RegisterTemplate,
    RegisterTemplateEntry,
    ResetVariant,
    ScalarRef,
    SequenceRef,
    StabilizerCodeData,
    StatePreparationVariant,
    SubsystemCSSCodeData,
    SubsystemStabilizerCodeData,
    SyndromeCregDecl,
    SyndromeMeasurementVariant,
    SyndromeSource,
    TransversalReadoutCregDecl,
    VariantGroup,
)
from .document import QECXDocument, qecx_creator
from .io.loader import load_qecx
from .io.writer import dump_qecx
from .qecx_file import QECXFile
from .validation.validator import (
    validate_qecx,
    validate_qecx_file,
    QECXSemanticValidator,
    ValidationError,
    CURRENT_QECX_VERSION,
)
from .validation.decoder_validators import DecoderConfigValidator
from .validation.features import minimum_version, required_features
from .viewer import QECXViewer, ViewerConfig, DEFAULT_VIEWER_CONFIG
from .exceptions import (
    QECXError,
    QECXLoadError,
    QECXValidatorError,
    QECXValidationFailedError,
    QECXAuthoringError,
)
from . import examples

__all__ = [
    # Code data
    "CodeData",
    "AsymmetricDistance",
    "CSSCodeData",
    "StabilizerCodeData",
    "SubsystemCSSCodeData",
    "SubsystemStabilizerCodeData",
    "PauliProductOperator",
    # Register vocabulary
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
    # Operation variants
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
    # Parametric references
    "ParametricRef",
    "ScalarRef",
    "SequenceRef",
    "ref",
    # Cycles and decoders
    "ECCycleStep",
    "ECCycleVariant",
    "DecoderTag",
    "DecoderEntry",
    # Bibliography, layout, and properties
    "Reference",
    "CellType",
    "Face",
    "CellComplex",
    "Embedding",
    "CellPlacement",
    "CoordinatePlacement",
    "QubitLayout",
    "Properties",
    # Document
    "QECXDocument",
    "qecx_creator",
    # IO
    "load_qecx",
    "dump_qecx",
    "QECXFile",
    # Validation
    "validate_qecx",
    "validate_qecx_file",
    "QECXSemanticValidator",
    "ValidationError",
    "DecoderConfigValidator",
    "CURRENT_QECX_VERSION",
    "minimum_version",
    "required_features",
    # Viewer
    "QECXViewer",
    "ViewerConfig",
    "DEFAULT_VIEWER_CONFIG",
    # Exceptions
    "QECXError",
    "QECXLoadError",
    "QECXValidatorError",
    "QECXValidationFailedError",
    "QECXAuthoringError",
    # Example files
    "examples",
]
