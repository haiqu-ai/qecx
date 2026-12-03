"""
__init__.py

Typed model classes for QECX documents.

Contents
--------
- PauliProductOperator: Endianness-typed wrapper for a single Pauli product over ``{I, X, Y, Z}``.
- CodeData: Nominal base shared by every algebraic code-data class.
- AsymmetricDistance: Separate X- and Z-distances for codes where d_X != d_Z.
- CSSCodeData: Algebraic surface for a CSS code.
- StabilizerCodeData: Algebraic surface for a general stabilizer code.
- SubsystemCSSCodeData: Algebraic surface for a subsystem CSS code.
- SubsystemStabilizerCodeData: Algebraic surface for a subsystem stabilizer code.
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
- OperationSet: Structural protocol shared by the per-type operation-set containers.
- StatePreparationSet: State-preparation variants grouped by target logical state.
- ResetSet: Reset variants grouped by target logical state.
- DataMeasurementSet: Data-measurement variants grouped by measurement basis.
- LogicalGateSet: Logical-gate variants addressed by gate name and operand signature.
- LogicalMeasurementSet: Logical-measurement variants addressed by observable and operand signature.
- SyndromeMeasurementSet: The single group of syndrome-measurement variants.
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
"""
from __future__ import annotations

from .code import (
    AsymmetricDistance,
    CodeData,
    CSSCodeData,
    StabilizerCodeData,
    SubsystemCSSCodeData,
    SubsystemStabilizerCodeData,
)
from .cycles import (
    ECCycleStep,
    ECCycleVariant,
)
from .decoders import (
    DecoderEntry,
    DecoderTag,
)
from .layout import (
    CellComplex,
    CellPlacement,
    CellType,
    CoordinatePlacement,
    Embedding,
    Face,
    QubitLayout,
)
from .metadata import (
    Properties,
    Reference,
)
from .operations import (
    DataMeasurementSet,
    DataMeasurementVariant,
    LogicalGateSet,
    LogicalGateVariant,
    LogicalMeasurementSet,
    LogicalMeasurementVariant,
    MeasurementBasis,
    Operand,
    OperationSet,
    OperationVariant,
    ResetSet,
    ResetVariant,
    StatePreparationSet,
    StatePreparationVariant,
    SyndromeMeasurementSet,
    SyndromeMeasurementVariant,
    VariantGroup,
)
from .parametric import (
    ParametricRef,
    ref,
    ScalarRef,
    SequenceRef,
)
from .primitives import PauliProductOperator
from .registers import (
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

# Curated public surface, in the conceptual order of the module's
# Contents listing above (primitives, code data, registers, operations,
# parametric references, cycles, decoders, bibliography, layout).
__all__ = [
    "PauliProductOperator",
    "CodeData",
    "AsymmetricDistance",
    "CSSCodeData",
    "StabilizerCodeData",
    "SubsystemCSSCodeData",
    "SubsystemStabilizerCodeData",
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
    "OperationSet",
    "StatePreparationSet",
    "ResetSet",
    "DataMeasurementSet",
    "LogicalGateSet",
    "LogicalMeasurementSet",
    "SyndromeMeasurementSet",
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
]
