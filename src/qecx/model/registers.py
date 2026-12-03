"""
registers.py

Register vocabulary for QECX documents.

Contents
--------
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
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum, StrEnum
from types import MappingProxyType

from beartype import beartype

from .._vocabulary import (
    RESERVED_DATA_QREG_KEY,
    TEMPLATE_ANCILLA_PURPOSES,
    TEMPLATE_CREG_PURPOSES,
)

# A register name is a portable identifier: a leading letter, then letters,
# digits, and underscores.
_REGISTER_NAME_PATTERN: re.Pattern[str] = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


def _validate_entry_keys(entries: Mapping[str, RegisterTemplateEntry], field_name: str) -> None:
    """Validate that every key of a template mapping equals its entry's name.

    Raises:
        ValueError: If a key differs from the ``name`` of the entry it
            holds.
    """
    for key, entry in entries.items():
        if key != entry.name:
            raise ValueError(
                f"{field_name} key {key!r} differs from its entry's name {entry.name!r}"
            )


def _validate_entry_purposes(
        entries: Mapping[str, RegisterTemplateEntry],
        allowed: frozenset[str],
        field_name: str) -> None:
    """Validate that every entry of a template mapping carries an admitted purpose.

    Raises:
        ValueError: If an entry's purpose is outside ``allowed``.
    """
    for entry in entries.values():
        if entry.purpose is not None and entry.purpose.value not in allowed:
            raise ValueError(
                f"{field_name} entry {entry.name!r} has purpose {entry.purpose!r}, "
                f"which is not valid here; allowed: {', '.join(sorted(allowed))}"
            )


class RegisterPurpose(Enum):
    """Role a physical register plays in the QEC protocol.

    LOGICAL_DATA        - encoded logical data.
    LOGICAL_MEASUREMENT - logical-measurement outcome.
    SYNDROME            - syndrome extraction.
    VERIFICATION        - fault-tolerance verification.
    FLAG                - flag-FT protocols.
    CAT                 - cat-state ancilla.
    MAGIC_STATE         - magic-state ancilla.
    TRANSVERSAL_READOUT - check readout holding one bit per block qubit read.
    CUSTOM              - extension-point for protocols outside the named families.
    """
    LOGICAL_DATA = "logical_data"
    LOGICAL_MEASUREMENT = "logical_measurement"
    SYNDROME = "syndrome"
    VERIFICATION = "verification"
    FLAG = "flag"
    CAT = "cat"
    MAGIC_STATE = "magic_state"
    TRANSVERSAL_READOUT = "transversal_readout"
    CUSTOM = "custom"


class RegisterScope(Enum):
    """Lifetime / location classification for a physical register.

    BLOCK   - persistent per block; lives inside Block.data_register, Block.ancilla_registers, or Block.classical_registers.
    GLOBAL  - persistent globally; lives inside the register state's global_ancilla_registers / global_classical_registers stores.
    SCRATCH - transient, created per operation invocation.
    OUTPUT  - dynamic, retained after the operation (e.g., syndrome outcomes).
    """
    BLOCK = "block"
    GLOBAL = "global"
    SCRATCH = "scratch"
    OUTPUT = "output"


class SyndromeSource(StrEnum):
    """Identifier of a source of checks a readout declaration names.

    Each member identifies a parity-check matrix or a stabilizer /
    gauge generator set whose rows a readout declaration names as
    checks.

    H_X                   - rows of the X-stabilizer check matrix of a CSS or subsystem-CSS code.
    H_Z                   - rows of the Z-stabilizer check matrix of a CSS or subsystem-CSS code.
    GAUGE_X               - rows of the X-gauge check matrix of a subsystem-CSS code.
    GAUGE_Z               - rows of the Z-gauge check matrix of a subsystem-CSS code.
    STABILIZER_GENERATORS - rows of the stabilizer-generator matrix of a stabilizer or subsystem-stabilizer code.
    GAUGE_GENERATORS      - rows of the gauge-generator matrix of a subsystem-stabilizer code.
    """
    H_X = "H_X"
    H_Z = "H_Z"
    GAUGE_X = "gauge_X"
    GAUGE_Z = "gauge_Z"
    STABILIZER_GENERATORS = "stabilizer_generators"
    GAUGE_GENERATORS = "gauge_generators"


class CheckFrame(StrEnum):
    """Moment of an operation at which a readout declaration names its checks.

    The frame fixes which checks the declared bits are values of, not
    where in the operation the bits are measured.

    ENTRY - the checks of the block as it enters the operation.
    EXIT  - the checks of the state the operation produces.
    """
    ENTRY = "entry"
    EXIT = "exit"


@beartype
@dataclass(frozen=True, slots=True)
class RegisterTemplateEntry:
    """One named register declaration with size and purpose metadata.

    An entry carries its name, size, and purpose metadata alone: whether
    it declares a per-block or a global register, and a quantum or a
    classical one, is determined by its structural location inside the
    containing :class:`RegisterTemplate`.

    Attributes:
        name (str): Register name. Matches the key under which the
            entry sits in its containing mapping, so a free-floating
            entry retains the name without the mapping context.
        size (int): Number of qubits or classical bits; at least 1.
        purpose (RegisterPurpose | None): Purpose
            classification of the declared register. ``None`` leaves
            the purpose unset.
        purpose_description (str | None): Free-form purpose
            description; consumers ignore it unless ``purpose`` is
            ``RegisterPurpose.CUSTOM``.
    """
    name: str
    size: int
    purpose: RegisterPurpose | None = None
    purpose_description: str | None = None

    def __post_init__(self) -> None:
        """Validate the size and the register name.

        Raises:
            ValueError: If ``size`` is less than 1.
            ValueError: If ``name`` does not match the register-name
                pattern ``^[A-Za-z][A-Za-z0-9_]*$`` (rule
                ``REG_NAME_PATTERN``).
        """
        if self.size < 1:
            raise ValueError(f"size must be at least 1, got {self.size}")
        if not _REGISTER_NAME_PATTERN.match(self.name):
            raise ValueError(
                f"name must match {_REGISTER_NAME_PATTERN.pattern}, got {self.name!r}"
            )


@beartype
@dataclass(frozen=True, slots=True)
class PerCodeBlockTemplate:
    """Register declarations instantiated once per code block.

    Each key of ``ancilla_qregs`` and ``cregs`` equals its entry's
    ``name``.

    Attributes:
        data_qreg (RegisterTemplateEntry): The reserved data-register
            declaration; every code block carries exactly one.
        ancilla_qregs (Mapping[str, RegisterTemplateEntry]): Name-keyed
            ancilla quantum-register declarations.
        cregs (Mapping[str, RegisterTemplateEntry]): Name-keyed
            classical-register declarations.
    """
    data_qreg: RegisterTemplateEntry
    ancilla_qregs: Mapping[str, RegisterTemplateEntry]
    cregs: Mapping[str, RegisterTemplateEntry]

    # Contains mapping fields: unhashable by value. Set explicitly so the
    # generated __hash__ does not shadow that with a call-time TypeError.
    __hash__ = None

    def __post_init__(self) -> None:
        """Freeze the mapping fields into read-only views.

        Raises:
            ValueError: If ``data_qreg`` is named other than
                ``"data_qreg"``.
            ValueError: If ``data_qreg`` carries a purpose that is
                neither absent nor ``RegisterPurpose.LOGICAL_DATA``.
            ValueError: If any key of ``ancilla_qregs`` or ``cregs`` differs
                from its entry's ``name``.
            ValueError: If an ``ancilla_qregs`` or ``cregs`` entry carries a
                purpose its register kind does not admit (rule
                ``REG_TEMPLATE_PURPOSE``).
        """
        if self.data_qreg.name != RESERVED_DATA_QREG_KEY:
            raise ValueError(
                f"data_qreg must be named {RESERVED_DATA_QREG_KEY!r}, "
                f"got {self.data_qreg.name!r}"
            )
        if self.data_qreg.purpose not in (None, RegisterPurpose.LOGICAL_DATA):
            raise ValueError(
                f"data_qreg purpose must be absent or "
                f"RegisterPurpose.LOGICAL_DATA, got {self.data_qreg.purpose!r}"
            )
        _validate_entry_keys(self.ancilla_qregs, "ancilla_qregs")
        _validate_entry_keys(self.cregs, "cregs")
        _validate_entry_purposes(self.ancilla_qregs, TEMPLATE_ANCILLA_PURPOSES, "ancilla_qregs")
        _validate_entry_purposes(self.cregs, TEMPLATE_CREG_PURPOSES, "cregs")
        object.__setattr__(self, "ancilla_qregs", MappingProxyType(dict(self.ancilla_qregs)))
        object.__setattr__(self, "cregs", MappingProxyType(dict(self.cregs)))


@beartype
@dataclass(frozen=True, slots=True)
class GlobalTemplate:
    """Register declarations shared across all code blocks.

    Each key of ``ancilla_qregs`` and ``cregs`` equals its entry's
    ``name``.

    Attributes:
        ancilla_qregs (Mapping[str, RegisterTemplateEntry]): Name-keyed
            shared ancilla quantum-register declarations. Defaults to
            an empty mapping.
        cregs (Mapping[str, RegisterTemplateEntry]): Name-keyed shared
            classical-register declarations. Defaults to an empty
            mapping.
    """
    ancilla_qregs: Mapping[str, RegisterTemplateEntry] = field(default_factory=dict)
    cregs: Mapping[str, RegisterTemplateEntry] = field(default_factory=dict)

    # Contains mapping fields: unhashable by value. Set explicitly so the
    # generated __hash__ does not shadow that with a call-time TypeError.
    __hash__ = None

    def __post_init__(self) -> None:
        """Freeze the mapping fields into read-only views.

        Raises:
            ValueError: If any key of ``ancilla_qregs`` or ``cregs`` differs
                from its entry's ``name``.
            ValueError: If an ``ancilla_qregs`` or ``cregs`` entry carries a
                purpose its register kind does not admit (rule
                ``REG_TEMPLATE_PURPOSE``).
        """
        _validate_entry_keys(self.ancilla_qregs, "ancilla_qregs")
        _validate_entry_keys(self.cregs, "cregs")
        _validate_entry_purposes(self.ancilla_qregs, TEMPLATE_ANCILLA_PURPOSES, "ancilla_qregs")
        _validate_entry_purposes(self.cregs, TEMPLATE_CREG_PURPOSES, "cregs")
        object.__setattr__(self, "ancilla_qregs", MappingProxyType(dict(self.ancilla_qregs)))
        object.__setattr__(self, "cregs", MappingProxyType(dict(self.cregs)))


@beartype
@dataclass(frozen=True, slots=True)
class RegisterTemplate:
    """Composite of the per-block and global register-declaration tiers.

    Across both tiers, each register mapping is keyed by its entry's
    ``name``.

    Attributes:
        per_code_block (PerCodeBlockTemplate): Declarations instantiated
            once per code block.
        globals (GlobalTemplate): Declarations shared across all code
            blocks.
    """
    per_code_block: PerCodeBlockTemplate
    globals: GlobalTemplate

    # Composes unhashable sub-templates: unhashable by value. Set explicitly
    # so the generated __hash__ does not shadow that with a call-time TypeError.
    __hash__ = None

    def __post_init__(self) -> None:
        """Validate that each register name is declared once across both tiers.

        Raises:
            ValueError: If a name is declared more than once across the
                data register and both tiers' ``ancilla_qregs`` and
                ``cregs``.
        """
        names = [self.per_code_block.data_qreg.name]
        for tier in (self.per_code_block, self.globals):
            names.extend(tier.ancilla_qregs)
            names.extend(tier.cregs)
        seen: set[str] = set()
        for name in names:
            if name in seen:
                raise ValueError(
                    f"register name {name!r} is declared more than once across the template tiers"
                )
            seen.add(name)


@beartype
@dataclass(frozen=True, slots=True)
class RegisterDecl:
    """Base class for register declarations attached to operation variant bodies.

    A declaration describes a register requirement by scope. Whether a
    declaration is quantum or classical is determined by which mapping
    on the owning variant body carries it, not by the declaration
    itself.

    Attributes:
        scope (RegisterScope): Lifetime / location classification of
            the declared register.
    """
    scope: RegisterScope


@beartype
@dataclass(frozen=True, slots=True)
class InheritedRegisterDecl(RegisterDecl):
    """Declaration referencing a canonical register template entry.

    The convenience properties ``size``, ``purpose``, and
    ``purpose_description`` read through to ``target``.

    Attributes:
        scope (RegisterScope): Lifetime / location classification of
            the referenced register. Either ``RegisterScope.BLOCK`` or
            ``RegisterScope.GLOBAL``.
        target (RegisterTemplateEntry): The referenced register
            declaration.
        block_index (int | None): Selection of the concrete block for
            block-scoped declarations used in multi-block operations;
            ``None`` elsewhere.
        size (int): Number of qubits or classical bits of ``target``.
        purpose (RegisterPurpose | None): Purpose
            classification of ``target``.
        purpose_description (str | None): Free-form purpose description
            of ``target``; consumers ignore it unless its purpose is
            ``RegisterPurpose.CUSTOM``.
    """
    target: RegisterTemplateEntry
    block_index: int | None = None

    @property
    def size(self) -> int:
        """Number of qubits or classical bits of ``target``."""
        return self.target.size

    @property
    def purpose(self) -> RegisterPurpose | None:
        """Purpose classification of ``target``."""
        return self.target.purpose

    @property
    def purpose_description(self) -> str | None:
        """Free-form purpose description of ``target``."""
        return self.target.purpose_description

    def __post_init__(self) -> None:
        """Validate that ``scope`` admits an inherited register.

        Raises:
            ValueError: If ``scope`` is neither ``RegisterScope.BLOCK``
                nor ``RegisterScope.GLOBAL``.
        """
        if self.scope not in (RegisterScope.BLOCK, RegisterScope.GLOBAL):
            raise ValueError(
                f"InheritedRegisterDecl scope must be RegisterScope.BLOCK or "
                f"RegisterScope.GLOBAL, got {self.scope!r}"
            )


@beartype
@dataclass(frozen=True, slots=True)
class DynamicRegisterDecl(RegisterDecl):
    """Declaration of a register allocated on demand at compile time.

    Attributes:
        scope (RegisterScope): Lifetime / location classification of
            the declared register. Either ``RegisterScope.SCRATCH`` or
            ``RegisterScope.OUTPUT``.
        size (int): Number of qubits or classical bits; at least 1.
        purpose (RegisterPurpose | None): Purpose
            classification of the declared register. ``None`` leaves
            the purpose unset.
        purpose_description (str | None): Free-form purpose
            description; consumers ignore it unless ``purpose`` is
            ``RegisterPurpose.CUSTOM``.
    """
    size: int
    purpose: RegisterPurpose | None = None
    purpose_description: str | None = None

    def __post_init__(self) -> None:
        """Validate ``size`` and ``scope``.

        Raises:
            ValueError: If ``size`` is less than 1.
            ValueError: If ``scope`` is neither
                ``RegisterScope.SCRATCH`` nor ``RegisterScope.OUTPUT``.
        """
        if self.scope not in (RegisterScope.SCRATCH, RegisterScope.OUTPUT):
            raise ValueError(
                f"DynamicRegisterDecl scope must be RegisterScope.SCRATCH or "
                f"RegisterScope.OUTPUT, got {self.scope!r}"
            )
        if self.size < 1:
            raise ValueError(f"size must be at least 1, got {self.size}")


@beartype
@dataclass(frozen=True, slots=True)
class SyndromeCregDecl:
    """Declaration of one syndrome classical register.

    Attributes:
        name (str): Name of the classical register whose bits hold
            the declared checks.
        source (SyndromeSource): Which check-matrix or generator family
            the syndrome bits capture.
        indices (tuple[int, ...] | None): Selection of rows or elements
            of ``source``; ``None`` means all rows or elements in
            natural order; sequence input is normalized to a tuple at
            construction.
        block_index (int | None): Operand block label of the block
            whose checks the register holds; ``None`` when the
            declaration names no block.
        frame (CheckFrame | None): Frame the checks are named in;
            ``None`` when the key is absent, the declaring variant's
            operation kind then supplying its default where it has one.
    """
    name: str
    source: SyndromeSource
    indices: Sequence[int] | None = None
    block_index: int | None = None
    frame: CheckFrame | None = None

    def __post_init__(self) -> None:
        """Normalize ``indices`` to a tuple."""
        if self.indices is not None:
            # object.__setattr__ bypasses the frozen-dataclass guard.
            object.__setattr__(self, "indices", tuple(self.indices))


@beartype
@dataclass(frozen=True, slots=True)
class TransversalReadoutCregDecl:
    """Declaration of checks read from one classical register holding one bit per block qubit.

    For each declared check, the parity of the register's bits over the
    check's support equals the check's value, whatever its Pauli on
    each qubit. For a gauge source, the claim holds for each set of
    declared rows whose product is a stabilizer, with that stabilizer's
    value. Several declarations may name one register, for example
    one per source of a readout in mixed bases.

    Attributes:
        name (str): Name of the classical register the declaration
            reads.
        source (SyndromeSource): Which check-matrix or generator family
            the declared checks belong to.
        indices (tuple[int, ...] | None): Selection of rows of
            ``source`` the declaration names, strictly increasing;
            ``None`` names every row; sequence input is normalized to a
            tuple at construction.
        qubits (tuple[int, ...] | None): Block qubit each register bit
            reads, bit ``i`` reading block qubit ``qubits[i]``, the
            entries distinct; ``None`` means bit ``i`` reads block qubit
            ``i``; sequence input is normalized to a tuple at
            construction.
        block_index (int | None): Operand block label of the block
            whose checks the register holds; ``None`` when the
            declaration names no block.
        frame (CheckFrame | None): Frame the checks are named in;
            ``None`` when the key is absent, the declaring variant's
            operation kind then supplying its default where it has one.
    """
    name: str
    source: SyndromeSource
    indices: Sequence[int] | None = None
    qubits: Sequence[int] | None = None
    block_index: int | None = None
    frame: CheckFrame | None = None

    def __post_init__(self) -> None:
        """Normalize ``indices`` and ``qubits`` to tuples and validate their shape.

        Raises:
            ValueError: If an entry of ``qubits`` repeats an earlier one
                (rule ``TRO_QUBITS_DISTINCT``).
            ValueError: If an entry of ``indices`` is not greater than the
                one before it (rule ``TRO_INDICES_ORDER``).
        """
        # object.__setattr__ bypasses the frozen-dataclass guard.
        if self.indices is not None:
            object.__setattr__(self, "indices", tuple(self.indices))
        if self.qubits is not None:
            object.__setattr__(self, "qubits", tuple(self.qubits))
        if self.qubits is not None and len(set(self.qubits)) != len(self.qubits):
            raise ValueError(f"qubits must be distinct, got {self.qubits}")
        if self.indices is not None and any(
                later <= earlier for earlier, later in zip(self.indices, self.indices[1:])):
            raise ValueError(f"indices must be strictly increasing, got {self.indices}")
