"""
layout.py

Qubit-layout vocabulary for QECX documents.

Contents
--------
- CellType: Cell-complex element type for register placements
  (vertex / edge / face).
- Face: Single face (2-cell) of a cell complex, with an optional color.
- CellComplex: Combinatorial cell complex of vertices, edges, and optional
  faces.
- Embedding: Geometric embedding of a cell complex into Euclidean space.
- CellPlacement: Register placement on cell-complex elements.
- CoordinatePlacement: Register placement at explicit coordinates.
- QubitLayout: Spatial layout of the code: descriptive labels, geometry, and
  register placements.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType

from beartype import beartype

from .registers import RegisterTemplateEntry


def _as_float_tuples(coordinates: Sequence[Sequence[float | int]]) -> tuple[tuple[float, ...], ...]:
    """Return the coordinate sequence as tuples of floats."""
    return tuple(tuple(float(value) for value in coordinate) for coordinate in coordinates)


class CellType(StrEnum):
    """Cell-complex element type a register placement maps onto.

    VERTEX - 0-cells; placement indices address vertices.
    EDGE   - 1-cells; placement indices address positions in the edge tuple.
    FACE   - 2-cells; placement indices address positions in the face tuple.

    Wherever an API accepts this enum, the member value string is
    accepted interchangeably, matched case-sensitively (``"vertex"``,
    ``"edge"``, ``"face"``).
    """
    VERTEX = "vertex"
    EDGE = "edge"
    FACE = "face"


@beartype
@dataclass(frozen=True, slots=True)
class Face:
    """Single face (2-cell) of a cell complex.

    Attributes:
        vertices (tuple[int, ...]): Ordered vertex indices forming the
            face boundary; sequence input is normalized to a tuple at
            construction.
        color (int | None): Coloring assignment (e.g. ``0``/``1``/``2``
            for a 3-coloring).
    """
    vertices: Sequence[int]
    color: int | None = None

    def __post_init__(self) -> None:
        """Normalize ``vertices`` to a tuple and validate the boundary.

        Raises:
            ValueError: If ``vertices`` has fewer than three entries or
                contains a negative index, or if ``color`` is negative.
        """
        # object.__setattr__ bypasses the frozen-dataclass guard.
        object.__setattr__(self, "vertices", tuple(self.vertices))
        if len(self.vertices) < 3:
            raise ValueError(
                f"vertices must have at least three entries, got {len(self.vertices)}"
            )
        for vertex in self.vertices:
            if vertex < 0:
                raise ValueError(f"vertex indices must be non-negative, got {vertex}")
        if self.color is not None and self.color < 0:
            raise ValueError(f"color must be non-negative, got {self.color}")


@beartype
@dataclass(frozen=True, slots=True)
class CellComplex:
    """Pure combinatorial cell complex: vertices, edges, and optional faces.

    Vertices are 0-cells addressed by index in ``[0, num_vertices)``;
    edges are 1-cells given as pairs of vertex indices; faces
    are 2-cells. Edge and face indices are positions in the respective
    tuples. Without faces the structure degenerates to a graph.

    Attributes:
        num_vertices (int): Total number of vertices (0-cells).
        edges (tuple[tuple[int, int], ...]): Vertex-index pairs, each
            defining an edge (1-cell); sequence input is normalized to
            tuples at construction.
        faces (tuple[Face, ...]): Face (2-cell) definitions; sequence
            input is normalized to a tuple at construction.
    """
    num_vertices: int
    edges: Sequence[Sequence[int]]
    faces: Sequence[Face] = ()

    def __post_init__(self) -> None:
        """Normalize ``edges`` and ``faces`` to tuples and validate index ranges.

        Raises:
            ValueError: If ``num_vertices`` is smaller than one, if any
                edge does not consist of exactly two endpoints, or if
                any edge endpoint or face vertex falls outside
                ``[0, num_vertices)``.
        """
        object.__setattr__(self, "edges", tuple(tuple(edge) for edge in self.edges))
        object.__setattr__(self, "faces", tuple(self.faces))
        if self.num_vertices < 1:
            raise ValueError(f"num_vertices must be at least 1, got {self.num_vertices}")
        for edge in self.edges:
            if len(edge) != 2:
                raise ValueError(f"each edge must have exactly two endpoints, got {edge}")
            for vertex in edge:
                if not 0 <= vertex < self.num_vertices:
                    raise ValueError(
                        f"edge endpoint {vertex} is outside [0, {self.num_vertices})"
                    )
        for face in self.faces:
            for vertex in face.vertices:
                if vertex >= self.num_vertices:
                    raise ValueError(
                        f"face vertex {vertex} is outside [0, {self.num_vertices})"
                    )


@beartype
@dataclass(frozen=True, slots=True)
class Embedding:
    """Geometric embedding of a cell complex into Euclidean space.

    Carries one coordinate tuple per vertex, in vertex-index order.

    Attributes:
        dimension (int): Embedding-space dimension; every coordinate
            tuple has exactly this length.
        coordinate_type (str): Coordinate system, free-form (e.g.
            ``"cartesian"``, ``"lattice_units"``).
        vertex_coordinates (tuple[tuple[float, ...], ...]): One
            coordinate tuple per vertex; sequence input is normalized
            to tuples of floats at construction.
    """
    dimension: int
    coordinate_type: str
    vertex_coordinates: Sequence[Sequence[float | int]]

    def __post_init__(self) -> None:
        """Normalize ``vertex_coordinates`` to tuples of floats and validate lengths.

        Raises:
            ValueError: If ``dimension`` is smaller than one, or if any
                coordinate tuple's length differs from ``dimension``.
        """
        object.__setattr__(self, "vertex_coordinates", _as_float_tuples(self.vertex_coordinates))
        if self.dimension < 1:
            raise ValueError(f"dimension must be at least 1, got {self.dimension}")
        for coordinate in self.vertex_coordinates:
            if len(coordinate) != self.dimension:
                raise ValueError(
                    f"coordinate tuple {coordinate} has {len(coordinate)} entries "
                    f"but dimension is {self.dimension}"
                )


@beartype
@dataclass(frozen=True, slots=True)
class CellPlacement:
    """Register placement on cell-complex elements.

    Entry ``mapping[i]`` is the index of the element carrying qubit
    ``i`` of the placed register: vertex indices for
    ``CellType.VERTEX``, positions in the edge tuple for
    ``CellType.EDGE``, positions in the face tuple for
    ``CellType.FACE``. Geometric positions are not stored; they derive
    from the cell complex and its embedding.

    Attributes:
        cell (CellType): Type of cell-complex element the register is
            placed on; a string given at construction is normalized to
            the member with that value.
        mapping (tuple[int, ...]): Element index per register qubit;
            sequence input is normalized to a tuple at construction.
    """
    cell: CellType | str
    mapping: Sequence[int]

    def __post_init__(self) -> None:
        """Normalize ``cell`` to a ``CellType`` member and ``mapping`` to a tuple.

        Raises:
            ValueError: If ``cell`` is a string that does not match a
                ``CellType`` member value, or if any mapping index is
                negative.
        """
        try:
            cell = CellType(self.cell)
        except ValueError as exc:
            raise ValueError(
                f"cell must match a CellType member value, got {self.cell!r}"
            ) from exc
        object.__setattr__(self, "cell", cell)
        object.__setattr__(self, "mapping", tuple(self.mapping))
        for index in self.mapping:
            if index < 0:
                raise ValueError(f"mapping indices must be non-negative, got {index}")


@beartype
@dataclass(frozen=True, slots=True)
class CoordinatePlacement:
    """Register placement at explicit coordinates, off the cell complex.

    Entry ``coordinates[i]`` is the coordinate tuple of qubit ``i`` of
    the placed register. All coordinate tuples share one length.

    Attributes:
        coordinates (tuple[tuple[float, ...], ...]): One coordinate
            tuple per register qubit; sequence input is normalized to
            tuples of floats at construction.
    """
    coordinates: Sequence[Sequence[float | int]]

    def __post_init__(self) -> None:
        """Normalize ``coordinates`` to tuples of floats and validate arity.

        Raises:
            ValueError: If the coordinate tuples do not all have the
                same length.
        """
        object.__setattr__(self, "coordinates", _as_float_tuples(self.coordinates))
        lengths = {len(coordinate) for coordinate in self.coordinates}
        if len(lengths) > 1:
            raise ValueError(
                f"coordinate tuples must share one length, got lengths {sorted(lengths)}"
            )


def _validate_cell_placement(
        entry: RegisterTemplateEntry, placement: CellPlacement,
        cell_complex: CellComplex | None) -> None:
    """Validate one cell placement against its register entry and the cell complex.

    Raises:
        ValueError: If ``cell_complex`` is absent, if the mapping
            length differs from the entry's ``size``, if the complex
            declares no faces for a face placement, or if an index is
            out of range for the placement's cell type.
    """
    if cell_complex is None:
        raise ValueError(
            f"register {entry.name!r} uses a cell placement but cell_complex is absent"
        )
    if len(placement.mapping) != entry.size:
        raise ValueError(
            f"mapping of register {entry.name!r} has {len(placement.mapping)} entries "
            f"but the register has size {entry.size}"
        )
    if placement.cell is CellType.VERTEX:
        limit = cell_complex.num_vertices
    elif placement.cell is CellType.EDGE:
        limit = len(cell_complex.edges)
    else:
        limit = len(cell_complex.faces)
        if limit == 0:
            raise ValueError(
                f"register {entry.name!r} is face-placed but cell_complex declares no faces"
            )
    for index in placement.mapping:
        if index >= limit:
            raise ValueError(
                f"{placement.cell.value} index {index} of register {entry.name!r} "
                f"is out of range for the cell complex ({limit} cells)"
            )


def _validate_coordinate_placement(
        entry: RegisterTemplateEntry, placement: CoordinatePlacement,
        embedding: Embedding | None) -> None:
    """Validate one coordinate placement against its register entry and the embedding.

    Raises:
        ValueError: If the number of coordinate tuples differs from the
            entry's ``size``, or if a tuple's length differs from the
            embedding's ``dimension``.
    """
    if len(placement.coordinates) != entry.size:
        raise ValueError(
            f"coordinates of register {entry.name!r} hold {len(placement.coordinates)} "
            f"tuples but the register has size {entry.size}"
        )
    if embedding is None:
        return
    for coordinate in placement.coordinates:
        if len(coordinate) != embedding.dimension:
            raise ValueError(
                f"coordinate tuple {coordinate} of register {entry.name!r} has "
                f"{len(coordinate)} entries but the embedding dimension is "
                f"{embedding.dimension}"
            )


@beartype
@dataclass(frozen=True, kw_only=True, slots=True)
class QubitLayout:
    """Spatial layout of the code: descriptive labels, geometry, and register placements.

    Carries the code's spatial structure: free-form tiling and
    topology labels, the combinatorial cell complex, its geometric
    embedding, and where each placed register's qubits sit. Every
    field is optional; a layout may carry only descriptive labels, or
    only coordinate placements without any cell complex.

    Attributes:
        tiling_type (str | None): Tiling or tessellation label (e.g.
            ``"square"``, ``"4.8.8"``); free-form.
        topology (str | None): Manifold topology label (e.g.
            ``"planar"``, ``"torus"``); free-form.
        cell_complex (CellComplex | None): Combinatorial cell complex
            of the layout.
        embedding (Embedding | None): Geometric embedding of
            ``cell_complex``; requires ``cell_complex``.
        qubit_placement (Mapping[RegisterTemplateEntry, CellPlacement | CoordinatePlacement]):
            One placement per placed register, keyed by the live
            template entry object; each key must be a registered
            template entry of the owning document, checked at document
            registration. Defaults to an empty mapping.
    """
    tiling_type: str | None = None
    topology: str | None = None
    cell_complex: CellComplex | None = None
    embedding: Embedding | None = None
    qubit_placement: Mapping[RegisterTemplateEntry, CellPlacement | CoordinatePlacement] = field(default_factory=dict)

    # Contains a mapping field: unhashable by value. Set explicitly so the
    # generated __hash__ does not shadow that with a call-time TypeError.
    __hash__ = None

    def __post_init__(self) -> None:
        """Freeze ``qubit_placement`` and validate cross-field consistency of geometry and placements.

        ``qubit_placement`` is frozen into a ``MappingProxyType`` view at
        construction.

        Raises:
            ValueError: If ``embedding`` is set without
                ``cell_complex`` (rule ``LAYOUT_EMBED_REQUIRES_CC``);
                if a cell placement appears while ``cell_complex`` is
                absent (rule ``LAYOUT_PLACEMENT_CELL_REQUIRES_CC``); if
                the embedding's number of coordinate tuples differs
                from the complex's ``num_vertices`` (rule
                ``LAYOUT_EMBED_COORD_COUNT``); if a cell placement's
                number of mapping entries differs from its entry's
                ``size`` (rule ``LAYOUT_PLACEMENT_MAPPING_LEN``); if a
                coordinate placement's number of coordinate tuples
                differs from its entry's ``size``; if a cell
                placement's index is out of range for its cell type in
                ``cell_complex`` (rules
                ``LAYOUT_PLACEMENT_VERTEX_RANGE``,
                ``LAYOUT_PLACEMENT_EDGE_RANGE``, and
                ``LAYOUT_PLACEMENT_FACE_RANGE``); if a face placement
                appears while ``cell_complex`` declares no faces (rule
                ``LAYOUT_PLACEMENT_FACE_REQUIRED``); or if a
                coordinate placement's tuple length differs from the
                embedding's ``dimension`` when ``embedding`` is set
                (rule ``LAYOUT_PLACEMENT_COORD_DIM``).
        """
        object.__setattr__(self, "qubit_placement", MappingProxyType(dict(self.qubit_placement)))
        if self.embedding is not None:
            if self.cell_complex is None:
                raise ValueError("embedding is set but cell_complex is absent")
            if len(self.embedding.vertex_coordinates) != self.cell_complex.num_vertices:
                raise ValueError(
                    f"embedding holds {len(self.embedding.vertex_coordinates)} coordinate "
                    f"tuples but the cell complex has {self.cell_complex.num_vertices} vertices"
                )
        for entry, placement in self.qubit_placement.items():
            if isinstance(placement, CellPlacement):
                _validate_cell_placement(entry, placement, self.cell_complex)
            else:
                _validate_coordinate_placement(entry, placement, self.embedding)
