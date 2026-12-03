"""Construction contracts for the qubit-layout vocabulary.

Geometry shapes mirror the cell complex, embedding, and placements of
the ``color_488_d5.qecx`` fixture; a minimal triangle stands in for its
lattice.
"""
from __future__ import annotations

import pytest

from qecx.model import (
    CellComplex,
    CellPlacement,
    CellType,
    CoordinatePlacement,
    Embedding,
    Face,
    QubitLayout,
    RegisterPurpose,
    RegisterTemplateEntry,
)

from .conftest import assert_construction_engine_agreement

_LAYOUT_EMBED_REQUIRES_CC = "LAYOUT_EMBED_REQUIRES_CC"
_LAYOUT_PLACEMENT_CELL_REQUIRES_CC = "LAYOUT_PLACEMENT_CELL_REQUIRES_CC"
_LAYOUT_EMBED_COORD_COUNT = "LAYOUT_EMBED_COORD_COUNT"
_LAYOUT_PLACEMENT_MAPPING_LEN = "LAYOUT_PLACEMENT_MAPPING_LEN"
_LAYOUT_PLACEMENT_COORD_COUNT = "LAYOUT_PLACEMENT_COORD_COUNT"
_LAYOUT_PLACEMENT_VERTEX_RANGE = "LAYOUT_PLACEMENT_VERTEX_RANGE"
_LAYOUT_PLACEMENT_EDGE_RANGE = "LAYOUT_PLACEMENT_EDGE_RANGE"
_LAYOUT_PLACEMENT_FACE_RANGE = "LAYOUT_PLACEMENT_FACE_RANGE"
_LAYOUT_PLACEMENT_FACE_REQUIRED = "LAYOUT_PLACEMENT_FACE_REQUIRED"
_LAYOUT_PLACEMENT_COORD_DIM = "LAYOUT_PLACEMENT_COORD_DIM"


def _triangle_complex(*, with_face: bool = False) -> CellComplex:
    """A three-vertex triangle (three edges), optionally carrying one face."""
    faces = [Face(vertices=(0, 1, 2))] if with_face else ()
    return CellComplex(num_vertices=3, edges=[(0, 1), (1, 2), (2, 0)], faces=faces)


def _entry(name: str, size: int) -> RegisterTemplateEntry:
    """A logical-data register-template entry of width ``size`` (a placement key)."""
    return RegisterTemplateEntry(name, size, RegisterPurpose.LOGICAL_DATA)


# ---------------------------------------------------------------------------
# CellType (string form)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("member", list(CellType), ids=lambda member: member.name)
def test_cell_type_prints_as_its_value(member: CellType) -> None:
    """``str()`` and f-string formatting of a cell type give its value."""
    assert str(member) == member.value
    assert f"{member}" == member.value


# ---------------------------------------------------------------------------
# Face
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"vertices": (0, 1)}, id="fewer_than_three_vertices"),
        pytest.param({"vertices": (0, 1, -1)}, id="negative_vertex"),
        pytest.param({"vertices": (0, 1, 2), "color": -1}, id="negative_color"),
    ],
)
def test_face_rejects_malformed_boundary(kwargs: dict) -> None:
    """A short boundary, a negative vertex, or a negative color is rejected with ``ValueError``."""
    with pytest.raises(ValueError):
        Face(**kwargs)


def test_face_accepts_triangle() -> None:
    """A three-vertex boundary constructs a ``Face``, normalizing vertices to a tuple with no color."""
    face = Face(vertices=[0, 1, 2])
    assert face.vertices == (0, 1, 2) and face.color is None


# ---------------------------------------------------------------------------
# CellComplex
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"num_vertices": 0, "edges": ()}, id="no_vertices"),
        pytest.param({"num_vertices": 3, "edges": [(0, 1, 2)]}, id="edge_not_a_pair"),
        pytest.param({"num_vertices": 2, "edges": [(0, 5)]}, id="endpoint_out_of_range"),
    ],
)
def test_cell_complex_rejects_bad_indices(kwargs: dict) -> None:
    """A missing vertex, a non-pair edge, or an out-of-range endpoint is rejected with ``ValueError``."""
    with pytest.raises(ValueError):
        CellComplex(**kwargs)


def test_cell_complex_accepts_triangle_graph() -> None:
    """A three-vertex triangle constructs a ``CellComplex``, normalizing edges to tuples with no faces."""
    complex_ = CellComplex(num_vertices=3, edges=[[0, 1], [1, 2], [2, 0]])
    assert complex_.edges == ((0, 1), (1, 2), (2, 0)) and complex_.faces == ()


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param(
            {"dimension": 0, "coordinate_type": "cartesian", "vertex_coordinates": ()},
            id="non_positive_dimension"),
        pytest.param(
            {"dimension": 2, "coordinate_type": "cartesian",
             "vertex_coordinates": [(0, 0), (1, 0, 0)]},
            id="coordinate_length_mismatch"),
    ],
)
def test_embedding_rejects_dimension_mismatch(kwargs: dict) -> None:
    """A non-positive dimension or an off-dimension coordinate tuple is rejected with ``ValueError``."""
    with pytest.raises(ValueError):
        Embedding(**kwargs)


def test_embedding_accepts_matching_coordinates() -> None:
    """Coordinate tuples of the declared dimension construct an ``Embedding``, normalized to tuples of floats."""
    embedding = Embedding(
        dimension=2, coordinate_type="cartesian",
        vertex_coordinates=[(0, 0), (1, 0), (0, 1)])
    assert embedding.vertex_coordinates == ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))


# ---------------------------------------------------------------------------
# CellPlacement
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"cell": "not_a_cell", "mapping": (0,)}, id="unknown_cell_string"),
        pytest.param({"cell": CellType.VERTEX, "mapping": (-1,)}, id="negative_index"),
    ],
)
def test_cell_placement_rejects_bad_cell_or_index(kwargs: dict) -> None:
    """An unknown cell string or a negative mapping index is rejected with ``ValueError``."""
    with pytest.raises(ValueError):
        CellPlacement(**kwargs)


def test_cell_placement_accepts_vertex_mapping() -> None:
    """A ``"vertex"`` string normalizes to ``CellType.VERTEX`` and the mapping to a tuple."""
    placement = CellPlacement(cell="vertex", mapping=[0, 1])
    assert placement.cell is CellType.VERTEX
    assert placement.mapping == (0, 1)


# ---------------------------------------------------------------------------
# CoordinatePlacement
# ---------------------------------------------------------------------------


def test_coordinate_placement_rejects_ragged_coordinates() -> None:
    """Coordinate tuples of differing length are rejected with ``ValueError``."""
    with pytest.raises(ValueError):
        CoordinatePlacement(coordinates=[(0, 0), (1, 0, 0)])


def test_coordinate_placement_accepts_uniform_coordinates() -> None:
    """Coordinate tuples of one shared length construct a ``CoordinatePlacement``, normalized to tuples of floats."""
    placement = CoordinatePlacement(coordinates=[[0, 0], [1, 0]])
    assert placement.coordinates == ((0.0, 0.0), (1.0, 0.0))


# ---------------------------------------------------------------------------
# QubitLayout
# ---------------------------------------------------------------------------


def test_qubit_layout_rejects_embedding_without_cell_complex(color_code_qecx_dict: dict) -> None:
    """An embedding without a cell complex is rejected, agreeing with LAYOUT_EMBED_REQUIRES_CC."""
    def build_bad() -> QubitLayout:
        embedding = Embedding(
            dimension=2, coordinate_type="cartesian",
            vertex_coordinates=[(0, 0), (1, 0), (0, 1)])
        return QubitLayout(embedding=embedding, cell_complex=None)

    def mutate(d: dict) -> None:
        # Drop the cell complex the embedding needs; also drop the placements
        # and the decoder config that reference this layout, to isolate the rule.
        del d["qubit_layout"]["cell_complex"]
        del d["qubit_layout"]["qubit_placement"]
        del d["decoder_config"]

    assert_construction_engine_agreement(
        build_bad, color_code_qecx_dict, mutate, _LAYOUT_EMBED_REQUIRES_CC)


def test_qubit_layout_rejects_cell_placement_without_cell_complex(
        subsystem_css_qecx_dict: dict) -> None:
    """A cell placement without a cell complex is rejected, agreeing with LAYOUT_PLACEMENT_CELL_REQUIRES_CC."""
    def build_bad() -> QubitLayout:
        placement = CellPlacement(cell="vertex", mapping=[0])
        return QubitLayout(
            cell_complex=None, qubit_placement={_entry("q_data", 1): placement})

    def mutate(d: dict) -> None:
        # q_data/synd/flagq stay cell-placed once the complex is gone; the
        # coordinate-placed corner register is exempt.
        del d["qubit_layout"]["cell_complex"]

    assert_construction_engine_agreement(
        build_bad, subsystem_css_qecx_dict, mutate, _LAYOUT_PLACEMENT_CELL_REQUIRES_CC)


def test_qubit_layout_rejects_embedding_coordinate_count(
        color_code_qecx_dict: dict) -> None:
    """An embedding with fewer coordinate tuples than vertices is rejected, agreeing with LAYOUT_EMBED_COORD_COUNT."""
    def build_bad() -> QubitLayout:
        embedding = Embedding(
            dimension=2, coordinate_type="cartesian",
            vertex_coordinates=[(0, 0), (1, 0)])
        return QubitLayout(cell_complex=_triangle_complex(), embedding=embedding)

    def mutate(d: dict) -> None:
        d["qubit_layout"]["embedding"]["vertex_coordinates"].pop()

    assert_construction_engine_agreement(
        build_bad, color_code_qecx_dict, mutate, _LAYOUT_EMBED_COORD_COUNT)


def test_qubit_layout_rejects_cell_placement_mapping_length(
        color_code_qecx_dict: dict) -> None:
    """A cell placement with a mapping length off its entry size is rejected, agreeing with LAYOUT_PLACEMENT_MAPPING_LEN."""
    def build_bad() -> QubitLayout:
        placement = CellPlacement(cell="vertex", mapping=[0, 1, 2])
        return QubitLayout(
            cell_complex=_triangle_complex(),
            qubit_placement={_entry("q_data", 2): placement})

    def mutate(d: dict) -> None:
        d["qubit_layout"]["qubit_placement"]["data_qreg"]["mapping"] = list(range(17)) + [0]

    assert_construction_engine_agreement(
        build_bad, color_code_qecx_dict, mutate, _LAYOUT_PLACEMENT_MAPPING_LEN)


def test_qubit_layout_rejects_coordinate_placement_count(
        subsystem_css_qecx_dict: dict) -> None:
    """A coordinate placement with a tuple count off its entry size is rejected, agreeing with LAYOUT_PLACEMENT_COORD_COUNT."""
    def build_bad() -> QubitLayout:
        placement = CoordinatePlacement(coordinates=[(0.5, 0.5), (0.6, 0.6)])
        return QubitLayout(qubit_placement={_entry("corner", 1): placement})

    def mutate(d: dict) -> None:
        d["qubit_layout"]["qubit_placement"]["corner"]["coordinates"] = [
            [0.5, 0.5], [0.6, 0.6]]

    assert_construction_engine_agreement(
        build_bad, subsystem_css_qecx_dict, mutate, _LAYOUT_PLACEMENT_COORD_COUNT)


def test_qubit_layout_rejects_vertex_index_out_of_range(
        color_code_qecx_dict: dict) -> None:
    """A vertex placement index beyond num_vertices is rejected, agreeing with LAYOUT_PLACEMENT_VERTEX_RANGE."""
    def build_bad() -> QubitLayout:
        placement = CellPlacement(cell="vertex", mapping=[99])
        return QubitLayout(
            cell_complex=_triangle_complex(),
            qubit_placement={_entry("q_data", 1): placement})

    def mutate(d: dict) -> None:
        d["qubit_layout"]["qubit_placement"]["data_qreg"]["mapping"][0] = 99

    assert_construction_engine_agreement(
        build_bad, color_code_qecx_dict, mutate, _LAYOUT_PLACEMENT_VERTEX_RANGE)


def test_qubit_layout_rejects_edge_index_out_of_range(
        color_code_qecx_dict: dict) -> None:
    """An edge placement index beyond the edge count is rejected, agreeing with LAYOUT_PLACEMENT_EDGE_RANGE."""
    def build_bad() -> QubitLayout:
        placement = CellPlacement(cell="edge", mapping=[999])
        return QubitLayout(
            cell_complex=_triangle_complex(),
            qubit_placement={_entry("synd", 1): placement})

    def mutate(d: dict) -> None:
        syn = d["qubit_layout"]["qubit_placement"]["syndrome"]
        syn["cell"] = "edge"
        syn["mapping"][0] = 999

    assert_construction_engine_agreement(
        build_bad, color_code_qecx_dict, mutate, _LAYOUT_PLACEMENT_EDGE_RANGE)


def test_qubit_layout_rejects_face_index_out_of_range(
        color_code_qecx_dict: dict) -> None:
    """A face placement index beyond the face count is rejected, agreeing with LAYOUT_PLACEMENT_FACE_RANGE."""
    def build_bad() -> QubitLayout:
        placement = CellPlacement(cell="face", mapping=[999])
        return QubitLayout(
            cell_complex=_triangle_complex(with_face=True),
            qubit_placement={_entry("synd", 1): placement})

    def mutate(d: dict) -> None:
        d["qubit_layout"]["qubit_placement"]["syndrome"]["mapping"][0] = 999

    assert_construction_engine_agreement(
        build_bad, color_code_qecx_dict, mutate, _LAYOUT_PLACEMENT_FACE_RANGE)


def test_qubit_layout_rejects_face_placement_without_faces(
        color_code_qecx_dict: dict) -> None:
    """A face placement while the complex declares no faces is rejected, agreeing with LAYOUT_PLACEMENT_FACE_REQUIRED."""
    def build_bad() -> QubitLayout:
        placement = CellPlacement(cell="face", mapping=[0])
        return QubitLayout(
            cell_complex=_triangle_complex(),
            qubit_placement={_entry("synd", 1): placement})

    def mutate(d: dict) -> None:
        d["qubit_layout"]["cell_complex"]["faces"] = []
        del d["decoder_config"]

    assert_construction_engine_agreement(
        build_bad, color_code_qecx_dict, mutate, _LAYOUT_PLACEMENT_FACE_REQUIRED)


def test_qubit_layout_rejects_coordinate_tuple_off_embedding_dimension(
        subsystem_css_qecx_dict: dict) -> None:
    """A coordinate tuple longer than the embedding dimension is rejected, agreeing with LAYOUT_PLACEMENT_COORD_DIM."""
    def build_bad() -> QubitLayout:
        embedding = Embedding(
            dimension=2, coordinate_type="cartesian",
            vertex_coordinates=[(0, 0), (1, 0), (0, 1)])
        placement = CoordinatePlacement(coordinates=[(1, 2, 3)])
        return QubitLayout(
            cell_complex=_triangle_complex(), embedding=embedding,
            qubit_placement={_entry("corner", 1): placement})

    def mutate(d: dict) -> None:
        d["qubit_layout"]["qubit_placement"]["corner"]["coordinates"] = [[1, 2, 3]]

    assert_construction_engine_agreement(
        build_bad, subsystem_css_qecx_dict, mutate, _LAYOUT_PLACEMENT_COORD_DIM)


def test_qubit_layout_accepts_a_cell_complex_without_placements() -> None:
    """A layout declaring geometry alone constructs, leaving the placement mapping empty."""
    layout = QubitLayout(cell_complex=_triangle_complex())
    assert layout.cell_complex == _triangle_complex()
    assert dict(layout.qubit_placement) == {}


def test_qubit_layout_accepts_labels_only() -> None:
    """A layout carrying only descriptive labels constructs, retaining the labels and an empty placement."""
    layout = QubitLayout(tiling_type="4.8.8", topology="planar")
    assert (layout.tiling_type, layout.topology) == ("4.8.8", "planar")
    assert dict(layout.qubit_placement) == {}


def test_qubit_layout_accepts_consistent_geometry_and_placements() -> None:
    """A complex, matching embedding, and size-consistent placements construct with a frozen placement view."""
    data = _entry("q_data", 3)
    corner = _entry("corner", 1)
    layout = QubitLayout(
        cell_complex=_triangle_complex(with_face=True),
        embedding=Embedding(
            dimension=2, coordinate_type="cartesian",
            vertex_coordinates=[(0, 0), (1, 0), (0, 1)]),
        qubit_placement={
            data: CellPlacement(cell="vertex", mapping=[0, 1, 2]),
            corner: CoordinatePlacement(coordinates=[(0.5, 0.5)])})
    assert layout.qubit_placement[data].mapping == (0, 1, 2)
    with pytest.raises(TypeError):
        layout.qubit_placement[corner] = CoordinatePlacement(coordinates=[(0.1, 0.1)])
