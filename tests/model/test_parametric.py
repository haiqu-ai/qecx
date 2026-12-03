"""Construction, walk, and path-equality contracts for parametric references."""
from __future__ import annotations

import pytest

from qecx.model import (
    CSSCodeData,
    Face,
    ParametricRef,
    QubitLayout,
    ScalarRef,
    SequenceRef,
    ref,
)


def test_scalar_ref_equal_paths_are_equal_and_hash_alike() -> None:
    """Two ``ScalarRef`` nodes on the same path are equal and hash alike."""
    a = ScalarRef("code.d")
    b = ScalarRef("code.d")
    assert a == b
    assert hash(a) == hash(b)
    assert len({a, b}) == 1


def test_scalar_ref_differing_paths_are_unequal() -> None:
    """``ScalarRef`` nodes on distinct paths are unequal."""
    assert ScalarRef("code.d") != ScalarRef("code.n")


def test_ref_equality_is_class_sensitive() -> None:
    """A ``ScalarRef`` and a ``SequenceRef`` on the same path are unequal (equality is per class)."""
    assert ScalarRef("code.d") != SequenceRef("code.d")


def test_sequence_ref_equal_paths_are_equal_and_hash_alike() -> None:
    """Two ``SequenceRef`` nodes on the same path are equal and hash alike."""
    a = SequenceRef("qubit_layout.cell_complex.faces.*.color")
    b = SequenceRef("qubit_layout.cell_complex.faces.*.color")
    assert a == b
    assert hash(a) == hash(b)


@pytest.mark.parametrize("bad_path", ["", "a..b", "a.*.b.*.c"])
def test_ill_shaped_paths_are_rejected(bad_path: str) -> None:
    """An empty path, an empty segment, or a second projection segment is rejected."""
    with pytest.raises(ValueError):
        ScalarRef(bad_path)


def test_well_formed_paths_construct() -> None:
    """A plain dot path and a single-projection path both construct and keep their path."""
    assert ScalarRef("code.d").path == "code.d"
    assert SequenceRef("a.*.b").path == "a.*.b"


def test_ref_opens_a_code_chain_from_a_section_object(valid_css_kwargs_422: dict) -> None:
    """``ref`` accepts a code-data object and leads the chain with the ``code`` section key."""
    code = CSSCodeData(**valid_css_kwargs_422)
    assert ref(code).path == "code"


def test_ref_opens_a_code_chain_from_a_section_class() -> None:
    """``ref`` accepts a code-data class and leads the chain with the ``code`` section key."""
    assert ref(CSSCodeData).path == "code"


def test_ref_opens_a_layout_chain_from_a_section_class() -> None:
    """``ref`` maps the layout section to its ``qubit_layout`` leading key."""
    assert ref(QubitLayout).path == "qubit_layout"


@pytest.mark.parametrize("anchor", [42, Face])
def test_ref_rejects_a_type_mapping_to_no_section(anchor: object) -> None:
    """``ref`` rejects an anchor whose type maps to no document section."""
    with pytest.raises(ValueError):
        ref(anchor)


def test_scalar_field_walk_yields_a_scalar_ref() -> None:
    """Walking to a scalar field yields a ``ScalarRef`` on that field's path."""
    node = ref(CSSCodeData).d
    assert type(node) is ScalarRef
    assert node.path == "code.d"


def test_structured_field_walk_yields_the_extendable_base() -> None:
    """Walking to a structured field yields the extendable ``ParametricRef`` base."""
    node = ref(QubitLayout).cell_complex
    assert type(node) is ParametricRef
    assert node.path == "qubit_layout.cell_complex"


def test_projection_walk_yields_a_sequence_ref() -> None:
    """A projection built from the class field table alone yields a ``SequenceRef`` on the projected path."""
    node = ref(QubitLayout).cell_complex.faces.each.color
    assert type(node) is SequenceRef
    assert node.path == "qubit_layout.cell_complex.faces.*.color"


def test_walk_to_an_unknown_field_is_rejected() -> None:
    """Walking to a name matching no field of the addressed class is rejected."""
    with pytest.raises(ValueError):
        ref(CSSCodeData).not_a_field


def test_a_second_projection_in_a_walk_is_rejected() -> None:
    """A walk projecting twice with ``each`` exceeds the one-projection limit and is rejected."""
    with pytest.raises(ValueError):
        ref(QubitLayout).cell_complex.faces.each.vertices.each


def test_dunder_probe_falls_through_rather_than_extending() -> None:
    """A dunder probe raises ``AttributeError`` so ``hasattr`` and ``copy`` fall through."""
    node = ScalarRef("code.d")
    assert hasattr(node, "__deepcopy__") is False


def test_underscore_name_access_raises_attribute_error() -> None:
    """A single-underscore name raises ``AttributeError`` rather than extending the path."""
    node = ScalarRef("code.d")
    with pytest.raises(AttributeError):
        getattr(node, "_secret")


def test_class_and_object_anchors_walk_identically(valid_css_kwargs_422: dict) -> None:
    """A class anchor and an instance of it walk to the same node, so the walk is instance-optional."""
    code = CSSCodeData(**valid_css_kwargs_422)
    assert ref(CSSCodeData).d == ref(code).d


def test_scalar_walk_matches_direct_construction() -> None:
    """A scalar walk produces the same canonical node as direct ``ScalarRef`` construction."""
    assert ref(CSSCodeData).d == ScalarRef("code.d")


def test_projection_walk_matches_direct_construction() -> None:
    """A projection walk produces the same canonical node as direct ``SequenceRef`` construction."""
    walked = ref(QubitLayout).cell_complex.faces.each.color
    assert walked == SequenceRef("qubit_layout.cell_complex.faces.*.color")


def test_direct_construction_reaches_a_non_walkable_path() -> None:
    """Direct construction addresses a list-indexed path the attribute walk cannot produce."""
    assert ScalarRef("code.stabilizer_generators.0").path == "code.stabilizer_generators.0"
