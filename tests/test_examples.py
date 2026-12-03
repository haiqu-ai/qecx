"""
test_examples.py

Tests for qecx.examples (the example QECX files shipped with the package).
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

import qecx
from qecx import QECXDocument, examples


def test_names_lists_every_shipped_example_file() -> None:
    assert examples.names() == (
        "color_488_d3.qecx",
        "color_488_d5.qecx",
        "color_488_d7.qecx",
        "color_666_d3.qecx",
        "rotated_surface_d3.qecx",
        "steane_7_1_3.qecx",
        "steane_7_1_3_stabilizer.qecx",
    )


def test_path_resolves_an_example_inside_the_installed_package() -> None:
    path = examples.path("color_488_d7.qecx")

    assert path.is_relative_to(Path(qecx.__file__).parent)
    assert zipfile.is_zipfile(path)
    code_data = QECXDocument.load(path).code_data
    assert (code_data.n, code_data.k, code_data.d) == (31, 1, 7)


@pytest.mark.parametrize("name", ["steane_7_1_3", "__init__.py"])
def test_path_rejects_a_name_that_is_not_an_example(name: str) -> None:
    with pytest.raises(ValueError):
        examples.path(name)
