"""
__init__.py

Example QECX files distributed with the package: real codes, as plain-text JSON
and as a ZIP archive, ready to load, validate or view.

Contents
--------
- names: The file names of the example files distributed with the package.
- path: The path of one example file distributed with the package.
"""
from __future__ import annotations

from importlib.resources import files
from pathlib import Path

from beartype import beartype

__all__ = [
    "names",
    "path",
]

# The example files sit next to this module, all under the QECX file extension.
_SUFFIX = ".qecx"


@beartype
def names() -> tuple[str, ...]:
    """Return the file names of the example files distributed with the package, sorted.

    Returns:
        tuple[str, ...]: One file name per example, such as
        ``"steane_7_1_3.qecx"``.
    """
    return tuple(sorted(
        entry.name for entry in files(__name__).iterdir()
        if entry.is_file() and entry.name.endswith(_SUFFIX)))


@beartype
def path(name: str) -> Path:
    """Return the path of the example file ``name`` distributed with the package.

    Args:
        name (str): One of ``names()``, such as ``"steane_7_1_3.qecx"``.

    Returns:
        Path: The file inside the installed package, ready to pass to
        ``QECXDocument.load``, ``load_qecx`` or ``validate_qecx_file``.

    Raises:
        ValueError: If ``name`` is not one of ``names()``.
    """
    known = names()
    if name not in known:
        raise ValueError(f"no example named {name!r}; the examples are: {', '.join(known)}")
    # A wheel installs as a directory on disk, where the resource is a real file.
    return Path(files(__name__).joinpath(name))
