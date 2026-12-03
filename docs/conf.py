"""Sphinx configuration for the QECX documentation site.

Build it with ``make html`` from this folder. Nothing here depends on where
the site is hosted: only the CI jobs know the host.
"""
import re
import shutil
import subprocess
import sys
import typing
from importlib import import_module
from importlib.metadata import version as _package_version
from pathlib import Path

from sphinx.ext import intersphinx
from sphinx.util import logging

from qecx import CURRENT_QECX_VERSION

project = "QECX"
author = "Haiqu Inc."
copyright = "2026, Haiqu Inc."
# The installed package's version, so the docs never disagree with the code.
# It is both the docs' version and the package version on the sidebar's
# implementation line (_templates/sidebar/brand.html).
release = _package_version("python-qecx")
version = release

extensions = [
    # MyST-NB loads MyST-Parser for the Markdown pages and adds the notebooks.
    "myst_nb",
    "sphinx_design",
    "sphinxarg.ext",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
]

exclude_patterns = ["_build"]

# The JSON examples in the format specification and the schema document hold
# "..." placeholders and "//" comments, which strict JSON lexing rejects.
# Sphinx then highlights them in relaxed mode, which is what they need;
# relabelling the fences would change how both files render as plain Markdown.
suppress_warnings = ["misc.highlighting_failure"]

# GitHub-style anchors for headings, so in-page links such as
# "#1-code-section" in the JSON schema document resolve here as they do in
# plain Markdown renderers.
myst_heading_anchors = 4

# ":::" fences, for the sphinx-design cards.
myst_enable_extensions = ["colon_fence"]

# A link to a file in the repository, written [text](repo:path/from/the/root), opens
# the file as it was in the commit the docs were built from, whatever branch built
# them. The repository's address is set here and nowhere else.
_REPOSITORY_FILES = "https://github.com/haiqu-ai/qecx/blob"


def _built_commit() -> str:
    """Return the commit the docs are built from, or the default branch outside a checkout."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
            capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return "main"
    return result.stdout.strip()


# The schemes MyST makes external links of: its defaults, and repo.
myst_url_schemes = {
    "http": None,
    "https": None,
    "mailto": None,
    "ftp": None,
    "repo": {"url": f"{_REPOSITORY_FILES}/{_built_commit()}/{{{{path}}}}"},
}

# The tutorials: the notebooks that every build copies into tutorials/ (see
# _copy_notebooks) are executed there. Results are cached in _build, keyed on
# each notebook's code, so a local rebuild runs only the notebooks whose code
# changed; after a change to the package alone, run "make clean" to rerun
# them. CI builds from a clean checkout and runs them all.
nb_execution_mode = "cache"
# A cell error stops the build, with the cell's traceback in the log above
# Sphinx's crash report. A warning would fail the first build under -W, but an
# unchanged rerun would not read the notebook again, and would pass.
nb_execution_raise_on_error = True
nb_execution_show_tb = True
# Per cell. The slowest takes a few seconds, so only a hung cell reaches it.
nb_execution_timeout = 120

html_theme = "furo"
# The browser-tab title: the format's name alone, after the page's title,
# without Sphinx's default version and trailing "documentation". Furo also
# shows it as the brand in the phone-width header.
html_title = project
# The site documents both the format and its reference implementation, so the
# sidebar brand (_templates/sidebar/brand.html) shows each with its version.
html_context = {"format_version": CURRENT_QECX_VERSION, "implementation_name": "python-qecx"}
# CSS on top of the theme's; each file says what it fixes.
html_static_path = ["_static"]
html_css_files = ["sidebar.css"]

# The API reference: the group pages in api/ list the public names in
# autosummary tables, which generate one page per object next to them from
# the templates in _templates/autosummary/. The operation sets' table uses
# operation_set.rst, which also lists the methods the sets inherit from their
# private base classes.
templates_path = ["_templates"]
# A submodule's page lists the names in its __all__.
autosummary_ignore_module_all = False
# The class docstring and the __init__ docstring, which documents the
# constructor's arguments when the class has one.
autoclass_content = "both"
# Members in source order, which groups related methods together.
autodoc_member_order = "bysource"
# Defaults as written in the source: a sentinel such as _UNSET otherwise
# renders as its object repr, which also breaks parsing of the signature.
autodoc_preserve_defaults = True
# Type hints in the parameter descriptions, so signatures stay readable.
autodoc_typehints = "description"
# Only for parameters the docstring describes. Dataclass fields are described
# in "Attributes:", so their types would otherwise appear twice.
autodoc_typehints_description_target = "documented"
# The docstrings are Google style.
napoleon_numpy_docstring = False
# "Attributes:" sections render as a field list rather than as attribute
# entries, which would duplicate the properties autodoc documents.
napoleon_use_ivar = True

# Links to the documentation of the packages the API's types come from. Qiskit is
# left out: its documentation site refuses automated requests, and the failed fetch
# fails the -W build, so its types show as plain text.
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "matplotlib": ("https://matplotlib.org/stable", None),
}
# Bounds an unreachable inventory host, whose failed fetch fails the -W build.
intersphinx_timeout = 30

# Types that docstrings name by their short import name, with the full name
# their documentation lists them under.
_TYPE_ALIASES = {
    "BufferedIOBase": "io.BufferedIOBase",
    "ClassicalRegister": "qiskit.circuit.ClassicalRegister",
    "NDArray": "numpy.typing.NDArray",
    "np.uint8": "numpy.uint8",
    "Path": "pathlib.Path",
    "QuantumCircuit": "qiskit.circuit.QuantumCircuit",
    "QuantumRegister": "qiskit.circuit.QuantumRegister",
}

# The type parameters of VariantGroup and of the operation sets' base
# classes, which have no documentation to link to.
nitpick_ignore = [("py:class", "K"), ("py:class", "V"), ("py:obj", "typing.V")]

# The public API: every name in these modules' __all__ gets its own API page.
_PUBLIC_MODULES = ["qecx", "qecx.algebra", "qecx.model.markers", "qecx.examples"]


def _check_api_pages(app, env):
    """Warn about every public name with no API page that a table links to.

    A name counts only when it is documented at its public path, on a page
    in a toctree, so a generated page left over from an earlier build does
    not count once its table entry is gone.
    """
    documented = env.get_domain("py").objects
    linked = {page for pages in env.toctree_includes.values() for page in pages}
    for module_name in _PUBLIC_MODULES:
        for name in import_module(module_name).__all__:
            entry = documented.get(f"{module_name}.{name}")
            if entry is None or entry.docname not in linked:
                logging.getLogger(__name__).warning(
                    "%s.%s is public but has no API page: add it to a table in docs/api/",
                    module_name, name)


def _replace_private_bases(app, name, obj, options, bases):
    """Show a private base class as the public generic it derives from.

    An operation set such as ``StatePreparationSet`` derives from a private
    ``_KeyedOperationSet[str, StatePreparationVariant]``; its page then
    lists the base as ``Mapping[str, VariantGroup[StatePreparationVariant]]``.
    """
    for index, base in enumerate(bases):
        origin = typing.get_origin(base) or base
        if origin.__name__.startswith("_") and origin.__module__.startswith("qecx."):
            public = origin.__orig_bases__[0]
            arguments = typing.get_args(base)
            bases[index] = public[arguments] if arguments else public


def _trim_module_docstring(app, what, name, obj, options, lines):
    """Keep only the description of a module docstring.

    Module docstrings open with the file name and end with a "Contents" list.
    The page's table replaces the list, whose underlined heading is not valid
    inside a docstring.
    """
    if what != "module":
        return
    if "Contents" in lines:
        del lines[lines.index("Contents"):]
    if lines and lines[0].endswith(".py"):
        del lines[0]


def _use_contents_entry(app, what, name, obj, options, lines):
    """Document a public constant by its entry in its module's Contents list.

    A constant has no docstring of its own, so autodoc would otherwise show
    the docstring of its type, such as str's.
    """
    if what != "data":
        return
    module_name, _, attribute = name.rpartition(".")
    entry = re.search(
        rf"^- {attribute}: (.+(?:\n  .+)*)", sys.modules[module_name].__doc__ or "", re.MULTILINE)
    lines[:] = [" ".join(line.strip() for line in entry[1].splitlines())] if entry else []


def _resolve_external_type(app, env, node, contnode):
    """Link a type that its documentation lists under another name or role.

    Docstrings name some types by their short import name (_TYPE_ALIASES),
    and the documentation of some types lists them as data or attributes
    rather than classes, as NumPy does for numpy.uint8 and
    numpy.typing.NDArray.
    """
    if node.get("refdomain") != "py" or node.get("reftype") != "class":
        return None
    full_node = node.deepcopy()
    full_node["reftarget"] = _TYPE_ALIASES.get(node["reftarget"], node["reftarget"])
    full_node["reftype"] = "obj"
    return intersphinx.missing_reference(app, env, full_node, contnode)


# The notebooks stay in the top-level notebooks/ folder, stored without
# outputs. tutorials/, which git ignores, holds their copies.
_NOTEBOOKS_DIR = Path(__file__).parent.parent / "notebooks"
_TUTORIALS_DIR = Path(__file__).parent / "tutorials"

# The notebooks' links resolve from notebooks/, for readers of the repository.
# In the copies, a docs page loses the docs/ part of its path.
_NOTEBOOK_LINKS = [
    ("](../docs/", "](../"),
]


def _copy_notebooks(app):
    """Replace the copies in tutorials/ with the notebooks as they are now.

    Each copy has its links rewritten for the docs and keeps its notebook's
    modification time, so an incremental build reads again only the
    notebooks that changed.
    """
    shutil.rmtree(_TUTORIALS_DIR, ignore_errors=True)
    _TUTORIALS_DIR.mkdir()
    for notebook in _NOTEBOOKS_DIR.glob("*.ipynb"):
        text = notebook.read_text(encoding="utf-8")
        for link, docs_link in _NOTEBOOK_LINKS:
            text = text.replace(link, docs_link)
        target = _TUTORIALS_DIR / notebook.name
        target.write_text(text, encoding="utf-8")
        shutil.copystat(notebook, target)


def setup(app):
    # Before Sphinx looks for source files.
    app.connect("builder-inited", _copy_notebooks)
    app.connect("autodoc-process-docstring", _trim_module_docstring)
    app.connect("autodoc-process-docstring", _use_contents_entry)
    app.connect("autodoc-process-bases", _replace_private_bases)
    app.connect("missing-reference", _resolve_external_type)
    # Emitted on every build, not only when a page changed, so an incremental
    # build reports a missing page again rather than passing.
    app.connect("env-updated", _check_api_pages)
