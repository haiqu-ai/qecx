"""
viewer.py

Display surface and rendering helpers for QECXFile.

Wraps a loaded QECX document with terminal display (with optional ``rich``
formatting), Jupyter HTML rendering, and Qiskit circuit visualization.

Usage (Python / Jupyter)::

    from qecx import load_qecx

    qf = load_qecx("steane_7_1_3.qecx")
    qf.view().summary()                                                  # terminal overview
    qf.view().show_variant("syndrome_measurement", "sequential")         # drill into variant
    circ = qf.view().get_circuit("syndrome_measurement", "sequential")   # Qiskit circuit

Usage (CLI)::

    qecx steane_7_1_3.qecx
    qecx steane_7_1_3.qecx --variant syndrome_measurement.sequential

Contents
--------
- QECXViewer: display surface for a QECXFile; terminal summary, Jupyter HTML,
  Qiskit circuit rendering, layout drawing.
- ViewerConfig: Render-tuning fields (mode, scales, thresholds).
- DEFAULT_VIEWER_CONFIG: Module-level mutable singleton; new viewers carry a copy.
"""
from __future__ import annotations

import base64
import html
import importlib.util
import io
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Any, Callable, Literal

from beartype import beartype

from .validation.decoder_validators import DecoderConfigValidator
from .validation.features import _unknown_required_features
from .qecx_file import QECXFile
from .validation.validator import _resolve_ref

# Optional rich support
try:
    from rich.console import Console
    from rich.syntax import Syntax
    from rich.text import Text
    from rich.tree import Tree

    _HAS_RICH = True
except ImportError:
    _HAS_RICH = False

# Optional Qiskit circuit visualization
try:
    from qiskit import qasm3 as _qasm3

    # The importer is a separate package; qiskit.qasm3 itself always imports.
    _HAS_QASM3 = importlib.util.find_spec("qiskit_qasm3_import") is not None
except ImportError:
    _HAS_QASM3 = False

# Optional matplotlib support (for in-line circuit and layout visualizations
# rendered into HTML).
try:
    import matplotlib.pyplot as _plt

    _HAS_MATPLOTLIB = True
except ImportError:
    _HAS_MATPLOTLIB = False

# Render text glyphs as vector paths in SVG output. Avoids host-dependent
# font fallback when SVG is embedded in foreign HTML containers.
if _HAS_MATPLOTLIB:
    _plt.rcParams["svg.fonttype"] = "path"

# QASM3 parse-error classes for narrow exception handling. These come from
# two different optional packages reachable through qiskit.qasm3.loads();
# import each defensively so the tuple stays well-formed even if one is
# absent.
_QASM3_PARSE_ERRORS: tuple[type[BaseException], ...] = ()
if _HAS_QASM3:
    try:
        from openqasm3.parser import QASM3ParsingError as _Q3PE
        _QASM3_PARSE_ERRORS += (_Q3PE,)
    except ImportError:
        pass

    try:
        from qiskit_qasm3_import.exceptions import ConversionError as _Q3CE
        _QASM3_PARSE_ERRORS += (_Q3CE,)
    except ImportError:
        pass


# Helpers

def _matrix_shape(matrix: Any) -> tuple[int, int] | None:
    """Return (rows, cols) for a dense or sparse binary matrix, or None."""
    if isinstance(matrix, list) and len(matrix) > 0 and isinstance(matrix[0], list):
        return (len(matrix), len(matrix[0]) if matrix[0] else 0)
    if isinstance(matrix, dict) and "shape" in matrix:
        s = matrix["shape"]
        if isinstance(s, list) and len(s) == 2:
            return (s[0], s[1])
    return None


def _matrix_dense_rows(matrix: Any) -> list[list[int]] | None:
    """Convert dense or sparse matrix to list of dense rows, or None."""
    if isinstance(matrix, list) and len(matrix) > 0 and isinstance(matrix[0], list):
        return matrix
    if isinstance(matrix, dict) and "rows" in matrix and "shape" in matrix:
        m, n = matrix["shape"]
        dense = []
        for row_indices in matrix["rows"]:
            row = [0] * n
            for col in row_indices:
                if 0 <= col < n:
                    row[col] = 1
            dense.append(row)
        return dense
    return None


def _format_matrix_plain(matrix: Any, max_rows: int = 20) -> str:
    """Format a binary matrix as aligned text."""
    rows = _matrix_dense_rows(matrix)
    if rows is None:
        return repr(matrix)
    lines = []
    display_rows = rows[:max_rows]
    for row in display_rows:
        lines.append("  " + " ".join(str(v) for v in row))
    if len(rows) > max_rows:
        lines.append(f"  ... ({len(rows)} rows total)")
    return "\n".join(lines)


def _format_distance(d: Any) -> str:
    """Format a distance value (int or {X, Z} object)."""
    if isinstance(d, dict):
        return f"dX={d.get('X', '?')}, dZ={d.get('Z', '?')}"
    return str(d)


def _unknown_features_notice(document: dict[str, Any]) -> str:
    """Return the notice naming the required format features this package does not know.

    Args:
        document (dict[str, Any]): The document dict.

    Returns:
        str: The notice, or an empty string when the document requires no
        unknown feature.
    """
    unknown = _unknown_required_features(document)
    if not unknown:
        return ""
    return (
        "Notice: this document requires format features this package does not know: "
        f"{', '.join(map(repr, unknown))}. This view may be incomplete."
    )


def _format_operand(operand: dict) -> str:
    """Format one operand_entry as ``q<logical_qubit>``, with ``*`` for a null
    (wildcard) logical qubit, a ``b<block>.`` prefix only when the block index
    is non-zero, and a trailing ``(role)`` when a role is present."""
    lq = operand.get("logical_qubit")
    lq_str = "*" if lq is None else str(lq)
    block = operand.get("block", 0)
    text = f"q{lq_str}" if block == 0 else f"b{block}.q{lq_str}"
    role = operand.get("role")
    if role:
        text += f" ({role})"
    return text


# The readout declaration fields of a variant body, with their display labels.
_READOUT_FIELDS = (
    ("syndrome_cregs", "Syndrome cregs"),
    ("transversal_readout_cregs", "Transversal readout cregs"),
)

# Optional keys of a readout declaration entry shown after its row selection.
_READOUT_DETAIL_KEYS = ("qubits", "block_index", "frame")

# Shown for a readout field stored as an empty list, which declares no readout.
_NO_READOUT_DECLARED = "none declared"


def _readout_entry_suffix(entry: dict) -> str:
    """Format the stored row selection and optional keys of one readout declaration entry.

    Args:
        entry (dict): One entry of a variant's ``syndrome_cregs`` or
            ``transversal_readout_cregs``.

    Returns:
        str: The ``indices`` in brackets, then ``qubits``,
        ``block_index`` and ``frame`` as ``key=value`` in parentheses,
        each only when the entry stores it; an absent ``frame`` is
        never shown as its kind's default.
    """
    suffix = ""
    indices = entry.get("indices")
    if indices is not None:
        suffix += f"[{', '.join(str(i) for i in indices)}]"
    details = [f"{key}={entry[key]}" for key in _READOUT_DETAIL_KEYS if key in entry]
    if details:
        suffix += f" ({', '.join(details)})"
    return suffix


def _format_readout_entries(entries: list[dict]) -> str:
    """Format a readout declaration field as plain text, one ``name → source`` item per entry.

    Args:
        entries (list[dict]): The stored entries of the field.

    Returns:
        str: The entries, comma-separated, or a note that the field
        declares none when it is empty.
    """
    if not entries:
        return _NO_READOUT_DECLARED
    return ", ".join(
        f"{entry['name']} \u2192 {entry['source']}{_readout_entry_suffix(entry)}" for entry in entries)


def _format_readout_entries_html(entries: list[dict]) -> str:
    """Format a readout declaration field as HTML, one ``name → source`` item per entry.

    Args:
        entries (list[dict]): The stored entries of the field.

    Returns:
        str: The escaped entries, comma-separated, or a note that the
        field declares none when it is empty.
    """
    if not entries:
        return f"<i>{_NO_READOUT_DECLARED}</i>"
    return ", ".join(
        f"<code>{_html_escape(entry['name'])}</code> &rarr; "
        f"<code>{_html_escape(entry['source'])}</code>"
        f"{_html_escape(_readout_entry_suffix(entry))}"
        for entry in entries)


_CODE_TYPE_DISPLAY = {
    "css": "CSS",
    "stabilizer": "Stabilizer",
    "subsystem_css": "Subsystem CSS",
    "subsystem_stabilizer": "Subsystem Stabilizer",
}

_OPERATION_DISPLAY: dict[str, str] = {
    "state_preparation": "State Preparation",
    "syndrome_measurement": "Syndrome Measurement",
    "data_measurement": "Data Measurement",
    "reset": "Reset",
    "logical_gates": "Logical Gates",
    "logical_measurement": "Logical Measurement",
}

_LAYOUT_PROPERTY_DISPLAY: dict[str, str] = {
    "tiling_type": "Tiling Type",
    "topology": "Topology",
}

_PROPERTIES_DISPLAY: dict[str, str] = {
    "author": "Author",
    "creator": "Creator",
    "license": "License",
    "description": "Description",
    "references": "References",
    "uuid": "UUID",
    "created_date": "Created Date",
}


def _reference_identifier_strings(entry: dict) -> list[str]:
    """Plain (non-link) identifier tokens for a reference_entry, in fixed order."""
    ids: list[str] = []
    if entry.get("doi"):
        ids.append(f"doi:{entry['doi']}")
    if entry.get("arxiv"):
        ids.append(f"arXiv:{entry['arxiv']}")
    if entry.get("url"):
        ids.append(str(entry["url"]))
    return ids


def _reference_identifier_links(entry: dict) -> list[str]:
    """Clickable ``<a>`` identifier tokens for a reference_entry, in fixed order.

    doi/arxiv get canonical resolver hrefs; url is its own link text.
    """
    links: list[str] = []
    doi = entry.get("doi")
    if doi:
        href = f"https://doi.org/{doi}"
        links.append(f'<a href="{_html_escape(href)}">doi:{_html_escape(str(doi))}</a>')
    arxiv = entry.get("arxiv")
    if arxiv:
        href = f"https://arxiv.org/abs/{arxiv}"
        links.append(f'<a href="{_html_escape(href)}">arXiv:{_html_escape(str(arxiv))}</a>')
    url = entry.get("url")
    if url:
        u = _html_escape(str(url))
        links.append(f'<a href="{u}">{u}</a>')
    return links


def _assemble_citation(title: str, authors: str, ids: str,
                       year: str, note: str) -> str:
    """Join citation pieces in physics style, dropping any absent field.

    Form: ``{authors}, "{title}," {ids} ({year}). {note}`` with no leading
    comma when authors is absent and no empty ``()`` when year is absent.
    """
    head_parts: list[str] = []
    if authors:
        head_parts.append(f"{authors},")
    if title:
        head_parts.append(f'"{title},"')
    if ids:
        head_parts.append(ids)
    if year:
        head_parts.append(f"({year})")
    head = " ".join(head_parts)
    if head:
        head += "."
    if note:
        return f"{head} {note}".strip() if head else str(note)
    return head


def _format_reference_entry(entry: dict) -> str:
    """Render a reference_entry as a plain physics-style citation (no markup)."""
    if not isinstance(entry, dict):
        return str(entry)
    title = str(entry.get("title") or "")
    authors = str(entry.get("authors") or "")
    year = str(entry["year"]) if entry.get("year") is not None else ""
    note = str(entry.get("note") or "")
    ids = " ".join(_reference_identifier_strings(entry))
    rendered = _assemble_citation(title, authors, ids, year, note)
    # Fall back to the bare key when no displayable field is present.
    return rendered or str(entry.get("key") or entry)


def _format_reference_entry_html(entry: dict) -> str:
    """Render a reference_entry as a physics citation with clickable identifiers.

    Text parts (authors/title/note) are HTML-escaped; doi/arxiv/url become
    ``<a href>`` links. The note renders as a muted trailing span.
    """
    if not isinstance(entry, dict):
        return _html_escape(str(entry))
    title = _html_escape(str(entry.get("title") or ""))
    authors = _html_escape(str(entry.get("authors") or ""))
    year = _html_escape(str(entry["year"])) if entry.get("year") is not None else ""
    ids = " ".join(_reference_identifier_links(entry))
    note_text = str(entry.get("note") or "")
    note_html = (
        f'<span style="color:#888">{_html_escape(note_text)}</span>'
        if note_text else ""
    )
    rendered = _assemble_citation(title, authors, ids, year, note_html)
    return rendered or _html_escape(str(entry.get("key") or entry))


# Paul Tol "bright" palette: colorblind-friendly face colors.
_PAUL_TOL_BRIGHT: dict[int, str] = {
    0: "#EE6677",  # red
    1: "#228833",  # green
    2: "#4477AA",  # blue
    3: "#CCBB44",  # yellow
    4: "#66CCEE",  # cyan
    5: "#AA3377",  # purple
    6: "#BBBBBB",  # grey
}

# Qubit register colors (Okabe-Ito palette, distinct from face colors).
_REGISTER_COLORS: list[str] = [
    "#000000",  # black
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#009E73",  # bluish green
    "#F0E442",  # yellow
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#CC79A7",  # reddish purple
]

# Marker shapes by qubit role.
_ROLE_MARKERS: dict[str, str] = {
    "data": "o",
    "syndrome": "D",
    "ancilla": "D",
}
_FALLBACK_MARKERS: list[str] = ["s", "^", "p", "*"]

# Operation types whose top-level is a keyed default/variants container
# (outer-keyed by target state for prep/reset, by basis for data meas).
# Kept in one place so display helpers agree with validator.py.
_KEYED_DV_TYPES: tuple[str, ...] = (
    "state_preparation", "data_measurement", "reset",
)

# What an outer key names inside a logically addressed operation, for
# diagnostics. Operation types outside this mapping fall back to "entry".
_LOGICAL_KEY_LABELS: dict[str, str] = {
    "logical_gates": "gate",
    "logical_measurement": "observable",
}


def _variant_not_found_message(component: str, outer_key: str | None,
                               variant_name: str) -> str:
    """Diagnostic for a variant name absent from the addressed declaration."""
    tag = f"{outer_key}." if outer_key is not None else ""
    return f"Variant '{component}.{tag}{variant_name}' not found."


def _ambiguous_group_message(component: str, outer_key: str, variant_name: str,
                             group_indices: list[int], label: str) -> str:
    """Diagnostic for a variant name declared in several operand groups of one entry.

    Args:
        component (str): Operation name the entry belongs to.
        outer_key (str): Key naming the entry the variant was looked up in.
        variant_name (str): Variant name that matched more than one group.
        group_indices (list[int]): Indices of the matching operand groups.
        label (str): What the outer key names (e.g. ``"gate"``).

    Returns:
        str: Message naming the matching groups and the group-precise route,
            which exists for logical gates only.
    """
    where = ", ".join(str(index) for index in group_indices)
    if component == "logical_gates":
        route = (
            f"Select a group with get_gate_circuit("
            f"{outer_key!r}, {variant_name!r}, group_index=...)."
        )
    else:
        route = f"No group-precise accessor exists for '{component}'."
    return (
        f"Variant '{variant_name}' is declared in operand groups {where} of "
        f"{label} '{outer_key}'. {route}"
    )


def _friendly_state_key(key: str, kind: str) -> str:
    """Human-friendly rendering of a keyed-container outer key.

    ``kind`` is ``"state"`` (target logical state) or ``"basis"`` (measurement
    basis). Multi-character keys (k>1) show the raw key inside a ket, e.g.
    ``|0+_L⟩`` for ``"0+"``.
    """
    if kind == "basis":
        return f"{key}-basis"
    return f"|{key}_L⟩"


def _friendly_code_type(ct: str) -> str:
    """Return a display-friendly code type name."""
    return _CODE_TYPE_DISPLAY.get(ct, ct)


def _friendly_operation(key: str) -> str:
    """Return a display-friendly operation name, with fallback to the key."""
    return _OPERATION_DISPLAY.get(key, key)


def _friendly_layout_prop(key: str) -> str:
    """Return a display-friendly layout property name."""
    return _LAYOUT_PROPERTY_DISPLAY.get(key, key)


def _friendly_property(key: str) -> str:
    """Return a display-friendly property name."""
    return _PROPERTIES_DISPLAY.get(key, key)


def _extract_layout_metadata(layout: dict) -> dict:
    """Read the shared fields used by all three qubit-layout renderers.

    Returns a dict with keys ``props`` (list of ``(key, value)`` for
    ``tiling_type`` / ``topology`` when present), ``cell_complex``
    (``{num_vertices, num_edges, num_faces}`` or ``None``), ``embedding``
    (``{dimension, coordinate_type}`` or ``None``), and ``placement_parts``
    (list of ``(name, kind, detail)`` tuples). ``kind`` is ``"cell"``
    (detail = ``(cell_label, n_qubits)``), ``"coordinates"``
    (detail = ``n_qubits``), or ``"plain"`` (detail = ``None``).
    """
    props: list[tuple[str, Any]] = []
    for key in ("tiling_type", "topology"):
        val = layout.get(key)
        if val is not None:
            props.append((key, val))

    cc = layout.get("cell_complex")
    cell_complex: dict | None = None
    if isinstance(cc, dict):
        cell_complex = {
            "num_vertices": cc.get("num_vertices", "?"),
            "num_edges": len(cc.get("edges", [])),
            "num_faces": len(cc.get("faces", [])),
        }

    emb = layout.get("embedding")
    embedding: dict | None = None
    if isinstance(emb, dict):
        embedding = {
            "dimension": emb.get("dimension", "?"),
            "coordinate_type": emb.get("coordinate_type", "?"),
        }

    placement_parts: list[tuple[str, str, Any]] = []
    placement = layout.get("qubit_placement")
    if isinstance(placement, dict):
        for pname, entry in placement.items():
            if not isinstance(entry, dict):
                continue
            if "cell" in entry:
                n_q = len(entry.get("mapping", []))
                placement_parts.append((pname, "cell", (entry["cell"], n_q)))
            elif "coordinates" in entry:
                n_q = len(entry.get("coordinates", []))
                placement_parts.append((pname, "coordinates", n_q))
            else:
                placement_parts.append((pname, "plain", None))

    return {
        "props": props,
        "cell_complex": cell_complex,
        "embedding": embedding,
        "placement_parts": placement_parts,
    }


def _layout_placement_strings(meta: dict, name_fmt: Callable[[str], str]) -> list[str]:
    """Render placement entries via *name_fmt* (a callable wrapping the name)."""
    parts: list[str] = []
    for pname, kind, detail in meta["placement_parts"]:
        name = name_fmt(pname)
        if kind == "cell":
            cell_label, n_q = detail
            parts.append(f"{name} ({cell_label}, {n_q} qubits)")
        elif kind == "coordinates":
            parts.append(f"{name} (coordinates, {detail} qubits)")
        else:
            parts.append(name)
    return parts


def _format_layout_plain(meta: dict, out: Any) -> None:
    """Write the qubit-layout block of the plain text summary."""
    print("", file=out)
    print("Qubit Layout", file=out)
    for key, val in meta["props"]:
        print(f"  {_friendly_layout_prop(key)}: {val}", file=out)
    cc = meta["cell_complex"]
    if cc is not None:
        print(f"  Cell Complex: {cc['num_vertices']} vertices, {cc['num_edges']} edges, {cc['num_faces']} faces", file=out)
    emb = meta["embedding"]
    if emb is not None:
        print(f"  Embedding: dimension {emb['dimension']}, coordinates {emb['coordinate_type']}", file=out)
    parts = _layout_placement_strings(meta, lambda n: n)
    if parts:
        print(f"  Qubit Placement: {', '.join(parts)}", file=out)


def _format_layout_rich(meta: dict, tree: Any) -> None:
    """Add a Qubit Layout branch to *tree* using rich markup."""
    branch = tree.add("[bold yellow]Qubit Layout")
    for key, val in meta["props"]:
        branch.add(f"{_friendly_layout_prop(key)}: [dim]{val}[/]")
    cc = meta["cell_complex"]
    if cc is not None:
        branch.add(f"Cell Complex: [dim]{cc['num_vertices']} vertices, {cc['num_edges']} edges, {cc['num_faces']} faces[/]")
    emb = meta["embedding"]
    if emb is not None:
        branch.add(f"Embedding: [dim]dimension {emb['dimension']}, coordinates {emb['coordinate_type']}[/]")
    parts = _layout_placement_strings(meta, lambda n: n)
    if parts:
        branch.add(f"Qubit Placement: [dim]{', '.join(parts)}[/]")


def _format_layout_html(meta: dict) -> list[str]:
    """Return HTML lines for the shared portion of the qubit-layout section."""
    lines: list[str] = []
    for key, val in meta["props"]:
        lines.append(f"<b>{_html_escape(_friendly_layout_prop(key))}:</b> {_html_escape(str(val))}<br>")
    cc = meta["cell_complex"]
    if cc is not None:
        lines.append(f"<b>Cell Complex:</b> {cc['num_vertices']} vertices, {cc['num_edges']} edges, {cc['num_faces']} faces<br>")
    emb = meta["embedding"]
    if emb is not None:
        ct = _html_escape(str(emb["coordinate_type"]))
        lines.append(f"<b>Embedding:</b> dimension {emb['dimension']}, coordinates {ct}<br>")
    parts = _layout_placement_strings(meta, lambda n: f"<code>{_html_escape(n)}</code>")
    if parts:
        lines.append(f"<b>Qubit Placement:</b> {', '.join(parts)}<br>")
    return lines


def _resolve_parametric_ref(ref_obj: Any, data: dict) -> tuple[str, Any]:
    """Resolve a parametric ref like ``{"ref": "code.d"}``.

    Returns ``(ref_path, resolved_value)`` where *resolved_value* is the
    actual value or ``None`` if the path cannot be followed.
    """
    if isinstance(ref_obj, dict) and "ref" in ref_obj:
        path = ref_obj["ref"]
        current: Any = data
        for part in path.split("."):
            if isinstance(current, dict) and part in current:
                current = current[part]
            else:
                return (path, None)
        return (path, current)
    if isinstance(ref_obj, int):
        return (str(ref_obj), ref_obj)
    return (str(ref_obj), ref_obj)


def _figure_to_data_url_png(fig: Any) -> str:
    """Render a matplotlib figure to a base64 PNG data URL."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    _plt.close(fig)
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _figure_to_inline_svg(fig: Any) -> str:
    """Render a matplotlib figure to an inline SVG string.

    Strips the leading ``<?xml ?>`` declaration: some hosts (e.g. JupyterLab
    when the SVG appears inside an outer HTML output) reject the declaration
    when the SVG is embedded rather than served as a standalone file.
    """
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight")
    _plt.close(fig)
    svg = buf.getvalue()
    return svg.split("?>", 1)[1] if svg.startswith("<?xml") else svg


# Match non-declaration top-level statements as a proxy for gate count.
# Excludes both OPENQASM 2 (qreg/creg) and OPENQASM 3 (qubit/bit) register
# declarations, plus comments, includes, the version pragma, and gate /
# opaque declarations (whose internal semicolons would otherwise inflate
# the count). The cascade only needs order-of-magnitude precision; bounded
# noise from compound statements wrapping multiple lines is acceptable.
_GATE_LINE_RE = re.compile(
    r"^\s*(?!//|qreg\b|creg\b|qubit\b|bit\b|barrier\b|include\b|OPENQASM\b|gate\b|opaque\b)"
    r"[^;]*;",
    re.MULTILINE,
)


def _count_gates(qasm: str) -> int:
    """Approximate gate count for tier selection from a QASM source string."""
    return sum(1 for _ in _GATE_LINE_RE.finditer(qasm))


def _pick_variant_tier(gate_count: int, cfg: "ViewerConfig") -> str:
    """Pick a render tier (``mpl`` / ``text`` / ``placeholder``) by gate count."""
    if gate_count <= cfg.circuit_mpl_max_per_variant:
        return "mpl"
    if gate_count <= cfg.circuit_text_max_per_variant:
        return "text"
    return "placeholder"


def _pick_document_tier(total_gate_count: int, cfg: "ViewerConfig") -> str:
    """Pick a render tier from the document-wide aggregate gate count.

    Mirrors :func:`_pick_variant_tier` but reads the ``*_total_budget``
    fields. Bounds the cost of rendering one notebook cell when many
    small variants together exceed what the matplotlib (or text) drawer
    can render cheaply.
    """
    if total_gate_count <= cfg.circuit_mpl_total_budget:
        return "mpl"
    if total_gate_count <= cfg.circuit_text_total_budget:
        return "text"
    return "placeholder"


# Cost-cap order: ``placeholder`` is cheapest to emit, ``mpl`` the most
# expensive. ``_stricter_of`` returns the later (more conservative) tier
# so combining a per-variant choice with a document-wide ceiling never
# upgrades the variant.
_TIER_ORDER = ("mpl", "text", "placeholder")


def _stricter_of(a: str, b: str) -> str:
    """Return the more conservative of two tiers in ``_TIER_ORDER``."""
    return _TIER_ORDER[max(_TIER_ORDER.index(a), _TIER_ORDER.index(b))]


def _render_circuit_mpl(
        circuit: Any, cfg: "ViewerConfig", *, alt_text: str) -> str:
    """Draw ``circuit`` via matplotlib and embed it in HTML.

    Honours ``cfg.figure_format``: ``"svg"`` emits inline SVG markup,
    ``"png"`` emits a base64 data URL inside an ``<img>`` tag.
    """
    fold_val = cfg.circuit_fold if cfg.circuit_fold > 0 else -1
    fig = circuit.draw(output="mpl", scale=cfg.circuit_scale, fold=fold_val)
    if cfg.figure_format == "svg":
        return _figure_to_inline_svg(fig)
    return (
        f'<img src="{_figure_to_data_url_png(fig)}" '
        f'alt="{alt_text}" style="max-width:100%;">'
    )


def _render_circuit_text(circuit: Any) -> str:
    """Draw ``circuit`` via the ASCII text drawer and wrap in a ``<pre>``."""
    text = str(circuit.draw(output="text", fold=-1))
    return f'<pre class="qecx-circuit-text">{html.escape(text)}</pre>'


def _render_circuit_placeholder(
        variant_meta: dict, cfg: "ViewerConfig") -> str:
    """Emit a styled placeholder block with a copy-line for explicit rendering."""
    return (
        f'<div class="qecx-circuit-placeholder">'
        f'<strong>Circuit not rendered automatically</strong>: '
        f'{variant_meta["qubit_count"]} qubits, '
        f'{variant_meta["gate_count"]} gates.<br>'
        f'To render: <code>{html.escape(variant_meta["copy_line"])}</code>'
        f'</div>'
    )


def _render_circuit_at_tier(
        circuit: Any, tier: str, cfg: "ViewerConfig", *,
        variant_meta: dict) -> str:
    """Dispatch to one of the three render paths based on ``tier``."""
    if tier == "mpl":
        # The name carries document-controlled keys, so it is escaped before
        # reaching an HTML attribute.
        alt = f'Circuit: {_html_escape(str(variant_meta.get("name", "")))}'
        return _render_circuit_mpl(circuit, cfg, alt_text=alt)
    if tier == "text":
        return _render_circuit_text(circuit)
    return _render_circuit_placeholder(variant_meta, cfg)


@dataclass
class ViewerConfig:
    """Render-tuning configuration for :class:`QECXViewer`.

    Attributes:
        circuit_mode (Literal["auto", "mpl", "text", "none"]): How circuits
            render in HTML output. ``"auto"`` runs a gate-count cascade per
            variant and across the document, picking matplotlib (``"mpl"``),
            ASCII text drawer (``"text"``), or a styled placeholder block.
            ``"mpl"`` / ``"text"`` / ``"none"`` force the named tier and
            skip the cascade; ``"none"`` suppresses circuit rendering
            entirely.
        circuit_mpl_max_per_variant (int): Gate count above which a single
            variant is downgraded from ``"mpl"`` to ``"text"`` under
            ``"auto"``.
        circuit_text_max_per_variant (int): Gate count above which a single
            variant is downgraded from ``"text"`` to ``"placeholder"`` under
            ``"auto"``.
        circuit_mpl_total_budget (int): Document-wide gate count above which
            every variant is downgraded from ``"mpl"`` to ``"text"`` under
            ``"auto"``. Bounds the aggregate cost of rendering the whole
            document in one notebook cell.
        circuit_text_total_budget (int): Document-wide gate count above which
            every variant is downgraded from ``"text"`` to ``"placeholder"``
            under ``"auto"``.
        circuit_scale (float): Initial scale factor for matplotlib circuit
            images. The HTML viewer's slider scales relative to this value.
        circuit_fold (int): Number of layers after which circuit rendering
            wraps. ``-1`` disables folding.
        figure_format (Literal["png", "svg"]): Embedding format for matplotlib
            figure output (circuits + layouts) inside HTML rendering. ``"png"``
            (default) emits a base64 data URL; ``"svg"`` emits inline SVG markup
            with text rendered as vector paths for consistent display across
            hosts.
        qubit_indices (bool | None): Whether ``draw_layout`` annotates each
            qubit dot with its register index. ``None`` (default) lets the
            data-qubit count drive the choice via ``qubit_indices_max_n``.
        qubit_indices_max_n (int): Data-qubit count above which
            ``qubit_indices=None`` resolves to ``False``; the annotation
            layer becomes visually crowded past this threshold.
        layout_figsize (tuple[float, float] | None): Default ``(width,
            height)`` in inches for ``draw_layout`` figures. ``None``
            triggers an adaptive size derived from the layout's coordinate
            range.
    """

    circuit_mode: Literal["auto", "mpl", "text", "none"] = "auto"
    circuit_mpl_max_per_variant: int = 300
    circuit_text_max_per_variant: int = 3000
    circuit_mpl_total_budget: int = 500
    circuit_text_total_budget: int = 5000
    circuit_scale: float = 0.8
    circuit_fold: int = -1
    figure_format: Literal["png", "svg"] = "png"
    qubit_indices: bool | None = None
    qubit_indices_max_n: int = 50
    layout_figsize: tuple[float, float] | None = None


# Mutable module-level singleton. Users can mutate fields directly to set
# notebook-wide defaults (e.g. ``DEFAULT_VIEWER_CONFIG.circuit_mode = "text"``).
# ``QECXFile.view`` and ``QECXViewer.__init__`` (when given no config) take a
# shallow copy via ``replace``, so later mutations of this singleton do not
# affect existing viewer instances.
DEFAULT_VIEWER_CONFIG = ViewerConfig()


@dataclass(frozen=True)
class _VariantLookup:
    """Outcome of a variant lookup: what resolved, under which key, and why not.

    A lookup that resolves carries a ``variant``; a lookup that fails on
    addressing carries an ``error`` and no ``variant``; a lookup whose
    addressing is well formed but whose variant name is not declared carries
    neither, which callers report as a plain absence.

    Attributes:
        variant (dict | None): The resolved variant body, or ``None``.
        outer_key (str | None): Key the lookup addressed, including one
            auto-selected from a single declaration. ``None`` for flat
            operations and for keys that could not be selected.
        error (str | None): Message describing an addressing failure, or
            ``None``.
    """

    variant: dict | None
    outer_key: str | None
    error: str | None


def _variant_lookup_failure(component: str, variant_name: str,
                            outer_key: str | None,
                            lookup: _VariantLookup) -> str:
    """Diagnostic for a variant lookup that did not resolve.

    Args:
        component (str): Operation name the lookup addressed.
        variant_name (str): Variant name the lookup addressed.
        outer_key (str | None): Key the caller requested, named in the
            diagnostic when the lookup selected none.
        lookup (_VariantLookup): Outcome of a lookup that carries no
            ``variant``.

    Returns:
        str: The addressing error, or a message naming the full address of
            a variant the addressed declaration does not declare.
    """
    if lookup.error is not None:
        return lookup.error
    else:
        # Addressing is well formed and the variant name is not declared.
        key = lookup.outer_key if lookup.outer_key is not None else outer_key
        return _variant_not_found_message(component, key, variant_name)


def _gate_not_found_message(gate_name: str) -> str:
    """Diagnostic for a gate name absent from ``operations.logical_gates``."""
    return f"Gate '{gate_name}' not found in logical_gates."


def _field_not_found_message(field_name: str) -> str:
    """Diagnostic for a field name absent from the ``code`` section."""
    return f"Field '{field_name}' not found in code section."


class QECXViewer:
    """Display surface for a QECXFile (terminal summaries, Jupyter HTML, ...).

    Args:
        qecx_file (QECXFile): The loaded document this viewer renders.
        config (ViewerConfig | None): Render configuration. When ``None``
            (default), a fresh copy of ``DEFAULT_VIEWER_CONFIG`` is taken
            at construction time so post-construction mutations to the
            singleton do not affect this instance.
    """

    @beartype
    def __init__(
        self,
        qecx_file: "QECXFile",
        config: ViewerConfig | None = None,
    ) -> None:
        self.qecx_file = qecx_file
        self.config = (
            config
            if config is not None
            else replace(DEFAULT_VIEWER_CONFIG)
        )

    def _resolve_config(self, **overrides: Any) -> ViewerConfig:
        """Return the per-instance config, with optional per-call overrides."""
        return replace(self.config, **overrides) if overrides else self.config

    # -- Terminal display --------------------------------------------------

    @beartype
    def summary(self, file: Any = None) -> None:
        """Print a structured overview of the document to a text stream.

        Uses ``rich`` for formatting if the library is importable, otherwise
        falls back to plain text. When the document's top-level
        ``required_features`` names format features this package does not
        know, the overview includes a notice naming them.

        Args:
            file (Any): Writable text stream to print to. ``None`` (default)
                uses ``sys.stdout``.
        """
        if _HAS_RICH:
            self._summary_rich(file=file)
        else:
            self._summary_plain(file=file)

    def _summary_plain(self, file: Any = None) -> None:
        out = file or sys.stdout
        p = print
        version = self.qecx_file._data.get("qec_version", "")

        # Title
        ver_str = f"  QECX v{version}" if version else ""
        code_type = _friendly_code_type(self.qecx_file.code_type)
        p(f"{self.qecx_file.name}  --  {code_type}"
          f"  n={self.qecx_file.n}  k={self.qecx_file.k}"
          f"  d={_format_distance(self.qecx_file.d)}{ver_str}", file=out)
        notice = _unknown_features_notice(self.qecx_file._data)
        if notice:
            p(notice, file=out)
        p("-" * 60, file=out)

        # --- Code ---
        p("Code", file=out)
        code = self.qecx_file.code
        for field in ("H_X", "H_Z", "stabilizer_generators", "gauge_generators",
                      "gauge_X", "gauge_Z"):
            val = code.get(field)
            if val is None:
                continue
            shape = _matrix_shape(val)
            if shape:
                p(f"  {field}: {shape[0]}x{shape[1]}", file=out)
            elif isinstance(val, list):
                p(f"  {field}: {len(val)} entries", file=out)
        log_ops = code.get("logical_operators", {})
        for basis in ("X", "Z"):
            ops = log_ops.get(basis, [])
            if ops:
                if len(ops) <= 3:
                    p(f"  Logical {basis}: {', '.join(ops)}", file=out)
                else:
                    p(f"  Logical {basis}: {len(ops)} operators", file=out)

        # --- Registers ---
        p("", file=out)
        p("Registers", file=out)
        rt = self.qecx_file.register_template
        pcb = rt.get("per_code_block", {})
        glob = rt.get("global", {})
        if pcb:
            p("  Per Code Block:", file=out)
            data_qreg = pcb.get("data_qreg", {})
            if data_qreg:
                purpose = f" ({data_qreg['purpose']})" if "purpose" in data_qreg else ""
                p(f"    data_qreg[{data_qreg.get('size', '?')}]{purpose}", file=out)
            for reg_type in ("ancilla_qregs", "cregs"):
                for name, entry in pcb.get(reg_type, {}).items():
                    purpose = f" ({entry['purpose']})" if "purpose" in entry else ""
                    p(f"    {name}[{entry.get('size', '?')}]{purpose}", file=out)
        if glob:
            p("  Global:", file=out)
            for reg_type in ("ancilla_qregs", "cregs"):
                for name, entry in glob.get(reg_type, {}).items():
                    purpose = f" ({entry['purpose']})" if "purpose" in entry else ""
                    p(f"    {name}[{entry.get('size', '?')}]{purpose}", file=out)

        # --- Qubit Layout ---
        ql = self.qecx_file.qubit_layout
        if ql:
            _format_layout_plain(_extract_layout_metadata(ql), out)

        # --- Operations ---
        p("", file=out)
        p("Operations", file=out)
        comps = self.qecx_file.operations
        for comp_name in ("state_preparation", "syndrome_measurement",
                          "data_measurement", "reset"):
            comp = comps.get(comp_name)
            if comp is None:
                continue
            friendly = _friendly_operation(comp_name)
            if comp_name in _KEYED_DV_TYPES:
                kind = "basis" if comp_name == "data_measurement" else "state"
                key_summaries: list[str] = []
                for outer_key, inner in comp.items():
                    if not isinstance(inner, dict):
                        continue
                    n_var = len(inner.get("variants", {}) or {})
                    default = inner.get("default", "")
                    friendly_key = _friendly_state_key(outer_key, kind)
                    key_summaries.append(
                        f"{friendly_key}: {n_var} variant"
                        f"{'s' if n_var != 1 else ''} (default {default})"
                    )
                p(f"  {friendly:30s} {'; '.join(key_summaries)}", file=out)
            else:
                variants = comp.get("variants", {})
                default = comp.get("default", "")
                n_var = len(variants)
                p(f"  {friendly:30s} {n_var} variant{'s' if n_var != 1 else ''}  default: {default}", file=out)

        # Logical gates
        gates = comps.get("logical_gates", {})
        if gates:
            gate_info: list[str] = []
            for gname, groups in gates.items():
                if len(groups) > 1:
                    gate_info.append(f"{gname}({len(groups)})")
                else:
                    gate_info.append(gname)
            p(f"  {'Logical Gates':30s} {', '.join(gate_info)}", file=out)

        # Logical measurement
        lm = comps.get("logical_measurement", {})
        if lm:
            obs_names = ", ".join(lm.keys())
            p(f"  {'Logical Measurement':30s} {obs_names}", file=out)

        # --- Error Correction Cycle ---
        ecc = self.qecx_file._data.get("error_correction_cycle")
        if isinstance(ecc, dict):
            p("", file=out)
            p("Error Correction Cycle", file=out)
            ecc_default = ecc.get("default", "")
            variants = ecc.get("variants", {})
            for vname, variant in variants.items():
                if not isinstance(variant, dict):
                    continue
                ft = variant.get("fault_tolerant")
                ft_str = " (FT)" if ft else " (non-FT)"
                default_str = " (default)" if vname == ecc_default else ""
                p(f"  {vname}{default_str}{ft_str}", file=out)
                desc = variant.get("description")
                if desc:
                    p(f"    {desc}", file=out)
                steps = variant.get("steps", [])
                for si, step in enumerate(steps):
                    meas = step.get("measurement", "?")
                    repeat = step.get("repeat")
                    line = f"    Step {si + 1}: syndrome_measurement.{meas}"
                    if repeat is not None:
                        ref_path, resolved = _resolve_parametric_ref(repeat, self.qecx_file._data)
                        if isinstance(repeat, dict) and "ref" in repeat:
                            line += f" x {ref_path}"
                            if resolved is not None:
                                line += f" = {resolved}"
                        else:
                            line += f" x {repeat}"
                    p(line, file=out)

        # --- Decoders ---
        # Slug names read raw: no ref resolution needed just to list them.
        decoders = self.qecx_file._data.get("decoder_config")
        if isinstance(decoders, dict) and decoders:
            p(f"Decoders: {', '.join(self._decoder_label(s) for s in decoders)}", file=out)

        # --- Properties ---
        props = self.qecx_file.properties
        if props:
            p("", file=out)
            p("Properties", file=out)
            _PROP_KEYS = ("author", "creator", "license", "description",
                          "references", "uuid", "created_date")
            for key in _PROP_KEYS:
                val = props.get(key)
                if val is None:
                    continue
                if key == "references" and isinstance(val, list):
                    p(f"  {_friendly_property(key)}:", file=out)
                    for entry in val:
                        p(f"    - {_format_reference_entry(entry)}", file=out)
                    continue
                if isinstance(val, list):
                    val = ", ".join(str(v) for v in val)
                p(f"  {_friendly_property(key)}: {val}", file=out)
            shown = set(_PROP_KEYS)
            for key, val in props.items():
                if key not in shown:
                    if isinstance(val, list):
                        val = ", ".join(str(v) for v in val)
                    p(f"  {key}: {val}", file=out)

    def _summary_rich(self, file: Any = None) -> None:
        console = Console(file=file)
        code = self.qecx_file.code
        version = self.qecx_file._data.get("qec_version", "")

        # Title
        title = Text()
        title.append(self.qecx_file.name, style="bold cyan")
        title.append(f"  --  {_friendly_code_type(self.qecx_file.code_type)}  ", style="dim")
        title.append(f"n={self.qecx_file.n}  k={self.qecx_file.k}  d={_format_distance(self.qecx_file.d)}", style="green")
        if version:
            title.append(f"  QECX v{version}", style="dim")
        console.print(title)
        notice = _unknown_features_notice(self.qecx_file._data)
        if notice:
            # A Text object: brackets in a feature name are not read as markup.
            console.print(Text(notice, style="bold red"))
        console.rule(style="dim")

        # Build tree
        tree = Tree("[bold]Sections")

        # --- Code ---
        code_branch = tree.add("[bold yellow]Code")
        for field in ("H_X", "H_Z", "stabilizer_generators", "gauge_generators",
                      "gauge_X", "gauge_Z"):
            val = code.get(field)
            if val is None:
                continue
            shape = _matrix_shape(val)
            if shape:
                code_branch.add(f"{field}: [cyan]{shape[0]}x{shape[1]}[/] dense" if isinstance(val, list)
                                else f"{field}: [cyan]{shape[0]}x{shape[1]}[/] sparse")
            elif isinstance(val, list):
                code_branch.add(f"{field}: [cyan]{len(val)}[/] entries")
        log_ops = code.get("logical_operators", {})
        for basis in ("X", "Z"):
            ops = log_ops.get(basis, [])
            if ops:
                if len(ops) <= 3:
                    code_branch.add(f"Logical {basis}: [magenta]{', '.join(ops)}[/]")
                else:
                    code_branch.add(f"Logical {basis}: [magenta]{len(ops)} operators[/]")

        # --- Registers ---
        reg_branch = tree.add("[bold yellow]Registers")
        rt = self.qecx_file.register_template
        pcb = rt.get("per_code_block", {})
        glob = rt.get("global", {})
        if pcb:
            pcb_branch = reg_branch.add("[dim]Per Code Block[/]")
            data_qreg = pcb.get("data_qreg", {})
            if data_qreg:
                purpose = f" [dim]({data_qreg['purpose']})[/]" if "purpose" in data_qreg else ""
                pcb_branch.add(f"data_qreg\\[[cyan]{data_qreg.get('size', '?')}[/]]{purpose}")
            for reg_type in ("ancilla_qregs", "cregs"):
                for name, entry in pcb.get(reg_type, {}).items():
                    purpose = f" [dim]({entry['purpose']})[/]" if "purpose" in entry else ""
                    pcb_branch.add(f"{name}\\[[cyan]{entry.get('size', '?')}[/]]{purpose}")
        if glob:
            glob_branch = reg_branch.add("[dim]Global[/]")
            for reg_type in ("ancilla_qregs", "cregs"):
                for name, entry in glob.get(reg_type, {}).items():
                    purpose = f" [dim]({entry['purpose']})[/]" if "purpose" in entry else ""
                    glob_branch.add(f"{name}\\[[cyan]{entry.get('size', '?')}[/]]{purpose}")

        # --- Qubit Layout ---
        ql = self.qecx_file.qubit_layout
        if ql:
            _format_layout_rich(_extract_layout_metadata(ql), tree)

        # --- Operations ---
        comp_branch = tree.add("[bold yellow]Operations")
        comps = self.qecx_file.operations
        for comp_name in ("state_preparation", "syndrome_measurement",
                          "data_measurement", "reset"):
            comp = comps.get(comp_name)
            if comp is None:
                continue
            friendly = _friendly_operation(comp_name)
            if comp_name in _KEYED_DV_TYPES:
                kind = "basis" if comp_name == "data_measurement" else "state"
                op_node = comp_branch.add(f"{friendly}")
                for outer_key, inner in comp.items():
                    if not isinstance(inner, dict):
                        continue
                    variants = inner.get("variants", {}) or {}
                    default = inner.get("default", "")
                    n_var = len(variants)
                    var_names = ", ".join(variants.keys())
                    op_node.add(
                        f"[cyan]{_friendly_state_key(outer_key, kind)}[/]  "
                        f"[dim]{n_var} variant{'s' if n_var != 1 else ''}[/]"
                        f"  default: [green]{default}[/]  ({var_names})"
                    )
            else:
                variants = comp.get("variants", {})
                default = comp.get("default", "")
                n_var = len(variants)
                var_names = ", ".join(variants.keys())
                comp_branch.add(
                    f"{friendly}  [dim]{n_var} variant{'s' if n_var != 1 else ''}[/]"
                    f"  default: [green]{default}[/]  ({var_names})"
                )

        gates = comps.get("logical_gates", {})
        if gates:
            gate_info: list[str] = []
            for gname, groups in gates.items():
                n_groups = len(groups)
                if n_groups == 1:
                    gate_info.append(gname)
                else:
                    gate_info.append(f"{gname}({n_groups})")
            comp_branch.add(f"Logical Gates  [cyan]{', '.join(gate_info)}[/]")

        lm = comps.get("logical_measurement", {})
        if lm:
            comp_branch.add(f"Logical Measurement  [cyan]{', '.join(lm.keys())}[/]")

        # --- Error Correction Cycle ---
        ecc = self.qecx_file._data.get("error_correction_cycle")
        if isinstance(ecc, dict):
            ecc_branch = tree.add("[bold yellow]Error Correction Cycle")
            ecc_default = ecc.get("default", "")
            variants = ecc.get("variants", {})
            for vname, variant in variants.items():
                if not isinstance(variant, dict):
                    continue
                ft = variant.get("fault_tolerant")
                ft_str = " [cyan](FT)[/]" if ft else " [dim](non-FT)[/]"
                marker = " [green](default)[/]" if vname == ecc_default else ""
                vnode = ecc_branch.add(f"{vname}{marker}{ft_str}")
                desc = variant.get("description")
                if desc:
                    vnode.add(f"[dim]{desc}[/]")
                steps = variant.get("steps", [])
                for si, step in enumerate(steps):
                    meas = step.get("measurement", "?")
                    repeat = step.get("repeat")
                    line = f"Step {si + 1}: syndrome_measurement.[bold]{meas}[/]"
                    if repeat is not None:
                        ref_path, resolved = _resolve_parametric_ref(repeat, self.qecx_file._data)
                        if isinstance(repeat, dict) and "ref" in repeat:
                            line += f" x [cyan]{ref_path}[/]"
                            if resolved is not None:
                                line += f" = {resolved}"
                        else:
                            line += f" x {repeat}"
                    vnode.add(line)

        # --- Decoders ---
        # Slug names read raw: no ref resolution needed just to list them.
        decoders = self.qecx_file._data.get("decoder_config")
        if isinstance(decoders, dict) and decoders:
            dec_branch = tree.add("[bold yellow]Decoders")
            for slug in decoders:
                dec_branch.add(f"[dim]{self._decoder_label(slug)}[/]")

        # --- Properties ---
        props = self.qecx_file.properties
        if props:
            props_branch = tree.add("[bold yellow]Properties")
            _PROP_KEYS = ("author", "creator", "license", "description",
                          "references", "uuid", "created_date")
            for key in _PROP_KEYS:
                val = props.get(key)
                if val is None:
                    continue
                if key == "references" and isinstance(val, list):
                    refs_node = props_branch.add(f"{_friendly_property(key)}")
                    for entry in val:
                        refs_node.add(f"[dim]{_format_reference_entry(entry)}[/]")
                    continue
                if isinstance(val, list):
                    val = ", ".join(str(v) for v in val)
                props_branch.add(f"{_friendly_property(key)}: [dim]{val}[/]")
            shown = set(_PROP_KEYS)
            for key, val in props.items():
                if key not in shown:
                    if isinstance(val, list):
                        val = ", ".join(str(v) for v in val)
                    props_branch.add(f"{key}: [dim]{val}[/]")

        console.print(tree)

    # -- Drill-down: code section ------------------------------------------

    @beartype
    def show_code(self, file: Any = None) -> None:
        """Display the ``code`` section in detail.

        Renders every populated matrix field (``H_X``, ``H_Z``,
        ``stabilizer_generators``, ``gauge_generators``, ``gauge_X``,
        ``gauge_Z``) and the logical operators.

        Args:
            file (Any): Writable text stream to print to. ``None`` (default)
                uses ``sys.stdout``.
        """
        out = file or sys.stdout
        code = self.qecx_file.code
        p = print

        p(f"Code Section: {self.qecx_file.name}", file=out)
        p("=" * 50, file=out)
        p(f"Type: {_friendly_code_type(self.qecx_file.code_type)}"
          f"    n={self.qecx_file.n}    k={self.qecx_file.k}"
          f"    d={_format_distance(self.qecx_file.d)}", file=out)

        for field in ("H_X", "H_Z", "stabilizer_generators", "gauge_generators",
                      "gauge_X", "gauge_Z"):
            val = code.get(field)
            if val is None:
                continue
            shape = _matrix_shape(val)
            if shape:
                p(f"\n{field} ({shape[0]}x{shape[1]}):", file=out)
                p(_format_matrix_plain(val), file=out)
            elif isinstance(val, list):
                p(f"\n{field} ({len(val)} entries):", file=out)
                for i, entry in enumerate(val[:20]):
                    p(f"  {entry}", file=out)
                if len(val) > 20:
                    p(f"  ... ({len(val)} total)", file=out)

        log_ops = code.get("logical_operators", {})
        if log_ops:
            p("\nLogical Operators:", file=out)
            for basis in ("X", "Z"):
                ops = log_ops.get(basis, [])
                for i, op in enumerate(ops):
                    p(f"  {basis}{chr(0x2081 + i) if len(ops) > 1 else ''}: {op}", file=out)

    # -- Drill-down: show_matrix -------------------------------------------

    @beartype
    def show_matrix(self, field_name: str, file: Any = None) -> None:
        """Display a single binary matrix field from the ``code`` section.

        Args:
            field_name (str): Name of the field to display (e.g. ``"H_X"``,
                ``"H_Z"``, ``"gauge_X"``). If the field is absent from the
                document, a short "not found" message is printed instead.
            file (Any): Writable text stream to print to. ``None`` (default)
                uses ``sys.stdout``.
        """
        out = file or sys.stdout
        val = self.qecx_file.code.get(field_name)
        if val is None:
            print(_field_not_found_message(field_name), file=out)
            return
        shape = _matrix_shape(val)
        if shape:
            print(f"{field_name} ({shape[0]}x{shape[1]}):", file=out)
        else:
            print(f"{field_name}:", file=out)
        print(_format_matrix_plain(val, max_rows=100), file=out)

    # -- Drill-down: variants ----------------------------------------------

    def _select_outer_key(
        self, component: str, comp: dict, outer_key: str | None, label: str,
    ) -> tuple[str | None, str | None]:
        """Pick the key addressing one declaration inside a keyed operation.

        A key is auto-selected when the operation declares exactly one.

        Args:
            component (str): Operation name, for the diagnostic.
            comp (dict): The operation's declarations, keyed by outer key.
            outer_key (str | None): Requested key, or ``None`` to auto-select.
            label (str): What the key names in this operation (e.g. ``"gate"``).

        Returns:
            tuple[str | None, str | None]: The selected key and ``None``, or
                ``None`` and a message naming the declared keys.
        """
        if outer_key is None:
            if len(comp) == 1:
                return next(iter(comp)), None
            return None, (
                f"Operation '{component}' declares more than one {label}; "
                f"pass outer_key to select one. Declared: {', '.join(comp)}."
            )
        if outer_key not in comp:
            return None, (
                f"Operation '{component}' has no {label} '{outer_key}'. "
                f"Declared: {', '.join(comp)}."
            )
        return outer_key, None

    def _resolve_variant(
        self, component: str, variant_name: str, outer_key: str | None = None,
    ) -> _VariantLookup:
        """Look up a variant body across flat, keyed, and logical-addressing layouts.

        ``outer_key`` addresses the declaration holding the variant: a
        prepared or reset state, a measurement basis, a gate name, or an
        observable. When omitted and the operation declares exactly one, that
        one is used; flat operations take no key. Addressing failures are
        reported in the returned lookup rather than raised, so display
        callers can print what accessors raise; an operation the file does
        not declare is one such failure.
        """
        operations = self.qecx_file.operations
        if component not in operations:
            return _VariantLookup(None, None, (
                f"Operation '{component}' is not declared in this file."
            ))
        comp = operations[component]
        if not isinstance(comp, dict) or not comp:
            return _VariantLookup(None, None, None)

        # Keyed default/variants (state_preparation, reset, data_measurement)
        if component in _KEYED_DV_TYPES:
            label = "basis" if component == "data_measurement" else "state"
            key, error = self._select_outer_key(component, comp, outer_key, label)
            if key is None:
                return _VariantLookup(None, None, error)
            inner = comp[key]
            variants = inner.get("variants") if isinstance(inner, dict) else None
            if not isinstance(variants, dict):
                return _VariantLookup(None, key, None)
            return _VariantLookup(variants.get(variant_name), key, None)

        # Flat default/variants: syndrome_measurement is the only operation
        # with this shape.
        if isinstance(comp.get("variants"), dict):
            if outer_key is not None:
                return _VariantLookup(None, None, (
                    f"Operation '{component}' declares its variants directly "
                    f"and takes no outer key; got outer_key='{outer_key}'."
                ))
            return _VariantLookup(comp["variants"].get(variant_name), None, None)

        # Logical addressing (logical_gates, logical_measurement): each key
        # names a gate or an observable declaring one variant set per operand
        # group, so a variant name is group-precise only within one key.
        label = _LOGICAL_KEY_LABELS.get(component, "entry")
        key, error = self._select_outer_key(component, comp, outer_key, label)
        if key is None:
            return _VariantLookup(None, None, error)
        groups = comp[key]
        if not isinstance(groups, list):
            return _VariantLookup(None, key, None)
        matches = [
            (index, group["variants"][variant_name])
            for index, group in enumerate(groups)
            if isinstance(group, dict)
            and isinstance(group.get("variants"), dict)
            and variant_name in group["variants"]
        ]
        if not matches:
            return _VariantLookup(None, key, None)
        if len(matches) > 1:
            return _VariantLookup(None, key, _ambiguous_group_message(
                component, key, variant_name,
                [index for index, _ in matches], label,
            ))
        return _VariantLookup(matches[0][1], key, None)

    def _resolve_reference_key(self, key: str) -> dict | None:
        """Return the ``properties.references`` entry whose ``key`` matches, or ``None``."""
        for entry in self.qecx_file.properties.get("references", []):
            if isinstance(entry, dict) and entry.get("key") == key:
                return entry
        return None

    def _html_variant_references(self, variant: dict) -> str:
        """Render a variant's resolved references as a collapsible block, or empty string."""
        refs = variant.get("references", [])
        if not refs:
            return ""
        parts = ['<details><summary>References</summary>', "<ul>"]
        for key in refs:
            entry = self._resolve_reference_key(key)
            # Unresolved keys fall back to the bare key (escaped).
            rendered = (
                _format_reference_entry_html(entry)
                if entry is not None else _html_escape(key)
            )
            parts.append(f"<li>{rendered}</li>")
        parts.append("</ul></details>")
        return "\n".join(parts)

    @beartype
    def show_variant(self, component: str, variant_name: str,
                     draw_circuit: bool = True,
                     circuit_scale: float | None = None,
                     circuit_fold: int | None = None,
                     file: Any = None, *, outer_key: str | None = None,
                     **overrides: Any) -> None:
        """Display a specific operation variant with QASM and optional circuit diagram.

        Args:
            component (str): Operation name (e.g. ``"syndrome_measurement"``).
            variant_name (str): Variant name within the operation (e.g. ``"sequential"``).
            draw_circuit (bool): If ``True`` and Qiskit is available, also render an
                ASCII circuit diagram below the QASM source.
            circuit_scale (float | None): Scale factor for matplotlib circuit rendering;
                ``None`` (default) falls back to ``cfg.circuit_scale``.
            circuit_fold (int | None): Number of layers before folding in text output;
                ``None`` (default) falls back to ``cfg.circuit_fold`` (``-1`` disables
                folding).
            file (Any): Writable text stream to print to. ``None`` (default)
                uses ``sys.stdout``.
            outer_key (str | None): Key addressing the variant's declaration
                within the operation: a prepared or reset state, a
                measurement basis, a gate name, or an observable. When
                omitted and the operation declares exactly one such key, that
                key is used; flat operations take no key. Addressing failures
                and absent variants print a diagnostic and return, leaving
                the display path free of exceptions.
            **overrides: Per-call ``ViewerConfig`` field overrides.
        """
        cfg = self._resolve_config(**overrides)
        if circuit_scale is None:
            circuit_scale = cfg.circuit_scale
        if circuit_fold is None:
            circuit_fold = cfg.circuit_fold
        out = file or sys.stdout
        lookup = self._resolve_variant(component, variant_name, outer_key=outer_key)
        variant = lookup.variant
        if variant is None:
            print(
                _variant_lookup_failure(component, variant_name, outer_key, lookup),
                file=out,
            )
            return

        p = print
        # Header: for a keyed operation it also carries the selected state,
        # basis, gate or observable.
        header = f"{_friendly_operation(component)}"
        if lookup.outer_key is not None:
            if component in _KEYED_DV_TYPES:
                kind = "basis" if component == "data_measurement" else "state"
                header += f" {_friendly_state_key(lookup.outer_key, kind)}"
            else:
                header += f" {lookup.outer_key}"
        p(f"{header} / {variant_name}", file=out)
        p("=" * 50, file=out)

        if "description" in variant:
            p(f"Description: {variant['description']}", file=out)
        p(f"Fault-tolerant: {'Yes' if variant.get('fault_tolerant') else 'No'}", file=out)

        if "result_creg" in variant:
            p(f"Result creg: {variant['result_creg']}", file=out)

        # Readout declarations: an empty field is stored content, shown as such.
        for field_name, label in _READOUT_FIELDS:
            entries = variant.get(field_name)
            if entries is not None:
                p(f"{label}: {_format_readout_entries(entries)}", file=out)

        # Registers
        qregs = variant.get("qregs", {})
        cregs = variant.get("cregs", {})
        if qregs or cregs:
            p("\nRegisters:", file=out)
            for name, entry in qregs.items():
                scope = entry.get("scope", "?")
                ref = entry.get("ref", "")
                size = entry.get("size")
                info = f"scope={scope}"
                if ref:
                    info += f", ref={ref}"
                if size:
                    info += f", size={size}"
                bi = entry.get("block_index")
                if bi is not None:
                    info += f", block={bi}"
                p(f"  qreg {name}: {info}", file=out)
            for name, entry in cregs.items():
                scope = entry.get("scope", "?")
                size = entry.get("size")
                purpose = entry.get("purpose", "")
                info = f"scope={scope}"
                if size:
                    info += f", size={size}"
                if purpose:
                    info += f", purpose={purpose}"
                p(f"  creg {name}: {info}", file=out)

        # QASM
        qasm = variant.get("qasm")
        if qasm and isinstance(qasm, str):
            p("", file=out)
            if _HAS_RICH and out is sys.stdout:
                console = Console()
                console.print(Syntax(qasm, "text", theme="monokai", line_numbers=True,
                                     word_wrap=False))
            else:
                p("QASM:", file=out)
                for i, line in enumerate(qasm.splitlines(), 1):
                    p(f"  {i:3d} | {line}", file=out)

            # Stdout cannot embed a matplotlib figure, so the cascade is
            # HTML-only here: ``circuit_mode == "none"`` suppresses the
            # block entirely, and any other mode falls through to the
            # text drawer.
            if draw_circuit and _HAS_QASM3 and cfg.circuit_mode != "none":
                try:
                    circuit = _qasm3.loads(qasm)
                    p("\nCircuit:", file=out)
                    fold_val = circuit_fold if circuit_fold > 0 else -1
                    p(str(circuit.draw(output="text", fold=fold_val)), file=out)
                except Exception as e:
                    p(f"\n(Circuit drawing failed: {e})", file=out)

        # References render last, after the register listing, in plain style.
        refs = variant.get("references", [])
        if refs:
            p("\nReferences:", file=out)
            for key in refs:
                entry = self._resolve_reference_key(key)
                rendered = _format_reference_entry(entry) if entry is not None else key
                p(f"  - {rendered}", file=out)

    # -- Drill-down: gates -------------------------------------------------

    @beartype
    def show_gate(self, gate_name: str, draw_circuit: bool = True,
                  circuit_scale: float | None = None,
                  circuit_fold: int | None = None,
                  file: Any = None, **overrides: Any) -> None:
        """Display a logical gate's operand groups and variants.

        For each operand group of the gate, prints the operand description
        and the QASM of every variant; when ``draw_circuit`` is ``True`` and
        Qiskit is available, an ASCII circuit diagram is appended to each
        variant.

        Args:
            gate_name (str): Gate name as it appears under
                ``operations.logical_gates`` (e.g. ``"cx"``, ``"h"``).
            draw_circuit (bool): If ``True`` and Qiskit is available, render an
                ASCII circuit diagram for each variant's QASM.
            circuit_scale (float | None): Scale factor for matplotlib circuit rendering;
                ``None`` (default) falls back to ``cfg.circuit_scale``.
            circuit_fold (int | None): Number of layers before folding in text output;
                ``None`` (default) falls back to ``cfg.circuit_fold`` (``-1`` disables
                folding).
            file (Any): Writable text stream to print to. ``None`` (default)
                uses ``sys.stdout``.
            **overrides: Per-call ``ViewerConfig`` field overrides.
        """
        cfg = self._resolve_config(**overrides)
        if circuit_scale is None:
            circuit_scale = cfg.circuit_scale
        if circuit_fold is None:
            circuit_fold = cfg.circuit_fold
        out = file or sys.stdout
        gates = self.qecx_file.operations.get("logical_gates", {})
        groups = gates.get(gate_name)
        if groups is None:
            print(_gate_not_found_message(gate_name), file=out)
            return

        p = print
        p(f"Logical Gate: {gate_name}", file=out)
        p("=" * 50, file=out)

        for i, group in enumerate(groups):
            if len(groups) > 1:
                p(f"\nOperand group {i}:", file=out)

            # Operands
            operands = group.get("operands", [])
            op_str = ", ".join(_format_operand(op) for op in operands)
            p(f"Operands: [{op_str}]", file=out)
            p(f"Default: {group.get('default', '?')}", file=out)

            # Variants
            variants = group.get("variants", {})
            for vname, variant in variants.items():
                p(f"\n  Variant: {vname}", file=out)
                if "description" in variant:
                    p(f"  Description: {variant['description']}", file=out)
                p(f"  Fault-tolerant: {'Yes' if variant.get('fault_tolerant') else 'No'}", file=out)

                qasm = variant.get("qasm")
                if qasm and isinstance(qasm, str):
                    if _HAS_RICH and out is sys.stdout:
                        console = Console()
                        console.print(Syntax(qasm, "text", theme="monokai",
                                             line_numbers=True, word_wrap=False))
                    else:
                        p("  QASM:", file=out)
                        for li, line in enumerate(qasm.splitlines(), 1):
                            p(f"    {li:3d} | {line}", file=out)

                    if draw_circuit and _HAS_QASM3 and cfg.circuit_mode != "none":
                        try:
                            circuit = _qasm3.loads(qasm)
                            p("\n  Circuit:", file=out)
                            fold_val = circuit_fold if circuit_fold > 0 else -1
                            for line in str(circuit.draw(output="text", fold=fold_val)).splitlines():
                                p(f"  {line}", file=out)
                        except Exception as e:
                            p(f"\n  (Circuit drawing failed: {e})", file=out)

    def _decoder_label(self, slug: str) -> str:
        """Human-friendly ``display_name (slug)`` for a registered decoder, else the bare slug."""
        validator_cls = DecoderConfigValidator.for_slug(slug)
        if validator_cls is not None:
            return f"{validator_cls.display_name} ({slug})"
        return slug

    @beartype
    def show_decoder_config(self, file: Any = None, **overrides: Any) -> None:
        """Display the ``decoder_config`` section in detail.

        Lists each declared decoder slug with its global ``parameters`` and its
        per-detector tags, resolving every parametric reference to the value it
        addresses for display.

        Args:
            file (Any): Writable text stream to print to. ``None`` (default)
                uses ``sys.stdout``.
            **overrides: Per-call ``ViewerConfig`` field overrides.
        """
        decoders = self.qecx_file._data.get("decoder_config")
        if not isinstance(decoders, dict) or not decoders:
            return
        out = file or sys.stdout
        p = print

        p("Decoder Configuration", file=out)
        p("=" * 50, file=out)

        for slug, body in decoders.items():
            p(f"\n{self._decoder_label(slug)}", file=out)
            if not isinstance(body, dict):
                continue
            params = body.get("parameters")
            if params is not None:
                p(f"  parameters: {params}", file=out)
            for tag, anchors in body.items():
                if tag == "parameters":
                    continue
                p(f"  {tag}:", file=out)
                if not isinstance(anchors, dict):
                    p(f"    {anchors}", file=out)
                    continue
                for anchor_key, value in anchors.items():
                    for line in self._decoder_anchor_lines(anchor_key, value, html=False):
                        p(f"    {line}", file=out)

    def _decoder_anchor_lines(
            self, anchor_key: str, value: Any, *, html: bool) -> list[str]:
        """Display lines for one anchor: the resolved value first, then its ref.

        The reserved ``syndrome_measurement`` anchor nests ``{variant: {creg:
        value}}``; each innermost value renders the same way. ``html`` escapes
        text and dims the ref; plain text shows the ref in parentheses.
        """
        def esc(text: str) -> str:
            return _html_escape(text) if html else text

        if anchor_key == "syndrome_measurement" and isinstance(value, dict):
            lines = [f"{esc(anchor_key)}:"]
            for variant, cregs in value.items():
                lines.append(f"  {esc(str(variant))}:")
                if isinstance(cregs, dict):
                    for creg, cval in cregs.items():
                        lines.append(
                            f"    {esc(str(creg))}: "
                            f"{self._format_decoder_value(cval, html=html)}")
                else:
                    lines.append(f"    {esc(str(cregs))}")
            return lines
        return [f"{esc(anchor_key)}: {self._format_decoder_value(value, html=html)}"]

    def _format_decoder_value(self, value: Any, *, html: bool) -> str:
        """Render a decoder value as the resolved value followed by its ref.

        A parametric ref shows the resolved value first, then the ref path in
        parentheses (dimmed in HTML). An unresolvable ref degrades to the path
        alone; a literal renders as-is.
        """
        resolved, ref = self._resolve_ref_parts(value)
        if ref is None:
            return _html_escape(resolved) if html else resolved
        if html:
            dim_ref = f'<span style="color:#888">({_html_escape(ref)})</span>'
            if resolved is not None:
                return f"{_html_escape(resolved)} {dim_ref}"
            return f'<span style="color:#888">{_html_escape(ref)}</span>'
        if resolved is not None:
            return f"{resolved} ({ref})"
        return ref

    def _resolve_ref_parts(self, value: Any) -> tuple[str | None, str | None]:
        """Split a decoder value into ``(resolved repr, ref path)``.

        A parametric ref yields ``(resolved repr, path)``; an unresolvable ref
        yields ``(None, path)``; a literal yields ``(repr, None)``. Resolution
        never raises, as in the error-correction-cycle section, so a
        slightly broken unvalidated file still renders.
        """
        if isinstance(value, dict) and isinstance(value.get("ref"), str):
            try:
                path, resolved = _resolve_ref(value, self.qecx_file._data)
                return str(resolved), path
            except ValueError:
                return None, value["ref"]
        return str(value), None

    # -- Circuit access ----------------------------------------------------

    @beartype
    def get_circuit(self, component: str, variant_name: str,
                    *, outer_key: str | None = None):
        """Parse a variant's QASM and return a Qiskit ``QuantumCircuit``.

        Args:
            component (str): Operation name (e.g. ``"syndrome_measurement"``).
            variant_name (str): Variant name within the operation
                (e.g. ``"sequential"``).
            outer_key (str | None): Key addressing the variant's declaration
                within the operation: a prepared or reset state, a
                measurement basis, a gate name, or an observable. When
                omitted and the operation declares exactly one such key, that
                key is used; flat operations take no key.

        Returns:
            qiskit.circuit.QuantumCircuit: The parsed circuit for the selected
                variant's inline QASM fragment.

        Raises:
            ValueError: If the file does not declare ``component``.
            ValueError: If ``outer_key`` names no declaration, is omitted for
                an operation declaring more than one, or is passed to an
                operation that takes none.
            ValueError: If the variant name is declared in more than one
                operand group of the addressed gate or observable, which
                needs a group-precise accessor.
            ValueError: If the variant cannot be resolved or carries no inline
                QASM string.
            ImportError: If the OpenQASM 3 importer is not installed.
        """
        if not _HAS_QASM3:
            raise ImportError(
                "circuit parsing needs the OpenQASM 3 importer "
                "(qiskit-qasm3-import), a core dependency of python-qecx; reinstall python-qecx."
            )
        lookup = self._resolve_variant(component, variant_name, outer_key=outer_key)
        variant = lookup.variant
        if variant is None:
            raise ValueError(
                _variant_lookup_failure(component, variant_name, outer_key, lookup)
            )
        qasm = variant.get("qasm")
        if not isinstance(qasm, str):
            tag = f"{outer_key}." if outer_key is not None else ""
            raise ValueError(
                f"Variant '{component}.{tag}{variant_name}' has no inline QASM string."
            )
        return _qasm3.loads(qasm)

    @beartype
    def get_gate_circuit(self, gate_name: str, variant_name: str,
                         group_index: int = 0):
        """Parse a logical gate variant's QASM and return a Qiskit ``QuantumCircuit``.

        Args:
            gate_name (str): Gate name as it appears under
                ``operations.logical_gates`` (e.g. ``"cx"``, ``"h"``).
            variant_name (str): Variant name within the gate's operand group
                (e.g. ``"transversal"``).
            group_index (int): Index of the operand group to select, counted
                from the front of the gate's declared groups. Only relevant
                when the gate has more than one operand group; defaults to ``0``.

        Returns:
            qiskit.circuit.QuantumCircuit: The parsed circuit for the selected
                gate variant's inline QASM fragment.

        Raises:
            ValueError: If the gate, operand group, or variant cannot be
                resolved, or if the variant carries no inline QASM string.
            ImportError: If the OpenQASM 3 importer is not installed.
        """
        if not _HAS_QASM3:
            raise ImportError(
                "circuit parsing needs the OpenQASM 3 importer "
                "(qiskit-qasm3-import), a core dependency of python-qecx; reinstall python-qecx."
            )
        gates = self.qecx_file.operations.get("logical_gates", {})
        groups = gates.get(gate_name)
        if groups is None:
            raise ValueError(f"Gate '{gate_name}' not found.")
        if not 0 <= group_index < len(groups):
            raise ValueError(
                f"Gate '{gate_name}' has {len(groups)} group(s), "
                f"index {group_index} out of range."
            )
        variant = groups[group_index].get("variants", {}).get(variant_name)
        if variant is None:
            raise ValueError(
                f"Variant '{variant_name}' not found in gate '{gate_name}' "
                f"group {group_index}."
            )
        qasm = variant.get("qasm")
        if not isinstance(qasm, str):
            raise ValueError("Gate variant has no inline QASM string.")
        return _qasm3.loads(qasm)

    # -- Cell complex visualization -----------------------------------------

    def _resolve_vertex_coordinates(
        self,
        cell_complex: dict,
        embedding: dict | None,
    ) -> list[list[float]]:
        """Return 2D vertex coordinates, using embedding or networkx fallback.

        Args:
            cell_complex: The ``cell_complex`` dict (must have ``num_vertices`` and ``edges``).
            embedding: The ``embedding`` dict, or ``None`` to trigger automatic layout.

        Returns:
            list[list[float]]: One ``[x, y]`` pair per vertex.

        Raises:
            ValueError: If the embedding has a dimension other than 2.
        """
        if embedding is not None:
            dim = embedding.get("dimension")
            if dim is not None and dim != 2:
                raise ValueError(
                    f"Only 2D embeddings are supported for visualization "
                    f"(got dimension={dim})."
                )
            coords = embedding.get("vertex_coordinates")
            if isinstance(coords, list) and len(coords) > 0:
                return coords

        # Fallback: compute layout via networkx
        import networkx as nx

        G = nx.Graph()
        nv = cell_complex.get("num_vertices", 0)
        G.add_nodes_from(range(nv))
        for edge in cell_complex.get("edges", []):
            if len(edge) == 2:
                G.add_edge(edge[0], edge[1])
        pos = nx.kamada_kawai_layout(G)
        coords_out: list[list[float]] = [[0.0, 0.0]] * nv
        for node, (x, y) in pos.items():
            if 0 <= node < nv:
                coords_out[node] = [float(x), float(y)]
        return coords_out

    def _resolve_qubit_positions(
        self,
        vertex_coords: list[list[float]],
        cell_complex: dict,
    ) -> dict[str, dict]:
        """Resolve qubit_placement to 2D positions.

        Returns:
            dict[str, dict]: Maps register name to ``{"positions": [...], "cell_type": ...}``.
        """
        import warnings

        ql = self.qecx_file.qubit_layout
        placement = ql.get("qubit_placement", {}) if ql else {}
        edges = cell_complex.get("edges", [])
        faces = cell_complex.get("faces", [])
        nv = len(vertex_coords)
        result: dict[str, dict] = {}

        for reg_name, entry in placement.items():
            if not isinstance(entry, dict):
                continue

            if "cell" in entry:
                cell_type = entry["cell"]
                mapping = entry.get("mapping", [])
                positions: list[tuple[float, float]] = []

                for qi, idx in enumerate(mapping):
                    if cell_type == "vertex":
                        if 0 <= idx < nv:
                            c = vertex_coords[idx]
                            positions.append((c[0], c[1]))
                        else:
                            warnings.warn(
                                f"Register '{reg_name}' qubit {qi}: "
                                f"vertex index {idx} out of range"
                            )
                    elif cell_type == "edge":
                        if 0 <= idx < len(edges):
                            v0, v1 = edges[idx]
                            if v0 < nv and v1 < nv:
                                c0, c1 = vertex_coords[v0], vertex_coords[v1]
                                positions.append(
                                    ((c0[0] + c1[0]) / 2, (c0[1] + c1[1]) / 2)
                                )
                            else:
                                warnings.warn(
                                    f"Register '{reg_name}' qubit {qi}: "
                                    f"edge {idx} references out-of-range vertex"
                                )
                        else:
                            warnings.warn(
                                f"Register '{reg_name}' qubit {qi}: "
                                f"edge index {idx} out of range"
                            )
                    elif cell_type == "face":
                        if 0 <= idx < len(faces):
                            fv = faces[idx].get("vertices", [])
                            valid = [vertex_coords[v] for v in fv if v < nv]
                            if valid:
                                cx = sum(c[0] for c in valid) / len(valid)
                                cy = sum(c[1] for c in valid) / len(valid)
                                positions.append((cx, cy))
                            else:
                                warnings.warn(
                                    f"Register '{reg_name}' qubit {qi}: "
                                    f"face {idx} has no valid vertices"
                                )
                        else:
                            warnings.warn(
                                f"Register '{reg_name}' qubit {qi}: "
                                f"face index {idx} out of range"
                            )

                result[reg_name] = {
                    "positions": positions,
                    "cell_type": cell_type,
                }

            elif "coordinates" in entry:
                coords = entry["coordinates"]
                positions = [(c[0], c[1]) for c in coords if len(c) >= 2]
                result[reg_name] = {"positions": positions, "cell_type": None}

        return result

    def _get_register_role(self, reg_name: str) -> str:
        """Determine the role of a register (data, syndrome, ancilla, other)."""
        if reg_name == "data_qreg":
            return "data"
        rt = self.qecx_file.register_template
        for scope in ("per_code_block", "global"):
            scope_dict = rt.get(scope, {})
            for reg_type in ("ancilla_qregs", "cregs"):
                regs = scope_dict.get(reg_type, {})
                entry = regs.get(reg_name, {})
                if isinstance(entry, dict):
                    purpose = entry.get("purpose", "")
                    if purpose == "syndrome":
                        return "syndrome"
                    if purpose:
                        return purpose
        return "other"

    @beartype
    def draw_layout(
        self,
        *,
        ax=None,
        show_vertex_indices: bool = False,
        show_qubit_indices: bool | None = None,
        show_face_indices: bool = False,
        color_map: dict[int, str] | None = None,
        default_face_color: str = "#BBBBBB",
        face_alpha: float = 0.3,
        figsize: tuple[int | float, int | float] | None = None,
        title: str | None = None,
        **overrides: Any,
    ) -> tuple:
        """Draw the cell complex: colored face polygons, edges, and qubit placement.

        Args:
            ax (matplotlib.axes.Axes | None): Existing matplotlib ``Axes`` to draw
                on. If ``None`` (default), a new Figure and Axes are created.
            show_vertex_indices (bool): Annotate each graph vertex with its index.
            show_qubit_indices (bool | None): Annotate each qubit dot with its
                register index. ``None`` (default) consults ``cfg.qubit_indices``;
                if that is also ``None``, the auto branch enables annotation for
                layouts with no more than ``cfg.qubit_indices_max_n`` data qubits.
                Pass ``True`` or ``False`` to override both.
            show_face_indices (bool): Annotate each face centroid with its face index.
            color_map (dict[int, str] | None): Override the default face colors.
                Keys are color integers; values are matplotlib color strings.
                Defaults to Paul Tol "bright".
            default_face_color (str): Color for faces that have no ``color`` field
                (default grey).
            face_alpha (float): Opacity of the face fill polygons (0--1).
            figsize (tuple[int | float, int | float] | None): ``(width, height)``
                in inches for a newly created figure. ``None`` (default) falls
                back to ``cfg.layout_figsize``; if that is also ``None``, an
                adaptive figsize is computed from vertex coordinates.
            title (str | None): Plot title. Defaults to the code name.
            **overrides: Per-call ``ViewerConfig`` field overrides.

        Returns:
            tuple: ``(fig, ax)``, the matplotlib Figure and Axes. ``plt.show()``
            is **not** called.

        Raises:
            ValueError: If the file has no ``qubit_layout``, no ``cell_complex``,
                or an explicitly non-2D embedding.
        """
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        from matplotlib.collections import LineCollection
        from matplotlib.patches import Polygon as MplPolygon

        cfg = self._resolve_config(**overrides)
        if figsize is None:
            figsize = cfg.layout_figsize

        # --- Validate and extract data ---
        ql = self.qecx_file.qubit_layout
        if not ql:
            raise ValueError("No qubit_layout section in this QECX file.")
        cell_complex = ql.get("cell_complex")
        if not isinstance(cell_complex, dict):
            raise ValueError("No cell_complex in qubit_layout.")
        embedding = ql.get("embedding")

        vertex_coords = self._resolve_vertex_coordinates(cell_complex, embedding)
        edges = cell_complex.get("edges", [])
        faces = cell_complex.get("faces", [])
        nv = len(vertex_coords)

        if color_map is None:
            color_map = dict(_PAUL_TOL_BRIGHT)

        # --- Compute adaptive figsize if not provided ---
        if ax is None:
            if figsize is None and vertex_coords:
                xs = [c[0] for c in vertex_coords]
                ys = [c[1] for c in vertex_coords]
                w_range = max(xs) - min(xs) if xs else 1
                h_range = max(ys) - min(ys) if ys else 1
                scale = max(w_range, h_range, 1.0)
                aspect = (w_range / scale) if scale > 0 else 1.0
                fw = max(5.0, min(12.0, 6.0 * max(aspect, 1.0)))
                fh = max(5.0, min(12.0, 6.0 / max(aspect, 1.0)))
                figsize = (fw, fh)
            fig, ax = plt.subplots(figsize=figsize or (7, 7))
        else:
            fig = ax.get_figure()

        # --- Draw face polygons (zorder=1) ---
        for fi, face in enumerate(faces):
            face_verts = face.get("vertices", [])
            if len(face_verts) < 3:
                continue
            polygon_coords = [
                vertex_coords[v] for v in face_verts if v < nv
            ]
            if len(polygon_coords) < 3:
                continue
            face_color_idx = face.get("color")
            if face_color_idx is not None:
                fc = color_map.get(
                    face_color_idx,
                    color_map.get(face_color_idx % len(color_map), default_face_color),
                )
            else:
                fc = default_face_color
            poly = MplPolygon(
                polygon_coords,
                closed=True,
                facecolor=fc,
                edgecolor="none",
                alpha=face_alpha,
                zorder=1,
            )
            ax.add_patch(poly)
            if show_face_indices:
                cx = sum(p[0] for p in polygon_coords) / len(polygon_coords)
                cy = sum(p[1] for p in polygon_coords) / len(polygon_coords)
                ax.text(
                    cx, cy, str(fi),
                    ha="center", va="center",
                    fontsize=7, color="#555555", zorder=6, fontweight="bold",
                )

        # --- Draw edges (zorder=2) ---
        segments = []
        for v0, v1 in edges:
            if v0 < nv and v1 < nv:
                segments.append([vertex_coords[v0], vertex_coords[v1]])
        if segments:
            lc = LineCollection(
                segments, colors="dimgrey", linewidths=1.0, zorder=2
            )
            ax.add_collection(lc)

        # --- Draw vertex dots (zorder=3) ---
        if vertex_coords:
            vx = [c[0] for c in vertex_coords]
            vy = [c[1] for c in vertex_coords]
            ax.scatter(
                vx, vy, s=15, color="dimgrey", zorder=3, label="_nolegend_"
            )
            if show_vertex_indices:
                for vi, c in enumerate(vertex_coords):
                    ax.annotate(
                        str(vi), (c[0], c[1]),
                        textcoords="offset points", xytext=(0, 5),
                        ha="center", va="bottom",
                        fontsize=6, color="dimgrey", zorder=7,
                    )

        # --- Draw qubit placements (zorder=4) ---
        qubit_positions = self._resolve_qubit_positions(vertex_coords, cell_complex)
        if show_qubit_indices is None:
            # Per-call kwarg unspecified: consult the config. ``cfg.qubit_indices``
            # may be a bool (explicit) or ``None`` (defer to the size threshold).
            if cfg.qubit_indices is not None:
                show_qubit_indices = cfg.qubit_indices
            else:
                num_data_qubits = sum(
                    len(reg_info["positions"])
                    for reg_name, reg_info in qubit_positions.items()
                    if self._get_register_role(reg_name) == "data"
                )
                show_qubit_indices = num_data_qubits <= cfg.qubit_indices_max_n
        fallback_idx = 0
        for reg_idx, (reg_name, reg_info) in enumerate(qubit_positions.items()):
            positions = reg_info["positions"]
            if not positions:
                continue
            role = self._get_register_role(reg_name)
            marker = _ROLE_MARKERS.get(role)
            if marker is None:
                marker = _FALLBACK_MARKERS[fallback_idx % len(_FALLBACK_MARKERS)]
                fallback_idx += 1
            color = _REGISTER_COLORS[reg_idx % len(_REGISTER_COLORS)]
            qx = [p[0] for p in positions]
            qy = [p[1] for p in positions]
            ax.scatter(
                qx, qy,
                s=60, marker=marker, color=color,
                edgecolors="black", linewidths=0.5,
                zorder=4, label=reg_name,
            )
            if show_qubit_indices:
                for qi, (px, py) in enumerate(positions):
                    ax.annotate(
                        str(qi), (px, py),
                        textcoords="offset points", xytext=(0, 6),
                        ha="center", va="bottom",
                        fontsize=7, color=color, zorder=7,
                    )

        # --- Legend ---
        handles, labels = ax.get_legend_handles_labels()
        used_colors: set[int] = set()
        for face in faces:
            c = face.get("color")
            if c is not None:
                used_colors.add(c)
        if used_colors:
            for c in sorted(used_colors):
                patch = mpatches.Patch(
                    facecolor=color_map.get(c, default_face_color),
                    alpha=face_alpha,
                    label=f"face color {c}",
                )
                handles.append(patch)
                labels.append(f"face color {c}")
        if handles:
            ax.legend(handles=handles, loc="best", fontsize=8)

        # --- Formatting ---
        if title is None:
            title = self.qecx_file.name
        ax.set_title(title, fontsize=10)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.autoscale_view()

        # Adaptive margins: expand by 5% of data range on each side
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        dx = (x1 - x0) * 0.05 or 0.5
        dy = (y1 - y0) * 0.05 or 0.5
        ax.set_xlim(x0 - dx, x1 + dx)
        ax.set_ylim(y0 - dy, y1 + dy)

        return fig, ax

    # -- Jupyter display ---------------------------------------------------

    def _repr_html_(self, circuit_scale: float = 0.8,
                    circuit_fold: int = -1) -> str:
        """Rich HTML rendering for Jupyter notebooks.

        When the document's top-level ``required_features`` names format
        features this package does not know, the rendering includes a notice
        naming them.

        Args:
            circuit_scale: Initial scale for Qiskit circuit images (default 0.8).
            circuit_fold: Number of layers before folding in circuit rendering (-1 = no fold).
        """
        import hashlib
        uid = hashlib.md5(id(self).to_bytes(8, "little")).hexdigest()[:8]

        parts: list[str] = []

        # CSS
        parts.append("""<style>
.qecx-browser { font-family: 'Menlo', 'Consolas', monospace; font-size: 13px; }
.qecx-browser summary { cursor: pointer; font-weight: bold; padding: 4px 0; }
.qecx-browser summary:hover { color: #2196F3; }
.qecx-browser .qecx-title { font-size: 16px; font-weight: bold; color: #1565C0; margin-bottom: 8px; }
.qecx-browser .qecx-params { color: #388E3C; font-size: 14px; }
.qecx-browser .qecx-notice { color: #D32F2F; font-weight: bold; margin-top: 4px; }
.qecx-browser table.matrix { border-collapse: collapse; margin: 4px 0 8px 16px; }
.qecx-browser table.matrix td { padding: 1px 5px; text-align: center; font-family: monospace;
    color: #333; border: 1px solid #e0e0e0; }
.qecx-browser table.matrix td.one { background: #E3F2FD; font-weight: bold; }
.qecx-browser pre.qasm { background: #263238; color: #EEFFFF; padding: 8px 12px;
    border-radius: 4px; overflow-x: auto; margin: 4px 0 8px 16px; font-size: 12px; }
.qecx-browser pre.qasm .kw { color: #89DDFF; }
.qecx-browser pre.qasm .cm { color: #546E7A; }
.qecx-browser pre.qasm .num { color: #F78C6C; }
.qecx-browser .reg-list { margin: 4px 0 8px 16px; }
.qecx-browser .variant-box { border-left: 3px solid #90CAF9; padding-left: 12px; margin: 8px 0; }
.qecx-browser details.variant-box > summary { font-size: 13px; }
.qecx-browser .ft-yes { color: #388E3C; }
.qecx-browser .ft-no { color: #D32F2F; }
.qecx-browser .circuit-wrap { overflow-x: auto; margin: 4px 0 8px 16px; }
.qecx-browser .circuit-wrap img,
.qecx-browser .circuit-wrap svg { transform-origin: top left; }
.qecx-browser .qecx-circuit-text { font-family: ui-monospace, SFMono-Regular, monospace;
    font-size: 11px; background: #263238; color: #EEFFFF; padding: 8px;
    border-radius: 4px; overflow-x: auto; }
.qecx-browser .qecx-circuit-placeholder { background: #fafafa; border: 1px dashed #bbb;
    padding: 8px 12px; border-radius: 4px; font-size: 12px; color: #555; }
.qecx-browser .scale-ctrl { margin: 4px 0 8px 0; font-size: 12px; color: #666; }
.qecx-browser .scale-ctrl input { vertical-align: middle; }
</style>""")

        parts.append(f'<div class="qecx-browser" id="qecx-{uid}">')

        # Circuit scale slider
        parts.append(
            f'<div class="scale-ctrl">'
            f'Circuit scale: <input type="range" min="30" max="150" '
            f'value="{int(circuit_scale * 100)}" '
            f'id="qecx-scale-{uid}" '
            f'oninput="(function(v){{'
            f'document.getElementById(\'qecx-scale-val-{uid}\').textContent=v/100;'
            f'document.querySelectorAll(\'#qecx-{uid} .circuit-wrap img, #qecx-{uid} .circuit-wrap svg\').forEach('
            f'function(el){{el.style.transform=\'scale(\'+v/100+\')\'}}'
            f')}})( this.value)"> '
            f'<span id="qecx-scale-val-{uid}">{circuit_scale}</span>'
            f'</div>'
        )

        # Title
        version = _html_escape(str(self.qecx_file._data.get("qec_version", "")))
        parts.append(f'<div class="qecx-title">{_html_escape(self.qecx_file.name)}</div>')
        parts.append(
            f'<div class="qecx-params">'
            f'{f"QECX v{version} &nbsp;|&nbsp; " if version else ""}'
            f'{_html_escape(_friendly_code_type(self.qecx_file.code_type))} &nbsp; '
            f'{_html_escape(self.qecx_file.params_str)}</div>'
        )
        notice = _unknown_features_notice(self.qecx_file._data)
        if notice:
            parts.append(f'<div class="qecx-notice">{_html_escape(notice)}</div>')
        parts.append("<hr>")

        # Sections in order: Code, Registers, Qubit Layout, Operations, ECC,
        # Decoders, Properties
        parts.append(self._html_code_section())
        parts.append(self._html_register_section())
        if self.qecx_file.qubit_layout:
            parts.append(self._html_layout_section())
        parts.append(self._html_operations_section(
            circuit_scale=circuit_scale, circuit_fold=circuit_fold,
        ))
        parts.append(self._html_ecc_section())
        parts.append(self._html_decoder_config_section())
        if self.qecx_file.properties:
            parts.append(self._html_properties_section())

        parts.append("</div>")
        return "\n".join(parts)

    def _html_code_section(self) -> str:
        code = self.qecx_file.code
        parts = ['<details open><summary>Code</summary>']

        for field in ("H_X", "H_Z", "stabilizer_generators", "gauge_generators",
                      "gauge_X", "gauge_Z"):
            val = code.get(field)
            if val is None:
                continue
            shape = _matrix_shape(val)
            rows = _matrix_dense_rows(val)
            if rows is not None and shape:
                parts.append(f"<b>{_html_escape(field)}</b> ({shape[0]}x{shape[1]}):")
                parts.append(_html_matrix(rows, max_rows=30))
            elif isinstance(val, list):
                parts.append(f"<b>{_html_escape(field)}</b> ({len(val)} entries):")
                items = val[:20]
                parts.append('<div style="margin-left:16px">')
                for item in items:
                    parts.append(f"<code>{_html_escape(str(item))}</code><br>")
                if len(val) > 20:
                    parts.append(f"<i>... {len(val)} total</i>")
                parts.append("</div>")

        log_ops = code.get("logical_operators", {})
        if log_ops:
            parts.append("<b>Logical Operators:</b>")
            parts.append('<div style="margin-left:16px">')
            for basis in ("X", "Z"):
                ops = log_ops.get(basis, [])
                for i, op in enumerate(ops):
                    sub = f"<sub>{i + 1}</sub>" if len(ops) > 1 else ""
                    parts.append(f"{basis}{sub}: <code>{_html_escape(op)}</code><br>")
            parts.append("</div>")

        parts.append("</details>")
        return "\n".join(parts)

    def _html_register_section(self) -> str:
        rt = self.qecx_file.register_template
        pcb = rt.get("per_code_block", {})
        glob = rt.get("global", {})
        parts = ['<details open><summary>Registers</summary>']

        def _reg_html(name: str, entry: dict) -> str:
            purpose = f" <i>({entry['purpose']})</i>" if "purpose" in entry else ""
            desc = entry.get("purpose_description", "")
            title_attr = f' title="{_html_escape(desc)}"' if desc else ""
            return (
                f"<code{title_attr}>{_html_escape(name)}[{entry.get('size', '?')}]</code>"
                f"{purpose}<br>"
            )

        if pcb:
            parts.append('<b>Per Code Block</b>')
            parts.append('<div class="reg-list">')
            data_qreg = pcb.get("data_qreg", {})
            if data_qreg:
                parts.append(_reg_html("data_qreg", data_qreg))
            for reg_type in ("ancilla_qregs", "cregs"):
                for name, entry in pcb.get(reg_type, {}).items():
                    parts.append(_reg_html(name, entry))
            parts.append('</div>')

        if glob:
            parts.append('<b>Global</b>')
            parts.append('<div class="reg-list">')
            for reg_type in ("ancilla_qregs", "cregs"):
                for name, entry in glob.get(reg_type, {}).items():
                    parts.append(_reg_html(name, entry))
            parts.append('</div>')

        parts.append("</details>")
        return "\n".join(parts)

    def _iter_render_variants(self) -> Iterator[dict]:
        """Yield each variant dict the operations section would render.

        Both the cascade pre-walk and the render walk consume this
        iterator, keeping their views of "all variants" structurally
        identical: a future operation surface change only has to update
        one place.
        """
        comps = self.qecx_file.operations
        for comp_name in ("state_preparation", "syndrome_measurement",
                          "data_measurement", "reset"):
            comp = comps.get(comp_name)
            if comp is None:
                continue
            if comp_name in _KEYED_DV_TYPES:
                for inner in comp.values():
                    if not isinstance(inner, dict):
                        continue
                    yield from (inner.get("variants", {}) or {}).values()
            else:
                yield from comp.get("variants", {}).values()
        for groups in comps.get("logical_gates", {}).values():
            for group in groups:
                yield from group.get("variants", {}).values()
        for groups in comps.get("logical_measurement", {}).values():
            for group in groups:
                yield from group.get("variants", {}).values()

    def _aggregate_gate_count(self) -> int:
        """Sum :func:`_count_gates` over every variant the renderer would draw."""
        total = 0
        for variant in self._iter_render_variants():
            qasm = variant.get("qasm")
            if isinstance(qasm, str) and qasm:
                total += _count_gates(qasm)
        return total

    def _html_operations_section(self, circuit_scale: float = 0.8,
                                 circuit_fold: int = -1) -> str:
        comps = self.qecx_file.operations
        parts = ['<details open><summary>Operations</summary>']

        # Under ``auto``, the document-wide aggregate gate count caps the
        # tier every variant can pick. Explicit modes bypass aggregation:
        # a mode naming a tier is used as given.
        doc_tier: str | None = None
        if self.config.circuit_mode == "auto":
            doc_tier = _pick_document_tier(
                self._aggregate_gate_count(), self.config,
            )

        for comp_name in ("state_preparation", "syndrome_measurement",
                          "data_measurement", "reset"):
            comp = comps.get(comp_name)
            if comp is None:
                continue
            friendly = _html_escape(_friendly_operation(comp_name))
            if comp_name in _KEYED_DV_TYPES:
                kind = "basis" if comp_name == "data_measurement" else "state"
                n_keys = len(comp)
                parts.append(
                    f'<details><summary>{friendly} '
                    f'<span style="font-weight:normal;color:#666">'
                    f'({n_keys} outer key{"s" if n_keys != 1 else ""})</span></summary>'
                )
                for outer_key, inner in comp.items():
                    if not isinstance(inner, dict):
                        continue
                    variants = inner.get("variants", {}) or {}
                    default = inner.get("default", "")
                    friendly_key = _html_escape(_friendly_state_key(outer_key, kind))
                    parts.append(
                        f'<details><summary>{friendly_key} '
                        f'<span style="font-weight:normal;color:#666">'
                        f'({len(variants)} variant{"s" if len(variants) != 1 else ""}, '
                        f'default: {_html_escape(default)})</span></summary>'
                    )
                    for vname, variant in variants.items():
                        parts.append(self._html_variant(
                            comp_name, vname, variant,
                            circuit_scale=circuit_scale, circuit_fold=circuit_fold,
                            outer_key=outer_key, doc_tier=doc_tier,
                        ))
                    parts.append("</details>")
                parts.append("</details>")
            else:
                variants = comp.get("variants", {})
                default = comp.get("default", "")
                parts.append(
                    f'<details><summary>{friendly} '
                    f'<span style="font-weight:normal;color:#666">'
                    f'({len(variants)} variant{"s" if len(variants) != 1 else ""}, '
                    f'default: {_html_escape(default)})</span></summary>'
                )
                for vname, variant in variants.items():
                    parts.append(self._html_variant(
                        comp_name, vname, variant,
                        circuit_scale=circuit_scale, circuit_fold=circuit_fold,
                        doc_tier=doc_tier,
                    ))
                parts.append("</details>")

        # Logical gates
        gates = comps.get("logical_gates", {})
        if gates:
            gate_info: list[str] = []
            for gname, groups in gates.items():
                if len(groups) > 1:
                    gate_info.append(f"{gname}({len(groups)})")
                else:
                    gate_info.append(gname)
            parts.append(
                f'<details><summary>Logical Gates '
                f'<span style="font-weight:normal;color:#666">'
                f'({", ".join(gate_info)})</span></summary>'
            )
            for gname, groups in gates.items():
                parts.append(self._html_logical_entry(
                    "logical_gates", gname, groups,
                    circuit_scale=circuit_scale, circuit_fold=circuit_fold,
                    doc_tier=doc_tier,
                ))
            parts.append("</details>")

        # Logical measurement
        lm = comps.get("logical_measurement", {})
        if lm:
            parts.append(
                f'<details><summary>Logical Measurement '
                f'<span style="font-weight:normal;color:#666">'
                f'({", ".join(lm.keys())})</span></summary>'
            )
            for obs, groups in lm.items():
                parts.append(self._html_logical_entry(
                    "logical_measurement", obs, groups,
                    circuit_scale=circuit_scale, circuit_fold=circuit_fold,
                    doc_tier=doc_tier,
                ))
            parts.append("</details>")

        parts.append("</details>")
        return "\n".join(parts)

    def _html_operand_group(self, comp_name: str, outer_key: str,
                            summary_label: str, group: dict, *,
                            circuit_scale: float, circuit_fold: int,
                            doc_tier: str | None) -> str:
        """Render one operand group as a foldable: a summary showing its operands
        and default variant, with the group's variants nested inside.

        ``summary_label`` is emitted verbatim and must already be HTML-escaped.
        """
        op_str = ", ".join(_format_operand(o) for o in group.get("operands", []))
        default_var = group.get("default", "")
        default_info = f", default: {_html_escape(default_var)}" if default_var else ""
        parts = [
            f'<details><summary>{summary_label} '
            f'<span style="font-weight:normal;color:#666">'
            f'operands: [{_html_escape(op_str)}]{default_info}</span></summary>'
        ]
        for vname, variant in group.get("variants", {}).items():
            parts.append(self._html_variant(
                comp_name, vname, variant,
                circuit_scale=circuit_scale, circuit_fold=circuit_fold,
                outer_key=outer_key, doc_tier=doc_tier,
            ))
        parts.append("</details>")
        return "".join(parts)

    def _html_logical_entry(self, comp_kind: str, name: str, groups: list,
                            *, circuit_scale: float, circuit_fold: int,
                            doc_tier: str | None) -> str:
        """Render one logical_gates gate or logical_measurement observable as a
        foldable keyed by ``name``. A single operand group shows its operands
        directly on the entry; multiple groups nest one foldable per group.
        """
        name_esc = _html_escape(name)
        if len(groups) == 1:
            return self._html_operand_group(
                comp_kind, name, name_esc, groups[0],
                circuit_scale=circuit_scale, circuit_fold=circuit_fold,
                doc_tier=doc_tier,
            )
        inner = "".join(
            self._html_operand_group(
                comp_kind, name, f"group {gi}", group,
                circuit_scale=circuit_scale, circuit_fold=circuit_fold,
                doc_tier=doc_tier,
            )
            for gi, group in enumerate(groups)
        )
        return (
            f'<details><summary>{name_esc} '
            f'<span style="font-weight:normal;color:#666">'
            f'({len(groups)} operand groups)</span></summary>'
            f'{inner}</details>'
        )

    def _html_variant(self, comp_name: str, vname: str, variant: dict,
                      circuit_scale: float = 0.8,
                      circuit_fold: int = -1,
                      *, outer_key: str | None = None,
                      doc_tier: str | None = None) -> str:
        """Render a single variant as a collapsible HTML element.

        ``outer_key`` is the key the variant is declared under. It names the
        variant alongside its component and appears in the copy-line the
        placeholder tier emits, so a reader who runs that line reaches the
        variant standing behind the placeholder.

        ``doc_tier`` carries the document-wide ceiling computed by
        :meth:`_html_operations_section` under ``circuit_mode == "auto"``.
        When supplied, the variant renders at ``_stricter_of(doc_tier,
        var_tier)`` so a single huge document downgrades all its
        variants together. ``None`` means the caller bypassed the
        cascade (explicit mode); the per-variant logic stands alone.
        """
        # Summary line: name, description, FT badge
        summary_parts: list[str] = [f"<b>{_html_escape(vname)}</b>"]
        if "description" in variant:
            summary_parts.append(f" &mdash; {_html_escape(variant['description'])}")
        ft = variant.get("fault_tolerant")
        if ft is not None:
            ft_cls = "ft-yes" if ft else "ft-no"
            ft_text = "FT" if ft else "non-FT"
            summary_parts.append(f' <span class="{ft_cls}">[{ft_text}]</span>')

        parts = [
            '<details class="variant-box">',
            f'<summary>{"".join(summary_parts)}</summary>',
        ]

        for key in ("result_creg",):
            val = variant.get(key)
            if val is not None:
                parts.append(f"{key}: <code>{_html_escape(str(val))}</code> &nbsp; ")

        # Readout declarations: an empty field is stored content, shown as such.
        for field_name, label in _READOUT_FIELDS:
            entries = variant.get(field_name)
            if entries is not None:
                parts.append(f"<br><b>{label}:</b> ")
                parts.append(_format_readout_entries_html(entries))

        # Register mappings
        qregs = variant.get("qregs", {})
        cregs = variant.get("cregs", {})
        if qregs or cregs:
            parts.append('<br><details><summary style="font-size:12px">Registers</summary>')
            parts.append('<div style="margin-left:16px;font-size:12px">')
            for name, entry in qregs.items():
                scope = entry.get("scope", "?")
                ref = entry.get("ref", "")
                size = entry.get("size")
                bi = entry.get("block_index")
                info = f"scope={scope}"
                if ref:
                    info += f", ref={ref}"
                if size:
                    info += f", size={size}"
                if bi is not None:
                    info += f", block={bi}"
                parts.append(f"qreg <code>{_html_escape(name)}</code>: {_html_escape(info)}<br>")
            for name, entry in cregs.items():
                scope = entry.get("scope", "?")
                size = entry.get("size")
                purpose = entry.get("purpose", "")
                info = f"scope={scope}"
                if size:
                    info += f", size={size}"
                if purpose:
                    info += f", purpose={purpose}"
                parts.append(f"creg <code>{_html_escape(name)}</code>: {_html_escape(info)}<br>")
            parts.append('</div></details>')

        # QASM (collapsible, default closed)
        qasm = variant.get("qasm")
        if qasm and isinstance(qasm, str):
            parts.append('<details><summary style="font-size:12px">QASM source</summary>')
            parts.append(_html_qasm(qasm))
            parts.append('</details>')

            # Circuit diagram (collapsible, default open). Tier picked by
            # the cascade: ``mpl`` for small variants, ``text`` for medium,
            # ``placeholder`` for huge. ``circuit_mode`` other than ``auto``
            # forces the named tier or skips rendering ("none").
            if _HAS_QASM3 and _HAS_MATPLOTLIB and self.config.circuit_mode != "none":
                try:
                    circuit = _qasm3.loads(qasm)
                except _QASM3_PARSE_ERRORS as e:
                    parts.append(
                        f'<p style="color:#888;font-size:12px">'
                        f'QASM unparseable: {_html_escape(str(e))}'
                        f'</p>'
                    )
                else:
                    gate_count = _count_gates(qasm)
                    qubit_count = circuit.num_qubits
                    mode = self.config.circuit_mode
                    if mode == "auto":
                        var_tier = _pick_variant_tier(gate_count, self.config)
                        tier = (
                            _stricter_of(doc_tier, var_tier)
                            if doc_tier is not None
                            else var_tier
                        )
                    elif mode in ("mpl", "text"):
                        tier = mode
                    else:
                        tier = "placeholder"
                    key_arg = (
                        f", outer_key={outer_key!r}" if outer_key is not None else ""
                    )
                    copy_line = (
                        f'qf.view().show_variant({comp_name!r}, {vname!r}'
                        f'{key_arg}, circuit_mode="mpl")'
                    )
                    key_part = f"{outer_key}." if outer_key is not None else ""
                    variant_meta = {
                        "name": f"{comp_name}.{key_part}{vname}",
                        "qubit_count": qubit_count,
                        "gate_count": gate_count,
                        "copy_line": copy_line,
                    }
                    embed = _render_circuit_at_tier(
                        circuit, tier, self.config, variant_meta=variant_meta,
                    )
                    parts.append(
                        '<details open><summary style="font-size:12px">Circuit</summary>'
                        f'<div class="circuit-wrap">{embed}</div></details>'
                    )
            elif not _HAS_MATPLOTLIB:
                parts.append(
                    '<p style="color:#888;font-size:12px">'
                    'Visualization unavailable; install python-qecx[viewer] to render.'
                    '</p>'
                )

        # References render last, after the QASM source block.
        parts.append(self._html_variant_references(variant))

        parts.append("</details>")
        return "\n".join(parts)

    def _html_properties_section(self) -> str:
        props = self.qecx_file.properties
        parts = ['<details><summary>Properties</summary>',
                 '<div style="margin-left:16px">']
        _PROP_KEYS = ("author", "creator", "license", "description",
                      "references", "uuid", "created_date")
        for key in _PROP_KEYS:
            val = props.get(key)
            if val is None:
                continue
            if key == "references" and isinstance(val, list):
                parts.append(f"<b>{_html_escape(_friendly_property(key))}:</b>")
                parts.append("<ul>")
                for entry in val:
                    parts.append(
                        f"<li>{_format_reference_entry_html(entry)}</li>"
                    )
                parts.append("</ul>")
                continue
            if isinstance(val, list):
                val = ", ".join(str(v) for v in val)
            parts.append(f"<b>{_html_escape(_friendly_property(key))}:</b> {_html_escape(str(val))}<br>")
        # Any extra keys
        shown = set(_PROP_KEYS)
        for key, val in props.items():
            if key not in shown:
                if isinstance(val, list):
                    val = ", ".join(str(v) for v in val)
                parts.append(f"<b>{_html_escape(key)}:</b> {_html_escape(str(val))}<br>")
        parts.append("</div></details>")
        return "\n".join(parts)

    def _html_layout_section(self) -> str:
        ql = self.qecx_file.qubit_layout
        if not ql:
            return ""
        meta = _extract_layout_metadata(ql)
        parts = ['<details><summary>Qubit Layout</summary>',
                 '<div style="margin-left:16px">']
        parts.extend(_format_layout_html(meta))

        # Graphical cell complex visualization
        if meta["cell_complex"] is not None:
            if _HAS_MATPLOTLIB:
                fig, _ = self.draw_layout(figsize=(6, 6))
                if self.config.figure_format == "svg":
                    embed = _figure_to_inline_svg(fig)
                else:
                    embed = (
                        f'<img src="{_figure_to_data_url_png(fig)}" '
                        f'alt="Cell complex visualization" style="max-width:100%;">'
                    )
                parts.append(
                    f'<div style="margin: 8px 0;">{embed}</div>'
                )
            else:
                parts.append(
                    '<p style="color:#888;font-size:12px">'
                    'Visualization unavailable; install python-qecx[viewer] to render.'
                    '</p>'
                )

        parts.append("</div></details>")
        return "\n".join(parts)

    def _html_ecc_section(self) -> str:
        """Render the Error Correction Cycle as a standalone HTML section."""
        ecc = self.qecx_file._data.get("error_correction_cycle")
        if not isinstance(ecc, dict):
            return ""
        default = ecc.get("default", "")
        variants = ecc.get("variants", {})
        parts = ['<details open><summary>Error Correction Cycle</summary>',
                 '<div style="margin-left:16px">']

        for vname, variant in variants.items():
            if not isinstance(variant, dict):
                continue
            ft = variant.get("fault_tolerant")
            ft_cls = "ft-yes" if ft else "ft-no"
            ft_text = "FT" if ft else "non-FT"
            default_badge = ' <span style="color:#388E3C">(default)</span>' if vname == default else ""

            parts.append(
                f'<details><summary>'
                f'<b>{_html_escape(vname)}</b>{default_badge}'
                f' <span class="{ft_cls}">[{ft_text}]</span>'
                f'</summary>'
            )
            parts.append('<div style="margin-left:16px">')

            desc = variant.get("description")
            if desc:
                parts.append(f"<p style=\"margin:4px 0\">{_html_escape(desc)}</p>")

            steps = variant.get("steps", [])
            if steps:
                parts.append('<div style="margin:4px 0">')
                for si, step in enumerate(steps):
                    measurement_ref = step.get("measurement", "?")
                    repeat = step.get("repeat")
                    step_line = (
                        f"Step {si + 1}: "
                        f"<code>syndrome_measurement</code>.<b>{_html_escape(str(measurement_ref))}</b>"
                    )
                    if repeat is not None:
                        ref_path, resolved = _resolve_parametric_ref(repeat, self.qecx_file._data)
                        if isinstance(repeat, dict) and "ref" in repeat:
                            if resolved is not None:
                                step_line += f" &times; <code>{_html_escape(ref_path)}</code> = {resolved}"
                            else:
                                step_line += f" &times; <code>{_html_escape(ref_path)}</code>"
                        else:
                            step_line += f" &times; {repeat}"
                    parts.append(f"{step_line}<br>")
                parts.append("</div>")

            # Variant-level repeat
            vrepeat = variant.get("repeat")
            if vrepeat is not None:
                ref_path, resolved = _resolve_parametric_ref(vrepeat, self.qecx_file._data)
                if isinstance(vrepeat, dict) and "ref" in vrepeat:
                    if resolved is not None:
                        parts.append(f"Cycle repeat: <code>{_html_escape(ref_path)}</code> = {resolved}<br>")
                    else:
                        parts.append(f"Cycle repeat: <code>{_html_escape(ref_path)}</code><br>")
                else:
                    parts.append(f"Cycle repeat: {vrepeat}<br>")

            parts.append(self._html_variant_references(variant))

            parts.append("</div></details>")

        parts.append("</div></details>")
        return "\n".join(parts)

    def _html_decoder_config_section(self) -> str:
        """Render the decoder configuration as a standalone HTML section."""
        decoders = self.qecx_file._data.get("decoder_config")
        if not isinstance(decoders, dict) or not decoders:
            return ""
        parts = ['<details open><summary>Decoders</summary>',
                 '<div style="margin-left:16px">']

        for slug, body in decoders.items():
            body = body if isinstance(body, dict) else {}
            params = body.get("parameters")
            tags = [(t, a) for t, a in body.items() if t != "parameters"]
            # A slug with neither parameters nor tags stays a plain, non-collapsible name.
            if params is None and not tags:
                parts.append(f"<b>{_html_escape(self._decoder_label(slug))}</b><br>")
                continue

            # Slugs collapsed by default, like the error-correction-cycle variants.
            parts.append(f'<details><summary><b>{_html_escape(self._decoder_label(slug))}</b></summary>')
            parts.append('<div style="margin-left:16px">')
            if params is not None:
                parts.append(f"parameters: {_html_escape(str(params))}<br>")
            for tag, anchors in tags:
                # A tag with no anchors is likewise not collapsible.
                if isinstance(anchors, dict) and anchors:
                    parts.append(f'<details><summary><i>{_html_escape(tag)}</i></summary>')
                    parts.append('<div style="margin-left:16px">')
                    for anchor_key, value in anchors.items():
                        for line in self._decoder_anchor_lines(anchor_key, value, html=True):
                            parts.append(f"{line}<br>")
                    parts.append("</div></details>")
                else:
                    detail = "" if isinstance(anchors, dict) else f": {_html_escape(str(anchors))}"
                    parts.append(f"<i>{_html_escape(tag)}</i>{detail}<br>")
            parts.append("</div></details>")

        parts.append("</div></details>")
        return "\n".join(parts)


# HTML helpers

def _html_escape(s: str) -> str:
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
             .replace('"', "&quot;").replace("'", "&#39;"))


def _html_matrix(rows: list[list[int]], max_rows: int = 30) -> str:
    parts = ['<table class="matrix">']
    display_rows = rows[:max_rows]
    for row in display_rows:
        parts.append("<tr>")
        for val in row:
            cls = ' class="one"' if val == 1 else ""
            parts.append(f"<td{cls}>{val}</td>")
        parts.append("</tr>")
    parts.append("</table>")
    if len(rows) > max_rows:
        parts.append(f"<i>... {len(rows)} rows total</i>")
    return "\n".join(parts)


_QASM_KEYWORDS = sorted(
    ["OPENQASM", "include", "qubit", "bit", "reset", "measure",
     "barrier", "if", "gate", "cx", "cz", "h", "x", "y", "z",
     "s", "sdg", "t", "tdg", "id", "rx", "ry", "rz", "swap"],
    key=len, reverse=True,
)
_QASM_KW_PATTERN: str | None = None


def _html_qasm(qasm: str) -> str:
    """Render QASM with basic keyword highlighting."""
    global _QASM_KW_PATTERN
    if _QASM_KW_PATTERN is None:
        alt = "|".join(re.escape(kw) for kw in _QASM_KEYWORDS)
        _QASM_KW_PATTERN = rf"(?<![a-zA-Z_\d])({alt})(?![a-zA-Z_\d])"

    lines = _html_escape(qasm).splitlines()
    highlighted = []
    for line in lines:
        # Comments first (skip further highlighting inside comments)
        m = re.match(r"^(.*?)(//.*)?$", line)
        code_part = m.group(1) if m else line
        comment_part = m.group(2) or "" if m else ""
        # Keywords (longest-first, only outside comments)
        code_part = re.sub(_QASM_KW_PATTERN, r'<span class="kw">\1</span>', code_part)
        # Numbers (only outside already-wrapped spans)
        code_part = re.sub(
            r'(?<!</span>)\b(\d+)\b(?![^<]*</span>)',
            r'<span class="num">\1</span>',
            code_part,
        )
        if comment_part:
            comment_part = f'<span class="cm">{comment_part}</span>'
        highlighted.append(code_part + comment_part)
    return '<pre class="qasm">' + "\n".join(highlighted) + "</pre>"
