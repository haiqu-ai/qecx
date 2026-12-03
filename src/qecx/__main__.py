"""
__main__.py

CLI entry point for the QEC Exchange Format viewer / validator.

Usage::

    qecx <file> [options]
    python -m qecx <file> [options]

Examples::

    qecx steane.qecx
    qecx steane.qecx --section code
    qecx steane.qecx --variant syndrome_measurement.sequential
    qecx steane.qecx --variant logical_gates.cx.transversal
    qecx steane.qecx --gate cx
    qecx steane.qecx --validate

Contents
--------
- build_parser: Build the ``qecx`` command's argument parser, the single
  source of its options.
- main: argparse-driven entry point; returns a process exit code.
"""
from __future__ import annotations

import argparse
import sys
from typing import Any

from .io.loader import load_qecx
from .qecx_file import QECXFile
from .viewer import (
    QECXViewer,
    _format_reference_entry,
    _friendly_layout_prop,
    _friendly_operation,
    _field_not_found_message,
    _friendly_property,
    _gate_not_found_message,
    _variant_lookup_failure,
)
from .exceptions import QECXLoadError


def _overrides_from_args(args: argparse.Namespace) -> dict[str, Any]:
    """Map CLI flags to a ViewerConfig overrides dict.

    Only entries the user explicitly set are included; unset flags default
    to ``None`` from argparse, which leaves the viewer config untouched on
    the corresponding field.
    """
    overrides: dict[str, Any] = {}
    if args.no_circuit:
        overrides["circuit_mode"] = "none"
    if args.circuit_scale is not None:
        overrides["circuit_scale"] = args.circuit_scale
    if args.circuit_fold is not None:
        overrides["circuit_fold"] = args.circuit_fold
    return overrides


def build_parser() -> argparse.ArgumentParser:
    """Build the ``qecx`` command's argument parser.

    The docs site renders its command-line reference from this parser,
    so the page never drifts from ``qecx --help``.

    Returns:
        argparse.ArgumentParser: A new parser for the ``qecx`` command.
    """
    parser = argparse.ArgumentParser(
        prog="qecx",
        description="Browse and inspect QEC Exchange Format (QECX) files.",
    )
    parser.add_argument("file", help="Path to a QECX file")

    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--section", "-s",
        choices=["code", "registers", "operations", "properties", "layout"],
        help="Show a specific section in detail.",
    )
    group.add_argument(
        "--variant", "-v",
        metavar="COMPONENT[.OUTER].VARIANT",
        help=(
            "Show a specific variant. Use COMPONENT.VARIANT for flat "
            "containers (syndrome_measurement) or COMPONENT.OUTER.VARIANT "
            "wherever an outer key addresses the declaration: a prepared or "
            "reset state, a measurement basis, a gate name, or an observable "
            "(e.g. state_preparation.0.mqt_optimal, data_measurement.Z.direct, "
            "logical_gates.cx.transversal, logical_measurement.Z.encoded_helper). "
            "COMPONENT.VARIANT also works for a component with a single "
            "outer key."
        ),
    )
    group.add_argument(
        "--gate", "-g",
        metavar="GATE_NAME",
        help="Show a logical gate's operand groups and variants.",
    )
    group.add_argument(
        "--matrix", "-m",
        metavar="FIELD",
        help="Display a binary matrix field from the code section (e.g. H_X).",
    )
    group.add_argument(
        "--validate",
        action="store_true",
        help="Run validation and report any errors/warnings.",
    )

    parser.add_argument(
        "--no-circuit",
        action="store_true",
        help="Suppress circuit diagram drawing.",
    )
    parser.add_argument(
        "--circuit-scale",
        type=float,
        default=None,
        metavar="SCALE",
        help="Scale factor for circuit rendering (defaults to viewer config).",
    )
    parser.add_argument(
        "--circuit-fold",
        type=int,
        default=None,
        metavar="LAYERS",
        help="Fold circuit after N layers; -1 = no fold (defaults to viewer config).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    # Load. Skip validation here: the CLI exposes validation explicitly via
    # --validate, and inspecting an invalid file must remain possible.
    try:
        qf = load_qecx(args.file, validate=False)
    except (FileNotFoundError, QECXLoadError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    overrides = _overrides_from_args(args)
    draw = not args.no_circuit

    viewer = qf.view(**overrides)

    # Dispatch
    if args.validate:
        from .validation.validator import validate_qecx_file

        errors = validate_qecx_file(args.file)
        if not errors:
            print(f"{args.file}: OK (no validation errors)")
        else:
            for err in errors:
                tag = "ERROR" if err.severity == "error" else "WARN"
                print(f"[{tag}] {err.path}: {err.message} ({err.rule_id})")
        return 1 if any(e.severity == "error" for e in errors) else 0

    if args.section:
        section_map = {
            "code": viewer.show_code,
            "registers": lambda: _show_registers(qf),
            "operations": lambda: _show_operations(viewer, draw),
            "properties": lambda: _show_properties(qf),
            "layout": lambda: _show_layout(qf),
        }
        section_map[args.section]()
    elif args.variant:
        # Accept COMPONENT.VARIANT (flat, or a single declaration auto-resolved)
        # or COMPONENT.OUTER.VARIANT wherever an outer key addresses the
        # declaration: a state, a basis, a gate name, or an observable.
        parts = args.variant.split(".")
        if len(parts) == 2:
            comp_name, var_name = parts
            outer_key: str | None = None
        elif len(parts) == 3:
            comp_name, outer_key, var_name = parts
        else:
            print(
                "Error: --variant requires COMPONENT.VARIANT or "
                "COMPONENT.OUTER.VARIANT format "
                "(e.g. syndrome_measurement.sequential, state_preparation.0.mqt_optimal, "
                "or logical_gates.cx.transversal)",
                file=sys.stderr,
            )
            return 1
        lookup = viewer._resolve_variant(comp_name, var_name, outer_key=outer_key)
        if lookup.variant is None:
            failure = _variant_lookup_failure(comp_name, var_name, outer_key, lookup)
            print(f"Error: {failure}", file=sys.stderr)
            return 1
        viewer.show_variant(comp_name, var_name, draw_circuit=draw,
                            outer_key=outer_key)
    elif args.gate:
        if qf.operations.get("logical_gates", {}).get(args.gate) is None:
            print(f"Error: {_gate_not_found_message(args.gate)}", file=sys.stderr)
            return 1
        viewer.show_gate(args.gate, draw_circuit=draw)
    elif args.matrix:
        if qf.code.get(args.matrix) is None:
            print(f"Error: {_field_not_found_message(args.matrix)}", file=sys.stderr)
            return 1
        viewer.show_matrix(args.matrix)
    else:
        viewer.summary()

    return 0


def _show_registers(qf: QECXFile) -> None:
    """Show register template details."""
    rt = qf.register_template
    print("Register Template")
    print("=" * 50)
    pcb = rt.get("per_code_block", {})
    glob = rt.get("global", {})

    print("\nPer-code-block:")
    data_qreg = pcb.get("data_qreg", {})
    if data_qreg:
        purpose = f", purpose={data_qreg['purpose']}" if "purpose" in data_qreg else ""
        desc = f" -- {data_qreg['purpose_description']}" if "purpose_description" in data_qreg else ""
        print(f"  data_qreg: size={data_qreg.get('size', '?')}{purpose}{desc}")
    for reg_type in ("ancilla_qregs", "cregs"):
        regs = pcb.get(reg_type, {})
        for name, entry in regs.items():
            purpose = f", purpose={entry['purpose']}" if "purpose" in entry else ""
            desc = f" -- {entry['purpose_description']}" if "purpose_description" in entry else ""
            print(f"  {name}: size={entry.get('size', '?')}{purpose}{desc}")

    if glob:
        print("\nGlobal:")
        for reg_type in ("ancilla_qregs", "cregs"):
            regs = glob.get(reg_type, {})
            for name, entry in regs.items():
                purpose = f", purpose={entry['purpose']}" if "purpose" in entry else ""
                desc = f" -- {entry['purpose_description']}" if "purpose_description" in entry else ""
                print(f"  {name}: size={entry.get('size', '?')}{purpose}{desc}")


def _show_operations(viewer: QECXViewer, draw: bool) -> None:
    """Show all operations with their variants."""
    from .viewer import _KEYED_DV_TYPES

    comps = viewer.qecx_file.operations
    print("Operations")
    print("=" * 50)

    for comp_name in ("state_preparation", "syndrome_measurement",
                      "data_measurement", "reset"):
        comp = comps.get(comp_name)
        if comp is None:
            continue
        if comp_name in _KEYED_DV_TYPES:
            for outer_key, inner in comp.items():
                if not isinstance(inner, dict):
                    continue
                variants = inner.get("variants", {}) or {}
                default = inner.get("default", "")
                print(
                    f"\n{_friendly_operation(comp_name)}.{outer_key} "
                    f"(default: {default})"
                )
                print("-" * 40)
                for vname in variants:
                    viewer.show_variant(comp_name, vname, draw_circuit=draw,
                                        outer_key=outer_key)
                    print()
        else:
            variants = comp.get("variants", {})
            default = comp.get("default", "")
            print(f"\n{_friendly_operation(comp_name)} (default: {default})")
            print("-" * 40)
            for vname in variants:
                viewer.show_variant(comp_name, vname, draw_circuit=draw)
                print()

    gates = comps.get("logical_gates", {})
    if gates:
        for gname in gates:
            viewer.show_gate(gname, draw_circuit=draw)
            print()


def _show_properties(qf: QECXFile) -> None:
    """Show properties section."""
    props = qf.properties
    if not props:
        print("No properties section.")
        return
    print("Properties")
    print("=" * 50)
    _PROP_KEYS = ("author", "creator", "license", "description",
                  "references", "uuid", "created_date")
    for key in _PROP_KEYS:
        val = props.get(key)
        if val is None:
            continue
        if key == "references" and isinstance(val, list):
            print(f"  {_friendly_property(key)}:")
            for entry in val:
                print(f"    - {_format_reference_entry(entry)}")
            continue
        if isinstance(val, list):
            val = ", ".join(str(v) for v in val)
        print(f"  {_friendly_property(key)}: {val}")
    shown = set(_PROP_KEYS)
    for key, val in props.items():
        if key not in shown:
            if isinstance(val, list):
                val = ", ".join(str(v) for v in val)
            print(f"  {key}: {val}")


def _show_layout(qf: QECXFile) -> None:
    """Show qubit layout section."""
    ql = qf.qubit_layout
    if not ql:
        print("No qubit_layout section.")
        return
    print("Qubit Layout")
    print("=" * 50)
    for key in ("tiling_type", "topology"):
        val = ql.get(key)
        if val is not None:
            print(f"  {_friendly_layout_prop(key)}: {val}")
    cc = ql.get("cell_complex")
    if isinstance(cc, dict):
        nv = cc.get("num_vertices", "?")
        ne = len(cc.get("edges", []))
        nf = len(cc.get("faces", []))
        print(f"  Cell Complex: {nv} vertices, {ne} edges, {nf} faces")
    emb = ql.get("embedding")
    if isinstance(emb, dict):
        dim = emb.get("dimension", "?")
        ct = emb.get("coordinate_type", "?")
        print(f"  Embedding: dimension {dim}, coordinates {ct}")
    placement = ql.get("qubit_placement")
    if isinstance(placement, dict):
        print("  Qubit Placement:")
        for name, entry in placement.items():
            if isinstance(entry, dict):
                if "cell" in entry:
                    mapping = entry.get("mapping", [])
                    print(f"    {name}: {entry['cell']} ({len(mapping)} qubits)")
                elif "coordinates" in entry:
                    coords = entry.get("coordinates", [])
                    print(f"    {name}: coordinates ({len(coords)} qubits)")


if __name__ == "__main__":
    sys.exit(main())
