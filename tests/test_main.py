"""
test_main.py

Tests for qecx.__main__ (the ``qecx`` CLI entry point).
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from qecx.__main__ import main

from .conftest import BROKEN_DIR, VALID_DIR


STEANE = VALID_DIR / "steane_7_1_3.qecx"
COLOR_CODE = VALID_DIR / "color_488_d5.qecx"


# Direct main(argv)


def test_summary_default(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main([str(STEANE), "--no-circuit"])
    out = capsys.readouterr().out

    assert rc == 0
    assert "Steane Code" in out


def test_validate_valid_fixture_prints_ok(
        capsys: pytest.CaptureFixture[str]) -> None:
    rc = main([str(STEANE), "--validate"])
    out = capsys.readouterr().out

    assert rc == 0
    assert "OK" in out


def test_validate_broken_fixture_reports_rule_id(
        capsys: pytest.CaptureFixture[str]) -> None:
    rc = main([str(BROKEN_DIR / "MULTIPLE_VIOLATIONS.qecx"), "--validate"])
    captured = capsys.readouterr()

    assert rc == 1
    assert "[ERROR]" in captured.out
    assert "CSS_ORTHOGONALITY" in captured.out


@pytest.mark.parametrize(
    ("fixture", "section", "token"),
    [
        (STEANE, "code", "Code Section"),
        (STEANE, "registers", "Register Template"),
        (STEANE, "operations", "Operations"),
        (STEANE, "properties", "Properties"),
        # Steane carries no qubit_layout; layout uses the color code.
        (COLOR_CODE, "layout", "Qubit Layout"),
    ],
    ids=["code", "registers", "operations", "properties", "layout"],
)
def test_section_dispatch(
        capsys: pytest.CaptureFixture[str],
        fixture: Path, section: str, token: str) -> None:
    rc = main([str(fixture), "--section", section, "--no-circuit"])
    out = capsys.readouterr().out

    assert rc == 0
    assert token in out


def test_variant_flag(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main([
        str(STEANE), "--variant", "syndrome_measurement.non_ft",
        "--no-circuit",
    ])
    out = capsys.readouterr().out

    assert rc == 0
    assert "non_ft" in out


def test_gate_flag(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main([str(STEANE), "--gate", "h", "--no-circuit"])
    out = capsys.readouterr().out

    assert rc == 0
    assert "Logical Gate: h" in out


@pytest.mark.parametrize(
    "address",
    [
        "state_preparation.0.css_encoder",
        "reset.+.css_encoder_conjugate",
        "data_measurement.Z.direct",
        "syndrome_measurement.sequential",
        "logical_gates.cx.transversal",
        "logical_measurement.Z.encoded_helper",
    ],
    ids=["state_preparation", "reset", "data_measurement",
         "syndrome_measurement", "logical_gates", "logical_measurement"],
)
def test_variant_flag_resolves_each_operation_kind(
        capsys: pytest.CaptureFixture[str], address: str) -> None:
    """A documented ``--variant`` address resolves for every operation kind's nesting."""
    rc = main([str(COLOR_CODE), "--variant", address, "--no-circuit"])
    captured = capsys.readouterr()

    assert rc == 0
    assert address.rsplit(".", 1)[1] in captured.out
    assert captured.err == ""


@pytest.mark.parametrize(
    ("fixture", "address", "token"),
    [
        (COLOR_CODE, "state_preparation.0.missing", "state_preparation.0.missing"),
        (COLOR_CODE, "data_measurement.Z.missing", "data_measurement.Z.missing"),
        (COLOR_CODE, "syndrome_measurement.missing", "syndrome_measurement.missing"),
        (COLOR_CODE, "logical_gates.cx.missing", "logical_gates.cx.missing"),
        (COLOR_CODE, "logical_measurement.Z.missing", "logical_measurement.Z.missing"),
        (COLOR_CODE, "state_preparation.nostate.css_encoder", "nostate"),
        (STEANE, "logical_measurement.Z.encoded_helper", "logical_measurement"),
    ],
    ids=["state_preparation", "data_measurement", "syndrome_measurement",
         "logical_gates", "logical_measurement", "undeclared_state",
         "undeclared_operation"],
)
def test_variant_flag_unresolved_address_exits_nonzero(
        capsys: pytest.CaptureFixture[str], fixture: Path, address: str,
        token: str) -> None:
    """An address that resolves to no variant exits 1 with an error naming what is missing on stderr only.

    An absent variant is named by its full address, an absent state or
    operation by its own name.
    """
    rc = main([str(fixture), "--variant", address, "--no-circuit"])
    captured = capsys.readouterr()

    assert rc == 1
    assert "Error:" in captured.err
    assert token in captured.err
    assert captured.out == ""


@pytest.mark.parametrize("flag", ["--gate", "--matrix"])
def test_name_flag_unknown_name_exits_nonzero(
        capsys: pytest.CaptureFixture[str], flag: str) -> None:
    """An unknown gate or matrix field name exits 1 with the error on stderr only."""
    rc = main([str(STEANE), flag, "missing", "--no-circuit"])
    captured = capsys.readouterr()

    assert rc == 1
    assert "Error:" in captured.err
    assert "missing" in captured.err
    assert captured.out == ""


def test_matrix_flag(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main([str(STEANE), "--matrix", "H_X"])
    out = capsys.readouterr().out

    assert rc == 0
    assert "H_X" in out


def test_missing_file_exits_nonzero(
        tmp_path, capsys: pytest.CaptureFixture[str]) -> None:
    missing = tmp_path / "nope.qecx"

    rc = main([str(missing)])
    err = capsys.readouterr().err

    assert rc != 0
    assert "Error:" in err


def test_variant_malformed_format_exits_nonzero(
        capsys: pytest.CaptureFixture[str]) -> None:
    rc = main([str(STEANE), "--variant", "bad.format.too.many.parts"])
    err = capsys.readouterr().err

    assert rc != 0
    assert "Error:" in err


# Subprocess smoke


@pytest.mark.slow
def test_entrypoint_help_runs() -> None:
    r = subprocess.run(
        ["qecx", "--help"],
        capture_output=True, text=True, timeout=30,
    )

    assert r.returncode == 0
    assert r.stdout.startswith("usage: qecx ")
