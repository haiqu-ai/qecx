"""
test_rule_registry.py

Tests that the QECX validation rule registry is total and well-shaped.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path
from types import ModuleType

import pytest

from qecx.io import _load_pipeline as _load_pipeline_mod
from qecx.validation import decoder_validators as _decoder_validators_mod
from qecx.validation import rules
from qecx.validation import validator as _validator_mod
from qecx.validation.rules import ALL_RULES, Enforcement, Rule, Tier

_ID_PATTERN = re.compile(r"^[A-Z][A-Z0-9_]*$")


def _declared_rule_constants() -> dict[str, Rule]:
    """Return the module-level Rule constants declared in rules.py."""
    return {
        name: value
        for name, value in vars(rules).items()
        if name.isupper() and isinstance(value, Rule)
    }


def test_every_rule_id_is_well_formed() -> None:
    """Each rule id is an uppercase identifier of letters, digits, and underscores."""
    for rule in ALL_RULES.values():
        assert _ID_PATTERN.match(rule)


def test_registry_size_equals_declared_rule_constant_count() -> None:
    """ALL_RULES holds exactly one entry per module-level Rule constant."""
    declared = _declared_rule_constants()
    for name, rule in declared.items():
        assert name == str(rule)
    assert set(ALL_RULES) == {str(rule) for rule in declared.values()}
    assert len(ALL_RULES) == len(declared)


def test_rule_rejects_illegal_tier_enforcement_combo() -> None:
    """Declaring a semantic rule with the load-exception enforcement raises ValueError."""
    with pytest.raises(ValueError):
        Rule("TEST_ILLEGAL_COMBO", Tier.SEMANTIC, Enforcement.LOAD_EXCEPTION)


def test_rule_rejects_duplicate_id_with_different_classification() -> None:
    """Re-declaring an existing id with a different classification raises ValueError."""
    sample = next(
        rule
        for rule in ALL_RULES.values()
        if rule.tier is Tier.SEMANTIC and rule.enforcement is Enforcement.CONSTRUCTION
    )
    with pytest.raises(ValueError):
        Rule(str(sample), Tier.SEMANTIC, Enforcement.DOCUMENT_ONLY)


# AST reference audit over the rule-emitting modules.
#
# The two tests below parse the emitter modules' on-disk source and enforce,
# fail-closed, that every rule-position argument is a registry reference and
# that every registered rule is referenced somewhere. They are meta-tests over
# source by design: the registry's static enforcement is name-form analysis of
# the emitter sites, so an added raw literal or an orphaned constant is caught.

# Modules whose ValidationError calls carry a rules.py reference at the
# rule position. _load_pipeline is handled separately: its _LoadFinding kind
# is a string literal, not a rules attribute.
_VALIDATION_ERROR_MODULES = (_validator_mod, _decoder_validators_mod)


def _module_ast(module: ModuleType) -> ast.Module:
    """Parse a module's on-disk source into an AST, keeping paths refactor-stable."""
    return ast.parse(Path(module.__file__).read_text())


def _callee_name(func: ast.expr) -> str | None:
    """Return a call target's simple name: a bare Name id or an Attribute attr."""
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _calls_with_enclosing_function(
    tree: ast.Module, callee: str
) -> list[tuple[ast.Call, str | None]]:
    """Return each call to *callee*, paired with its nearest enclosing function name."""
    found: list[tuple[ast.Call, str | None]] = []

    def _walk(node: ast.AST, enclosing: str | None) -> None:
        if isinstance(node, ast.Call) and _callee_name(node.func) == callee:
            found.append((node, enclosing))
        inner = (
            node.name
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            else enclosing
        )
        for child in ast.iter_child_nodes(node):
            _walk(child, inner)

    _walk(tree, None)
    return found


def _validation_error_rule_arg(call: ast.Call) -> ast.expr | None:
    """Return a ValidationError call's rule-position arg: rule_id keyword or second positional."""
    for keyword in call.keywords:
        if keyword.arg == "rule_id":
            return keyword.value
    if len(call.args) >= 2:
        return call.args[1]
    return None


def _load_finding_rule_arg(call: ast.Call) -> ast.expr | None:
    """Return a _LoadFinding call's rule-position arg: kind keyword or first positional."""
    for keyword in call.keywords:
        if keyword.arg == "kind":
            return keyword.value
    if call.args:
        return call.args[0]
    return None


def _is_rules_attribute(node: ast.AST) -> bool:
    """True when *node* is a ``rules.<ID>`` access whose ID is a registered rule."""
    return (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "rules"
        and node.attr in ALL_RULES
    )


def _is_recognized_validation_ref(arg: ast.expr | None, enclosing: str | None) -> bool:
    """Whether a ValidationError rule-position arg is an accepted registry reference.

    Accepts ``rules.<ID>`` for a registered id and the two allowlisted bare
    parameter names: ``rule_id`` inside ``_check_result_creg_ref`` and ``rule``
    inside ``validate_qecx_file``. Every other form is rejected (fail-closed).
    """
    if _is_rules_attribute(arg):
        return True
    if isinstance(arg, ast.Name):
        return (
            (arg.id == "rule_id" and enclosing == "_check_result_creg_ref")
            or (arg.id == "rule" and enclosing == "validate_qecx_file")
        )
    return False


def _is_recognized_load_finding_ref(arg: ast.expr | None) -> bool:
    """Whether a _LoadFinding kind arg is a registered rule-id string literal."""
    return (
        isinstance(arg, ast.Constant)
        and isinstance(arg.value, str)
        and arg.value in ALL_RULES
    )


def test_every_emitted_rule_position_is_a_registry_reference() -> None:
    """Every ValidationError and _LoadFinding rule-position argument is a recognized registry reference."""
    offenders: list[str] = []

    for module in _VALIDATION_ERROR_MODULES:
        tree = _module_ast(module)
        for call, enclosing in _calls_with_enclosing_function(tree, "ValidationError"):
            arg = _validation_error_rule_arg(call)
            if not _is_recognized_validation_ref(arg, enclosing):
                form = "no rule argument" if arg is None else ast.dump(arg)
                offenders.append(f"{Path(module.__file__).name}:{call.lineno}: {form}")

    load_tree = _module_ast(_load_pipeline_mod)
    load_name = Path(_load_pipeline_mod.__file__).name
    for call, _enclosing in _calls_with_enclosing_function(load_tree, "_LoadFinding"):
        arg = _load_finding_rule_arg(call)
        if not _is_recognized_load_finding_ref(arg):
            form = "no kind argument" if arg is None else ast.dump(arg)
            offenders.append(f"{load_name}:{call.lineno}: {form}")

    assert not offenders, "Unrecognized rule-position references:\n" + "\n".join(offenders)


def test_every_registered_rule_is_referenced() -> None:
    """Every registered rule id is referenced by at least one emitter site."""
    referenced: set[str] = set()

    for module in _VALIDATION_ERROR_MODULES:
        for node in ast.walk(_module_ast(module)):
            if _is_rules_attribute(node):
                referenced.add(node.attr)

    load_tree = _module_ast(_load_pipeline_mod)
    for call, _enclosing in _calls_with_enclosing_function(load_tree, "_LoadFinding"):
        arg = _load_finding_rule_arg(call)
        if _is_recognized_load_finding_ref(arg):
            referenced.add(arg.value)

    assert referenced == set(ALL_RULES), (
        f"Registered rules referenced nowhere: {sorted(set(ALL_RULES) - referenced)}"
    )
