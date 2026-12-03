"""
_json.py

JSON-native value checks shared by the free-form mapping fields.

Contents
--------
- _is_json_native: Whether a value is a JSON-native scalar or container.
- _validate_json_native_mapping: Validate every value of a mapping field.
"""
from __future__ import annotations

from collections.abc import Mapping


def _is_json_native(value: object) -> bool:
    """Return whether ``value`` is JSON-native.

    The JSON-native values are ``None``, booleans, integers, floats,
    strings, and lists or string-keyed dicts of such values.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return True
    if isinstance(value, list):
        return all(_is_json_native(item) for item in value)
    if isinstance(value, dict):
        return all(
            isinstance(key, str) and _is_json_native(item)
            for key, item in value.items()
        )
    return False


def _validate_json_native_mapping(mapping: Mapping[str, object], field_name: str) -> None:
    """Validate that every value of the named mapping field is JSON-native.

    Raises:
        ValueError: If a value is not JSON-native.
    """
    for key, value in mapping.items():
        if not _is_json_native(value):
            raise ValueError(
                f"{field_name}[{key!r}] must be JSON-native, got {type(value).__name__}"
            )
