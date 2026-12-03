"""
decoder_validators.py

Decoder-specific validation of the ``decoder_config`` section.

Contents
--------
- DecoderConfigValidator: ABC for per-decoder configuration validation.
- BPOSDConfigValidator: Validator for the ``bposd`` decoder.
- ChromobiusConfigValidator: Validator for the ``chromobius`` decoder.
- PyMatchingConfigValidator: Validator for the ``pymatching`` decoder.
- TesseractConfigValidator: Validator for the ``tesseract`` decoder.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from beartype import beartype

from . import rules
from .validator import ValidationError


class DecoderConfigValidator(ABC):
    """Base for decoder-specific validation of one decoder's config body.

    A concrete validator knows what a single reserved decoder slug requires
    of its config body (which tags must be present and what type their
    values carry) and reports those decoder-specific findings. The findings
    use the generic rule ids ``DECODER_REQUIRED_TAG`` and ``DECODER_TAG_TYPE``
    owned here, with the decoder named in the path and message, so the
    rule-id set does not grow as decoders are added.

    Attributes:
        decoder_identifier (str): The reserved decoder slug this validator
            checks.
        display_name (str): Human-friendly decoder name for display.
    """

    decoder_identifier: str
    display_name: str

    @abstractmethod
    def validate(
        self, body: dict, data: dict, *, json_path: str
    ) -> list[ValidationError]:
        """Validate one decoder's config body against its requirements.

        Args:
            body (dict): The decoder's config body with parametric references
                already resolved.
            data (dict): The full parsed document, available for
                cross-section checks.
            json_path (str): JSON-path prefix for the decoder's body, used to
                build the path of any emitted finding.

        Returns:
            list[ValidationError]: The decoder-specific findings, using rule
            ids ``DECODER_REQUIRED_TAG`` and ``DECODER_TAG_TYPE``; empty when
            the body satisfies the decoder's requirements.
        """
        raise NotImplementedError

    @classmethod
    @beartype
    def for_slug(cls, slug: str) -> type[DecoderConfigValidator] | None:
        """Return the validator class registered for a decoder slug.

        Args:
            slug (str): The decoder slug to look up.

        Returns:
            type[DecoderConfigValidator] | None: The registered validator
            class, or ``None`` when ``slug`` is not in the reserved set.
        """
        return _DECODER_VALIDATORS.get(slug)


class BPOSDConfigValidator(DecoderConfigValidator):
    """Validator for the ``bposd`` decoder.

    An empty config body is valid: bposd requires no tags.
    """

    decoder_identifier = "bposd"
    display_name = "BP-OSD"

    @beartype
    def validate(
        self, body: dict, data: dict, *, json_path: str
    ) -> list[ValidationError]:
        """Validate a ``bposd`` config body.

        Args:
            body (dict): The decoder's config body with parametric references
                already resolved.
            data (dict): The full parsed document, available for
                cross-section checks.
            json_path (str): JSON-path prefix for the decoder's body, used to
                build the path of any emitted finding.

        Returns:
            list[ValidationError]: An empty list: bposd requires no tags.
        """
        return []


class ChromobiusConfigValidator(DecoderConfigValidator):
    """Validator for the ``chromobius`` decoder.

    The chromobius config requires an integer ``color`` tag.
    """

    decoder_identifier = "chromobius"
    display_name = "Chromobius"

    @beartype
    def validate(
        self, body: dict, data: dict, *, json_path: str
    ) -> list[ValidationError]:
        """Validate a ``chromobius`` config body.

        Args:
            body (dict): The decoder's config body with parametric references
                already resolved.
            data (dict): The full parsed document, available for
                cross-section checks.
            json_path (str): JSON-path prefix for the decoder's body, used to
                build the path of any emitted finding.

        Returns:
            list[ValidationError]: Findings for a missing or wrongly-typed
            ``color`` tag, using rule ids ``DECODER_REQUIRED_TAG`` and
            ``DECODER_TAG_TYPE``; empty when the body satisfies the
            requirements.
        """
        errors: list[ValidationError] = []
        color = body.get("color")
        if color is None:
            errors.append(ValidationError(
                f"{json_path}.color", rules.DECODER_REQUIRED_TAG,
                "The chromobius decoder requires an integer 'color' tag.",
                "error",
            ))
            return errors

        # A non-dict color violates the schema shape; nothing to int-check here.
        if not isinstance(color, dict):
            return errors

        # color is an anchor map: source keys -> list of leaves, and the
        # reserved syndrome_measurement key -> {variant: {creg: list}}.
        for anchor_key, value in color.items():
            leaves: list = []
            if anchor_key == "syndrome_measurement":
                if not isinstance(value, dict):
                    continue
                for creg_map in value.values():
                    if not isinstance(creg_map, dict):
                        continue
                    for creg_list in creg_map.values():
                        if isinstance(creg_list, list):
                            leaves.extend(creg_list)
            elif isinstance(value, list):
                leaves.extend(value)
            else:
                continue

            # bool is an int subclass but is not a valid color value.
            if any(isinstance(v, bool) or not isinstance(v, int) for v in leaves):
                errors.append(ValidationError(
                    f"{json_path}.color.{anchor_key}", rules.DECODER_TAG_TYPE,
                    f"The chromobius 'color' tag under anchor '{anchor_key}' "
                    f"must contain only integer values.",
                    "error",
                ))
        return errors


class PyMatchingConfigValidator(DecoderConfigValidator):
    """Validator for the ``pymatching`` decoder.

    An empty config body is valid: pymatching requires no tags.
    """

    decoder_identifier = "pymatching"
    display_name = "PyMatching"

    @beartype
    def validate(
        self, body: dict, data: dict, *, json_path: str
    ) -> list[ValidationError]:
        """Validate a ``pymatching`` config body.

        Args:
            body (dict): The decoder's config body with parametric references
                already resolved.
            data (dict): The full parsed document, available for
                cross-section checks.
            json_path (str): JSON-path prefix for the decoder's body, used to
                build the path of any emitted finding.

        Returns:
            list[ValidationError]: An empty list: pymatching requires no tags.
        """
        return []


class TesseractConfigValidator(DecoderConfigValidator):
    """Validator for the ``tesseract`` decoder.

    An empty config body is valid: tesseract requires no tags.
    """

    decoder_identifier = "tesseract"
    display_name = "Tesseract"

    @beartype
    def validate(
        self, body: dict, data: dict, *, json_path: str
    ) -> list[ValidationError]:
        """Validate a ``tesseract`` config body.

        Args:
            body (dict): The decoder's config body with parametric references
                already resolved.
            data (dict): The full parsed document, available for
                cross-section checks.
            json_path (str): JSON-path prefix for the decoder's body, used to
                build the path of any emitted finding.

        Returns:
            list[ValidationError]: An empty list: tesseract requires no tags.
        """
        return []


# Reserved decoder slugs map to their decoder-specific validators; the keys
# are the reserved set the structural checks accept without a
# DECODER_UNKNOWN_SLUG finding.
_DECODER_VALIDATORS: dict[str, type[DecoderConfigValidator]] = {
    "bposd": BPOSDConfigValidator,
    "chromobius": ChromobiusConfigValidator,
    "pymatching": PyMatchingConfigValidator,
    "tesseract": TesseractConfigValidator,
}
