"""
exceptions.py

Exception types for the QEC Exchange Format (QECX) package.

Contents
--------
- QECXError: Base for all qecx domain errors.
- QECXLoadError: Raised when a QECX file cannot be parsed or resolved.
- QECXValidatorError: Raised when the validator machinery itself cannot
  run (e.g. the packaged JSON schema is corrupt). This is distinct from
  ``ValidationError`` (the dataclass returned for each finding produced
  *during* validation): ``QECXValidatorError`` means the validator could
  not start; ``ValidationError`` means it ran and reported a problem
  with the document.
- QECXValidationFailedError: Raised when validation ran successfully and
  produced one or more ``error``-severity findings, and by the save-time
  validation step when a document is still missing required content.
  Used by APIs that validate-and-raise (e.g. ``load_qecx`` with default
  ``validate=True``).
- QECXAuthoringError: Raised when a document-authoring step cannot be
  applied: an entry that duplicates or contradicts what the document
  already declares, or that references a declaration that does not exist.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .validation.validator import ValidationError


class QECXError(Exception):
    """Base for all QEC Exchange Format errors."""
    pass


class QECXLoadError(QECXError):
    """Raised when a QECX file cannot be parsed or resolved."""
    pass


class QECXValidatorError(QECXError):
    """Raised when the validator machinery itself cannot run.

    :class:`qecx.ValidationError` is the dataclass returned for
    each finding of a successful validator run; this exception means the
    validator could not run at all.
    """
    pass


class QECXValidationFailedError(QECXError):
    """Raised when validation ran successfully and produced one or more
    ``error``-severity findings.

    Also raised by the save-time validation step when a document is
    still missing required content: this exception covers both
    full-validation errors and incompleteness, carrying the
    completeness findings in ``findings`` (the same shape ``missing()``
    returns).

    Attributes:
        findings (tuple[ValidationError, ...]): The error-severity
            findings the validation run produced; empty when the raiser
            supplies only a message.
    """

    def __init__(
            self, message: str,
            findings: Sequence[ValidationError] = ()) -> None:
        """Store the failure message and the error-severity findings.

        Args:
            message (str): Human-readable failure summary.
            findings (Sequence[ValidationError]): The error-severity
                findings the run produced; normalized to a tuple.
        """
        super().__init__(message)
        self.findings: tuple[ValidationError, ...] = tuple(findings)


class QECXAuthoringError(QECXError):
    """Raised when a document-authoring step cannot be applied.

    Covers the add-time document-consistency failures of authoring calls:
    an entry that duplicates or contradicts what the document already
    declares, or that references a declaration that does not exist.

    Attributes:
        rule (str | None): Identifier of the violated document rule, when
            the failing check mirrors one; ``None`` otherwise.
        offenders (tuple[object, ...]): The objects that pinpoint the
            failure: the invalid or unresolved elements of the call's
            input, or the registered elements that conflict with or block
            the call. Empty when no such object exists (a bare-name
            lookup, an unknown field name, a failed rebuild construction).
    """

    def __init__(
            self, message: str, rule: str | None = None,
            offenders: Sequence[object] = ()) -> None:
        """Store the failure message with the optional rule and offenders.

        Args:
            message (str): Human-readable failure summary.
            rule (str | None): Identifier of the violated document rule.
            offenders (Sequence[object]): The objects that pinpoint the
                failure; normalized to a tuple.
        """
        super().__init__(message)
        self.rule: str | None = rule
        self.offenders: tuple[object, ...] = tuple(offenders)
