"""Construction and engine-agreement contracts for the decoder vocabulary."""
from __future__ import annotations

import pytest

from qecx.model import DecoderEntry, DecoderTag, SyndromeSource

from .conftest import assert_construction_engine_agreement

_DECODER_TAG_EMPTY = "DECODER_TAG_EMPTY"


# ---------------------------------------------------------------------------
# DecoderTag
# ---------------------------------------------------------------------------


def test_decoder_tag_rejects_empty_anchors(color_code_qecx_dict: dict) -> None:
    """A tag anchoring neither source nor overrides is rejected, agreeing with DECODER_TAG_EMPTY."""
    def mutate(d: dict) -> None:
        d["decoder_config"]["chromobius"]["color"] = {}

    assert_construction_engine_agreement(
        lambda: DecoderTag(name="color"),
        color_code_qecx_dict, mutate, _DECODER_TAG_EMPTY)


def test_decoder_tag_accepts_source_anchor() -> None:
    """A tag carrying a source-anchored value list constructs a ``DecoderTag``."""
    tag = DecoderTag(name="color", by_source={SyndromeSource.H_X: [0, 1, 2]})
    assert tag.name == "color" and SyndromeSource.H_X in tag.by_source


# ---------------------------------------------------------------------------
# DecoderEntry
# ---------------------------------------------------------------------------


def test_decoder_entry_rejects_non_json_native_parameter() -> None:
    """A non-JSON-native ``parameters`` value is rejected with ``ValueError``."""
    with pytest.raises(ValueError):
        DecoderEntry(slug="pymatching", parameters={"weights": {1, 2}})


def test_decoder_entry_rejects_duplicate_tag_names() -> None:
    """Two tags sharing a name are rejected with ``ValueError``."""
    tags = (
        DecoderTag(name="color", by_source={SyndromeSource.H_X: [0]}),
        DecoderTag(name="color", by_source={SyndromeSource.H_Z: [0]}),
    )
    with pytest.raises(ValueError):
        DecoderEntry(slug="chromobius", tags=tags)


def test_decoder_entry_accepts_bare_slug() -> None:
    """An entry declaring only its slug (no parameters or tags) is a legal declaration."""
    entry = DecoderEntry(slug="pymatching")
    assert entry.slug == "pymatching" and entry.tags == ()
