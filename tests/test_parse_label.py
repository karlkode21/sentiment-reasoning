"""Regression tests for `_parse_label` in train_decoder.

The original bug: parser returned the first label in a fixed priority order
(POSITIVE > NEGATIVE > NEUTRAL), so "NEUTRAL objective description followed
by POSITIVE outcome" was parsed as POSITIVE. Fix: pick the first label by
character position, and only consider the first line to ignore any
hallucinated continuations after the real answer.
"""
from outperform.training.train_decoder import _parse_label


def test_picks_first_label_by_position_not_priority():
    text = "NEUTRAL objective description of the statement"
    assert _parse_label(text) == "NEUTRAL"


def test_first_line_only():
    # A runaway generation hallucinating a second statement/answer block
    text = (
        "NEGATIVE fever and cough\n"
        "Statement: another patient with POSITIVE attitude\n"
        "Answer: POSITIVE"
    )
    assert _parse_label(text) == "NEGATIVE"


def test_picks_earliest_when_multiple_on_first_line():
    text = "The sentiment is NEUTRAL not POSITIVE or NEGATIVE"
    assert _parse_label(text) == "NEUTRAL"


def test_lowercase_input():
    assert _parse_label("positive outlook and recovery") == "POSITIVE"


def test_empty_and_missing_label_fallback_to_neutral():
    assert _parse_label("") == "NEUTRAL"
    assert _parse_label("no label word here") == "NEUTRAL"


def test_fallback_scans_whole_text_when_first_line_has_no_label():
    # First line has no label, but later line does
    text = "Some preamble\nPOSITIVE feedback"
    assert _parse_label(text) == "POSITIVE"
