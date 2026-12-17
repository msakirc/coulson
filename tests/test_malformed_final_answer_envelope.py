"""Malformed final_answer envelopes: retry the format, never truncate.

Live m92 (2026-12-11) [0.0a.draft]: the writer emitted

    ```json
    {"action": "final_answer", "result": "{\\"items\\": [...]}\\n'\\n}
    ```

— the ``result`` string closed with ``'``, not ``"``. ``parse_action`` failed,
and because the response was >200 chars and not tool-shaped, react accepted it
as a *natural-language* final answer via ``unwrap_final_answer``. That
helper's greedy regex ended the string on the last ESCAPED quote
(``?\\"}]}``), so the stored artifact lost its closing ``"}]}`` and ended in a
lone backslash.
"""
from __future__ import annotations

import json

from coulson.parsing import looks_like_action_envelope, unwrap_final_answer

# Compact reproduction of the m92 raw response (same defect, fewer slots).
_M92_RAW = (
    "```json\n"
    "{\n"
    '  "action": "final_answer",\n'
    '  "result": "{\\"_schema_version\\": \\"1\\", \\"items\\": '
    '[{\\"n\\": 1, \\"category\\": \\"Audience\\", '
    '\\"question\\": \\"Who is the primary user?\\"}, '
    '{\\"n\\": 14, \\"category\\": \\"Risk\\", '
    '\\"question\\": \\"What risks would kill it?\\"}]}\n'
    "'\n"
    "}\n"
    "```"
)


def test_m92_envelope_unwraps_to_complete_json():
    out = unwrap_final_answer(_M92_RAW)
    data = json.loads(out)  # must be complete, decodable JSON
    assert [it["n"] for it in data["items"]] == [1, 14]
    assert not out.endswith("\\")


def test_unescaped_inner_quotes_still_recovered():
    """The original purpose of the regex fallback must survive."""
    raw = '{"action": "final_answer", "result": "He said "hi" and left"}'
    assert unwrap_final_answer(raw) == 'He said "hi" and left'


def test_clean_envelope_unchanged_behaviour():
    raw = json.dumps({"action": "final_answer", "result": "plain text"})
    assert unwrap_final_answer(raw) == "plain text"


def test_non_envelope_returned_as_is():
    text = "Just a long prose answer with no envelope at all."
    assert unwrap_final_answer(text) == text


def test_truncated_envelope_returns_partial_body_not_raw_envelope():
    raw = '{"action": "final_answer", "result": "Line one\\nLine two, cut'
    assert unwrap_final_answer(raw) == "Line one\nLine two, cut"


def test_looks_like_action_envelope_detects_malformed_json_envelope():
    assert looks_like_action_envelope(_M92_RAW)
    assert looks_like_action_envelope(
        '<think>hmm</think>\n{"action": "final_answer", "result": "x\n}')


def test_looks_like_action_envelope_rejects_prose():
    prose = ("Here is the intake questionnaire for HabitFlow. " * 6)
    assert not looks_like_action_envelope(prose)
    # A JSON artifact without an action key is not an envelope either.
    assert not looks_like_action_envelope('{"items": [1, 2, 3')


# ── react-loop disposition for an unparseable response ──────────────────

from coulson.parsing import unparsed_disposition  # noqa: E402

_PROSE = "Here is the intake questionnaire for HabitFlow, slot by slot. " * 5


def test_malformed_envelope_gets_format_correction_first():
    assert unparsed_disposition(_M92_RAW, can_correct=True) == "correct"


def test_malformed_envelope_salvaged_when_budget_spent():
    assert unparsed_disposition(_M92_RAW, can_correct=False) == "salvage"


def test_long_prose_still_accepted_without_correction():
    assert unparsed_disposition(_PROSE, can_correct=True) == "accept"
    assert unparsed_disposition(_PROSE, can_correct=False) == "accept"


def test_tool_shaped_garbage_corrected_then_fails():
    junk = '{"tool_call": "write_file", "args": {"path": "x' + "y" * 300
    assert unparsed_disposition(junk, can_correct=True) == "correct"
    assert unparsed_disposition(junk, can_correct=False) == "fail"


def test_short_output_corrected_then_fails():
    assert unparsed_disposition("ok", can_correct=True) == "correct"
    assert unparsed_disposition("ok", can_correct=False) == "fail"


# ── truncated responses (finish_reason=length) are never "final answers" ──

def test_truncated_prose_is_corrected_not_accepted():
    """m92 1.5_lite 2026-12-13: a 16.5k-char reasoning monologue cut off
    mid-sentence was accepted as the artifact and passed the lenient
    prose schema fallback."""
    assert unparsed_disposition(_PROSE, can_correct=True,
                                truncated=True) == "correct"


def test_truncated_prose_fails_when_budget_spent():
    assert unparsed_disposition(_PROSE, can_correct=False,
                                truncated=True) == "fail"


def test_truncated_envelope_never_salvaged():
    assert unparsed_disposition(_M92_RAW, can_correct=False,
                                truncated=True) == "fail"


def test_is_truncated_finish_reason():
    from coulson.parsing import is_truncated_finish
    assert is_truncated_finish("length")
    assert is_truncated_finish("MAX_TOKENS")
    assert is_truncated_finish("max_tokens")
    assert not is_truncated_finish("stop")
    assert not is_truncated_finish(None)
    assert not is_truncated_finish("")
