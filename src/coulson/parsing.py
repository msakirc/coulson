"""ReAct response parsing — DSL vocabulary decoder.

Pure functions. Decode an LLM's text response into a canonical action dict:
  {"action": "tool_call" | "multi_tool_call" | "final_answer" | "clarify"
            | "decompose" | "ask_agent",
   ...}

Three parse strategies tried in order:
  1. Direct JSON parse (fastest)
  2. Markdown ```json``` fence extraction
  3. Brace-depth scan for first top-level object

Plus alias normalization (tool/use_tool/execute → tool_call,
answer/respond/done → final_answer, etc.) and legacy format mapping.

Function-call (litellm tool_calls) responses convert to the same canonical shape.
"""
from __future__ import annotations

import json
import re

from src.tools import TOOL_REGISTRY


# ────────────────────────────────────────────────────────────────────────────
# Public API
# ────────────────────────────────────────────────────────────────────────────


def unwrap_final_answer(content: str) -> str:
    """Extract the 'result' value from a final_answer JSON envelope.

    LLMs often wrap their response in ``{"action": "final_answer", "result": "..."}``
    inside a markdown code block. When the result string contains unescaped
    quotes, ``json.loads`` fails. This helper uses a regex to pull out the
    result value so the downstream artifact pipeline gets clean text instead of
    the raw envelope.

    Returns the extracted result text, or the original content unchanged.
    """
    if '"final_answer"' not in content and '"result"' not in content:
        return content

    # Strip markdown code fences so we work on the JSON body.
    stripped = content.strip()
    if stripped.startswith("```"):
        stripped = stripped.split("\n", 1)[1] if "\n" in stripped else stripped[3:]
        stripped = stripped.rsplit("```", 1)[0].strip()

    # Try clean JSON parse first — fastest path.
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict) and "result" in obj:
            return obj["result"]
    except (json.JSONDecodeError, TypeError):
        pass

    # Regex fallback for UNESCAPED inner quotes: grab everything between
    # "result": " and the last quote before the closing brace. The result
    # field is always the longest string value so the match is greedy. The
    # closing quote must itself be unescaped — ending on an escaped ``\"``
    # truncates the body mid-string (m92 0.0a.draft 2026-12-11: the stored
    # JSON draft lost its closing ``"}]}`` and ended in a lone backslash).
    m = re.search(
        r'"result"\s*:\s*"(.*)(?<!\\)",?\s*(?:"memories"|"subtasks"|\})',
        stripped,
        re.DOTALL,
    )
    if m:
        raw = m.group(1)
        # Un-escape JSON string escapes that survived the regex.
        return raw.replace("\\n", "\n").replace("\\t", "\t").replace('\\"', '"')

    # No real terminator at all: the string was closed with the wrong quote
    # or truncated. Walk it escape-aware to the end and drop envelope debris.
    body = extract_json_string_field(stripped, "result")
    if body is not None:
        return _trim_envelope_debris(unescape_json_string(body))

    return content


_TOOL_MARKERS = (
    '"tool_call"', '"tool":', "<|function_call|>",
    "```tool_code", '"write_file"', '"read_file"',
)


def is_truncated_finish(finish_reason) -> bool:
    """True when the provider stopped because the output-token limit hit.

    litellm normalises most providers to ``"length"``; Gemini-native shapes
    surface ``MAX_TOKENS``.
    """
    return str(finish_reason or "").strip().lower() in ("length", "max_tokens")


def unparsed_disposition(content: str, *, can_correct: bool,
                         truncated: bool = False) -> str:
    """Decide what the react loop does with a response ``parse_action`` rejected.

    Returns one of:
      * ``"accept"``  — substantial natural-language prose; take it as the
        final answer rather than waste a format correction on it.
      * ``"correct"`` — re-prompt for valid JSON (tool-shaped output, short
        output, or a MALFORMED action envelope while budget remains).
      * ``"salvage"`` — malformed envelope with the correction budget spent;
        recover the ``result`` body as a last resort.
      * ``"fail"``    — nothing recoverable and no budget left.

    A malformed envelope is never "prose": accepting it straight away hands a
    hand-parsed, possibly truncated body to the artifact pipeline when the
    model could simply have been asked to fix its JSON (m92 0.0a.draft).

    ``truncated`` (finish_reason=length) overrides everything: output cut off
    by the token limit is never a final answer, neither accepted nor
    salvaged (m92 1.5_lite: a 16.5k-char reasoning monologue cut mid-sentence
    was accepted as the artifact).
    """
    if truncated:
        return "correct" if can_correct else "fail"
    is_envelope = looks_like_action_envelope(content)
    looks_like_tool = any(m in content[:100] for m in _TOOL_MARKERS)
    if len(content) > 200 and not looks_like_tool and not is_envelope:
        return "accept"
    if can_correct:
        return "correct"
    if is_envelope and not looks_like_tool and len(content) > 200:
        return "salvage"
    return "fail"


def looks_like_action_envelope(content: str) -> bool:
    """True when ``content`` is an attempted action envelope (``{"action": …``).

    Used by the react loop to tell a MALFORMED envelope (worth a format
    correction) from substantial natural-language prose (accepted as-is).
    """
    text = re.sub(r"<think>.*?</think>", "", content or "", flags=re.DOTALL)
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        text = text.lstrip()
    return text.startswith("{") and re.search(r'"action"\s*:', text[:300]) is not None


def extract_json_string_field(text: str, key: str) -> str | None:
    """Recover a string field's value from possibly-truncated JSON.

    Walks char-by-char from the first ``"key": "`` match, honoring JSON
    escape rules. Returns the raw escaped-string body up to the first
    unescaped closing ``"`` — or, if the input is truncated mid-string,
    everything captured so far. Returns ``None`` only when the key isn't
    found at all.

    Why this exists: regex fallbacks need a downstream sentinel and either
    fail silently on output that ran out of budget mid-string (task 2890
    user_stories) or end on an escaped quote (m92 0.0a.draft).
    """
    m = re.search(rf'"{key}"\s*:\s*"', text)
    if not m:
        return None
    i = m.end()
    out: list[str] = []
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            # Capture the escape pair verbatim — unescape happens after.
            if i + 1 < len(text):
                out.append(ch + text[i + 1])
                i += 2
                continue
            out.append(ch)
            break
        if ch == '"':
            return "".join(out)
        out.append(ch)
        i += 1
    # Truncated mid-string — return everything captured. The downstream
    # quality check / schema validator will reject if it's unsalvageable.
    return "".join(out)


def unescape_json_string(s: str) -> str:
    """Reverse JSON string escapes. Tolerant of the triple-backslash mess
    Qwen3.5-9B produces on long nested arrays — falls back to manual
    pairwise replacement when strict json decoding fails."""
    try:
        return json.loads(f'"{s}"')
    except (json.JSONDecodeError, ValueError):
        return (
            s.replace("\\\\", "\\")
            .replace('\\"', '"')
            .replace("\\n", "\n")
            .replace("\\t", "\t")
            .replace("\\r", "\r")
        )


def _trim_envelope_debris(text: str) -> str:
    """Drop envelope leftovers trailing a complete JSON value.

    When the result string had no real terminator, the walk runs to EOF and
    picks up the envelope's own tail (``'``, ``}``, whitespace). If the body
    is a complete JSON value followed ONLY by such debris, keep the value.
    """
    lead = text.lstrip()
    if not lead or lead[0] not in "{[":
        return text
    try:
        _, end = json.JSONDecoder().raw_decode(lead)
    except json.JSONDecodeError:
        return text
    if re.fullmatch(r"[\s'\"}\]`]*", lead[end:]):
        return lead[:end]
    return text


def parse_action(content: str) -> dict | None:
    """Extract an action dict from the model's text.

    Pipeline:
      1. try json.loads (clean JSON, also handles fence-stripped)
      2. try every ```json``` fence block
      3. one brace-depth scan (JSON buried in prose)
      4. explicit failure → return None

    Strips ``<think>`` blocks (Qwen3/DeepSeek thinking models). Handles
    legacy action names via alias map and ``{"status": "complete", ...}``
    legacy format.

    Returns None when parsing fails — the caller is responsible for format
    retries or explicit failure handling.
    """
    cleaned = content.strip()

    # Strip <think>…</think> blocks (Qwen3/DeepSeek thinking models).
    # Also handle unclosed <think> (token limit hit mid-think) and
    # orphaned tags from models that ignore enable_thinking=false.
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"<think>.*", "", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"</?think>", "", cleaned).strip()

    # Try 1 — direct parse (strips leading fences too)
    parsed = _try_parse_json(cleaned)
    if parsed is not None:
        norm = _normalize_action(parsed)
        if norm is not None:
            return norm

    # Try 2 — every ```json … ``` block
    json_blocks = re.findall(
        r"```(?:json)?\s*\n?(.*?)\n?\s*```", cleaned, re.DOTALL
    )
    for block in json_blocks:
        parsed = _try_parse_json(block.strip())
        if parsed is not None:
            norm = _normalize_action(parsed)
            if norm is not None:
                return norm

    # Try 3 — brace-depth scan for first top-level object
    if "{" in cleaned:
        start = cleaned.index("{")
        depth = 0
        for i in range(start, len(cleaned)):
            if cleaned[i] == "{":
                depth += 1
            elif cleaned[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(cleaned[start: i + 1])
                        if isinstance(parsed, dict):
                            norm = _normalize_action(parsed)
                            if norm is not None:
                                return norm
                    except json.JSONDecodeError:
                        pass
                    break

    # Explicit failure — no silent fallback to final_answer.
    # The caller must handle None (format retry or explicit fail).
    return None


def parse_function_call(tool_calls: list[dict]) -> dict | None:
    """Convert LiteLLM tool_calls into the canonical action dict.

    Returns a single tool_call for one tool, multi_tool_call for multiple
    concurrent tools, or a pseudo-action (final_answer / clarify).
    Returns None when nothing could be parsed.
    """
    if not tool_calls:
        return None

    first = tool_calls[0]
    first_name = first.get("name", "")
    first_args = first.get("arguments", {})

    # Pseudo-tools always take priority (checked on first call only)
    if first_name == "final_answer":
        return {
            "action": "final_answer",
            "result": first_args.get("result", ""),
            "memories": first_args.get("memories", {}),
        }
    if first_name == "clarify":
        return {
            "action": "clarify",
            "question": first_args.get("question", ""),
        }

    # Single tool call — backwards compatible
    if len(tool_calls) == 1:
        action = {
            "action": "tool_call",
            "tool": first_name,
            "args": first_args,
        }
        # Carry the truncated-arguments marker so the runtime surfaces a
        # 'resend, smaller' nudge instead of running the tool arg-less.
        _err = first.get("arguments_error")
        if _err:
            action["args_error"] = _err
        return action

    # Multiple → multi_tool_call (filter out pseudo-tools)
    tools = []
    for tc in tool_calls:
        name = tc.get("name", "")
        args = tc.get("arguments", {})
        if name in ("final_answer", "clarify"):
            continue
        entry = {"tool": name, "args": args}
        _err = tc.get("arguments_error")
        if _err:
            entry["args_error"] = _err
        tools.append(entry)

    if len(tools) == 1:
        single = {"action": "tool_call", "tool": tools[0]["tool"], "args": tools[0]["args"]}
        if tools[0].get("args_error"):
            single["args_error"] = tools[0]["args_error"]
        return single
    if not tools:
        return None
    return {"action": "multi_tool_call", "tools": tools}


# ────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ────────────────────────────────────────────────────────────────────────────


def _try_parse_json(text: str) -> dict | None:
    """Return parsed dict or None."""
    try:
        stripped = text
        if stripped.startswith("```"):
            stripped = (
                stripped.split("\n", 1)[1] if "\n" in stripped else stripped[3:]
            )
            stripped = stripped.rsplit("```", 1)[0]
        obj = json.loads(stripped.strip())
        return obj if isinstance(obj, dict) else None
    except (json.JSONDecodeError, IndexError):
        return None


def _normalize_action(parsed: dict) -> dict | None:
    """Map any recognised format to the canonical action dict.

    Returns None when the dict doesn't look like a valid action so the caller
    can fall through to the next parsing strategy.
    """
    action = parsed.get("action")

    # ── multi_tool_call passthrough ──
    if action == "multi_tool_call" and "tools" in parsed:
        return parsed

    # ── alias mapping for action field ──
    _aliases = {
        # → tool_call
        "tool":         "tool_call",
        "use_tool":     "tool_call",
        "execute":      "tool_call",
        "call":         "tool_call",
        "run":          "tool_call",
        "invoke":       "tool_call",
        # → final_answer
        "answer":       "final_answer",
        "respond":      "final_answer",
        "response":     "final_answer",
        "reply":        "final_answer",
        "complete":     "final_answer",
        "done":         "final_answer",
        "output":       "final_answer",
        "finish":       "final_answer",
        "result":       "final_answer",
        "final":        "final_answer",
        "summary":      "final_answer",
        # → clarify
        "ask":          "clarify",
        "question":     "clarify",
        "clarification": "clarify",
        # → ask_agent
        "delegate":     "ask_agent",
        "consult":      "ask_agent",
        "query_agent":  "ask_agent",
        # → decompose
        "plan":         "decompose",
        "decompose":    "decompose",
        "break_down":   "decompose",
    }
    if action in _aliases:
        action = _aliases[action]
        parsed["action"] = action

    # ── Tool name used as action, OR wrong action but "tool" key present ──
    if action and action not in (
        "tool_call", "multi_tool_call", "final_answer", "clarify", "decompose",
        "ask_agent",
        "think", "thinking", "reasoning", "analyze",
        "observation", "reflect", "consider",
    ):
        # Case 1: action IS a registered tool name
        if action in TOOL_REGISTRY:
            parsed["tool"] = action
            parsed["action"] = "tool_call"
            action = "tool_call"
            if "args" not in parsed:
                parsed["args"] = {
                    k: v for k, v in parsed.items()
                    if k not in ("action", "tool", "reasoning")
                }
        # Case 2: action is wrong, but "tool" key exists → clearly a tool call
        elif "tool" in parsed:
            parsed["action"] = "tool_call"
            action = "tool_call"
            if "args" not in parsed:
                parsed["args"] = {
                    k: v for k, v in parsed.items()
                    if k not in ("action", "tool", "reasoning")
                }

    # ── Treat thinking/reasoning as non-actions → return None
    # so parser falls through to final_answer fallback ──
    if action in ("think", "thinking", "reasoning", "analyze",
                  "observation", "reflect", "consider"):
        return None

    # ── infer action when key is missing ──
    if not action:
        if "tool" in parsed:
            parsed["action"] = "tool_call"
        elif any(k in parsed for k in (
            "result", "answer", "response", "text",
            "message", "output", "content", "reply",
        )):
            parsed["action"] = "final_answer"
            # Normalize the result key
            for key in ("answer", "response", "text", "message",
                        "output", "content", "reply"):
                if key in parsed and "result" not in parsed:
                    parsed["result"] = parsed.pop(key)
                    break
        elif "status" in parsed:
            # Legacy orchestrator format
            return {
                "action":              "final_answer",
                # Serialize the whole dict as JSON (not str(parsed) → Python
                # repr with single quotes), so downstream json.loads consumers
                # — e.g. verify_review_verdict — can parse a `{status, issues}`
                # reviewer verdict. ensure_ascii=False keeps Turkish intact.
                "result":              parsed.get("result")
                                       or json.dumps(parsed, ensure_ascii=False),
                "subtasks":            parsed.get("subtasks"),
                "plan_summary":        parsed.get("plan_summary"),
                "needs_clarification": parsed.get("clarification"),
                "memories":            parsed.get("memories", {}),
            }
        else:
            return None          # nothing recognisable

    # ── normalise flat tool args → nested "args" ──
    if parsed.get("action") == "tool_call" and "args" not in parsed:
        parsed["args"] = {
            k: v for k, v in parsed.items()
            if k not in ("action", "tool", "reasoning")
        }

    return parsed
