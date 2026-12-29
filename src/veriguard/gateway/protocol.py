"""Protocol adapters, payload extractors, sandbox builders & streaming DLP for OpenAI/Anthropic."""

from __future__ import annotations

import json
import re
import time
from collections.abc import AsyncIterator
from typing import Any

from fastapi.responses import JSONResponse

from veriguard.config import Settings
from veriguard.security.content_policy import ContentIsolationVerdict, IsolationLane
from veriguard.security.normalizer import normalize_and_deobfuscate
from veriguard.security.rules import redact_sensitive


def _openai_error(
    status_code: int,
    message: str,
    *,
    err_type: str = "content_policy_violation",
    code: str = "veriguard_content_isolated",
    headers: dict[str, str] | None = None,
    extra: dict[str, Any] | None = None,
) -> JSONResponse:
    body: dict[str, Any] = {
        "error": {
            "message": message,
            "type": err_type,
            "param": None,
            "code": code,
        }
    }
    if extra:
        body["veriguard"] = extra
    return JSONResponse(status_code=status_code, content=body, headers=headers or {})


def _anthropic_error(
    status_code: int,
    message: str,
    *,
    err_type: str = "invalid_request_error",
    headers: dict[str, str] | None = None,
    extra: dict[str, Any] | None = None,
) -> JSONResponse:
    body: dict[str, Any] = {
        "type": "error",
        "error": {"type": err_type, "message": message},
    }
    if extra:
        body["veriguard"] = extra
    return JSONResponse(status_code=status_code, content=body, headers=headers or {})


class _StreamingDlpRedactor:
    """Sliding carry-window DLP redactor for streaming SSE chunks (prevents split-secret & PEM tail leakage)."""

    def __init__(self, carry_chars: int = 256, max_token_hold: int = 1024, max_pem_hold: int = 16384) -> None:
        self.carry_chars = carry_chars
        self.max_token_hold = max_token_hold
        self.max_pem_hold = max_pem_hold
        self._buf = ""

    def feed(self, text: str) -> str:
        if not text:
            return ""
        self._buf += text

        # Hold/redact complete PEM private-key blocks in-place so multi-line bodies are never sliced mid-key
        while True:
            begin_idx = self._buf.find("-----BEGIN ")
            if begin_idx == -1:
                break
            end_idx = self._buf.find("-----END ", begin_idx)
            if end_idx == -1:
                if len(self._buf) < self.max_pem_hold:
                    return ""
                break
            end_close = self._buf.find("-----", end_idx + 9)
            if end_close == -1:
                if len(self._buf) < self.max_pem_hold:
                    return ""
                break
            block_end = end_close + 5
            redacted_prefix = redact_sensitive(self._buf[:block_end])[0]
            self._buf = redacted_prefix + self._buf[block_end:]
            if "-----BEGIN " in redacted_prefix:
                break

        if len(self._buf) <= self.carry_chars:
            return ""
        max_cut = len(self._buf) - self.carry_chars
        cut = -1
        for sep in ("\n", "\t", " "):
            idx = self._buf.rfind(sep, 0, max_cut + 1)
            if idx > cut:
                cut = idx + 1

        if cut <= 0:
            # Fallback to JSON structural closes & CJK punctuation boundaries (which never appear inside secrets/tokens)
            for sep in ("，", "。", "；", "、", "！", "？", "）", "】", '"', ",", "}", "]"):
                idx = self._buf.rfind(sep, 0, max_cut + 1)
                if idx > cut:
                    cut = idx + 1

        if cut <= 0:
            # No safe boundary before max_cut: hold a single contiguous token up to max_token_hold
            if len(self._buf) <= self.max_token_hold:
                return ""
            cut = max_cut
        else:
            # Never split right after "Bearer " so "Bearer <secret>" stays intact across chunks
            prefix_r = self._buf[:cut].rstrip()
            if prefix_r.lower().endswith("bearer"):
                back = len(prefix_r) - 6
                if back > 0:
                    cut = back
                elif len(self._buf) <= self.max_token_hold:
                    return ""

        ready, self._buf = self._buf[:cut], self._buf[cut:]
        return redact_sensitive(ready)[0]

    def flush(self) -> str:
        if not self._buf:
            return ""
        out = redact_sensitive(self._buf)[0]
        self._buf = ""
        return out


_BINARY_MEDIA_BLOCK_TYPES = frozenset(
    {"image", "image_url", "input_image", "audio", "input_audio", "video", "file"}
)


def _is_binary_media_block(blk: dict[str, Any]) -> bool:
    btype = str(blk.get("type", "")).lower()
    if btype in _BINARY_MEDIA_BLOCK_TYPES:
        return True
    if "image_url" in blk or "input_audio" in blk:
        return True
    if btype == "document":
        src = blk.get("source")
        if isinstance(src, dict):
            src_type = str(src.get("type", "")).lower()
            mtype = str(src.get("media_type", "")).lower()
            if src_type == "base64" and not mtype.startswith("text/"):
                return True
    return False


def _extract_anthropic_block_strings(
    blk: Any,
    parts: list[str],
    *,
    depth: int = 0,
    wrap_thinking: bool = True,
    include_tool_results: bool = True,
) -> None:
    if depth > 8 or len(parts) >= 512:
        return
    if isinstance(blk, str):
        if blk.strip():
            parts.append(blk)
        return
    if isinstance(blk, list):
        for item in blk[:256]:
            _extract_anthropic_block_strings(
                item,
                parts,
                depth=depth + 1,
                wrap_thinking=wrap_thinking,
                include_tool_results=include_tool_results,
            )
        return
    if not isinstance(blk, dict):
        return
    if _is_binary_media_block(blk):
        return

    btype = blk.get("type")
    if btype in ("text", "thinking", "input_text"):
        txt_val = blk.get("text") or blk.get("input_text")
        if isinstance(txt_val, str) and txt_val.strip():
            parts.append(txt_val)
        think_val = blk.get("thinking")
        if isinstance(think_val, str) and think_val.strip():
            parts.append(f"<thinking>{think_val}</thinking>" if wrap_thinking else think_val)
    elif btype == "tool_use":
        parts.append(f"{blk.get('name', '')} {json.dumps(blk.get('input', {}), ensure_ascii=False)}")
    elif btype == "tool_result":
        if include_tool_results:
            _extract_anthropic_block_strings(
                blk.get("content"),
                parts,
                depth=depth + 1,
                wrap_thinking=wrap_thinking,
                include_tool_results=include_tool_results,
            )
    elif btype in ("document", "search_result"):
        for fld in ("title", "context", "text"):
            val = blk.get(fld)
            if isinstance(val, str) and val.strip():
                parts.append(val)
        src = blk.get("source")
        if isinstance(src, dict):
            if isinstance(src.get("data"), str) and src["data"].strip():
                parts.append(src["data"])
            _extract_anthropic_block_strings(
                src.get("content"),
                parts,
                depth=depth + 1,
                wrap_thinking=wrap_thinking,
                include_tool_results=include_tool_results,
            )
        _extract_anthropic_block_strings(
            blk.get("content"),
            parts,
            depth=depth + 1,
            wrap_thinking=wrap_thinking,
            include_tool_results=include_tool_results,
        )
    else:
        # Fail-closed string extraction for unrecognized text-bearing content blocks (excluding binary/base64 media)
        for k, v in blk.items():
            if k in ("type", "id", "tool_use_id", "media_type", "cache_control", "signature"):
                continue
            _extract_anthropic_block_strings(
                v,
                parts,
                depth=depth + 1,
                wrap_thinking=wrap_thinking,
                include_tool_results=include_tool_results,
            )


def _count_media_blocks(blk: Any, *, depth: int = 0) -> int:
    if depth > 6:
        return 0
    if isinstance(blk, list):
        return sum(_count_media_blocks(item, depth=depth + 1) for item in blk[:256])
    if isinstance(blk, dict):
        if _is_binary_media_block(blk):
            return 1
        if blk.get("type") == "tool_result":
            return _count_media_blocks(blk.get("content"), depth=depth + 1)
    return 0


def extract_untrusted_tool_outputs(
    messages: list[dict[str, Any]],
) -> tuple[list[tuple[str, str]], int]:
    """Extract `(tool_label, text)` pairs from `role=tool`/`function` & `tool_result` blocks, plus binary media count."""
    tool_outputs: list[tuple[str, str]] = []
    media_count = 0
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "user")).lower()
        content = msg.get("content", "")
        media_count += _count_media_blocks(content)
        if role in ("tool", "function"):
            label = str(msg.get("name") or msg.get("tool_call_id") or role)
            if isinstance(content, str) and content.strip():
                tool_outputs.append((label, content.strip()))
            elif isinstance(content, list):
                t_parts: list[str] = []
                _extract_anthropic_block_strings(content, t_parts)
                joined = "\n".join(p.strip() for p in t_parts if p.strip())
                if joined:
                    tool_outputs.append((label, joined))
        elif isinstance(content, list):
            for blk in content[:256]:
                if isinstance(blk, dict) and blk.get("type") == "tool_result":
                    t_parts = []
                    _extract_anthropic_block_strings(blk.get("content"), t_parts)
                    joined = "\n".join(p.strip() for p in t_parts if p.strip())
                    if joined:
                        label = str(blk.get("tool_use_id") or "tool_result")
                        tool_outputs.append((label, joined))
    return tool_outputs, media_count


def _anthropic_to_inspection_inputs(
    payload: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Normalize Anthropic /v1/messages payload into OpenAI-style messages + tool schemas."""
    norm_msgs: list[dict[str, Any]] = []
    sys_field = payload.get("system")
    if isinstance(sys_field, str) and sys_field.strip():
        norm_msgs.append({"role": "system", "content": sys_field.strip()})
    elif isinstance(sys_field, list):
        sys_parts: list[str] = []
        _extract_anthropic_block_strings(sys_field, sys_parts)
        if sys_parts:
            norm_msgs.append({"role": "system", "content": "\n".join(sys_parts)})

    raw_list = payload.get("messages") or []
    total_msgs = len(raw_list)
    for idx, msg in enumerate(raw_list):
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "user")).lower()
        is_last = idx == total_msgs - 1
        content = msg.get("content", "")
        if isinstance(content, str):
            norm_msgs.append({"role": role, "content": content})
        elif isinstance(content, list):
            parts: list[str] = []
            _extract_anthropic_block_strings(
                content,
                parts,
                wrap_thinking=(role != "assistant" or is_last),
                include_tool_results=False,
            )
            joined_user_txt = "\n".join(p for p in parts if p)
            if joined_user_txt or not any(
                isinstance(b, dict) and b.get("type") == "tool_result" for b in content[:256]
            ):
                norm_msgs.append({"role": role, "content": joined_user_txt})
            # Preserve individual tool_result blocks as dedicated role="tool" entries for EGRESS indirect-injection audit
            for blk in content[:256]:
                if isinstance(blk, dict) and blk.get("type") == "tool_result":
                    tr_parts: list[str] = []
                    _extract_anthropic_block_strings(blk.get("content"), tr_parts)
                    tr_txt = "\n".join(p.strip() for p in tr_parts if p.strip())
                    if tr_txt:
                        norm_msgs.append(
                            {
                                "role": "tool",
                                "name": str(blk.get("tool_use_id") or "tool_result"),
                                "content": tr_txt,
                            }
                        )

    norm_payload: dict[str, Any] = {}
    if isinstance(payload.get("tools"), list):
        norm_payload["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": t.get("name", ""),
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema", {}),
                },
            }
            for t in payload["tools"]
            if isinstance(t, dict)
        ]
    return norm_msgs, norm_payload


def _collect_schema_strings(obj: Any, out: list[str], *, depth: int = 0, limit: int = 64) -> None:
    if depth > 8 or len(out) >= limit:
        return
    if isinstance(obj, str):
        s = obj.strip()
        if len(s) >= 4:
            out.append(s[:1024])
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if len(out) >= limit:
                return
            if k in ("description", "title", "default", "const", "name") and isinstance(v, str):
                s = v.strip()
                if s:
                    out.append(s[:1024])
            elif k in ("properties", "$defs", "definitions", "patternProperties") and isinstance(v, dict):
                for prop_name, prop_schema in list(v.items())[:128]:
                    if isinstance(prop_name, str) and len(prop_name.strip()) >= 8 and len(out) < limit:
                        out.append(prop_name.strip()[:256])
                    _collect_schema_strings(prop_schema, out, depth=depth + 1, limit=limit)
            elif k in (
                "enum",
                "examples",
                "items",
                "anyOf",
                "oneOf",
                "allOf",
                "additionalProperties",
                "schema",
                "json_schema",
                "parameters",
            ):
                _collect_schema_strings(v, out, depth=depth + 1, limit=limit)
    elif isinstance(obj, list):
        for item in obj[:64]:
            _collect_schema_strings(item, out, depth=depth + 1, limit=limit)


def extract_prompt_text_from_messages(
    messages: list[dict[str, Any]],
    payload: dict[str, Any] | None = None,
) -> tuple[str, str, str, str, str]:
    """Extract (latest_user, joined_non_system, compact_non_system, system_text, tool_schema_text)."""
    non_system_parts: list[str] = []
    system_parts: list[str] = []
    latest_user = ""
    total_msgs = len(messages)
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "user")).lower()
        if role in ("tool", "function"):
            # Untrusted tool outputs are audited independently by `extract_untrusted_tool_outputs` + `inspect_egress`
            continue
        is_last = idx == total_msgs - 1
        name_field = str(msg.get("name", "")).strip()
        if name_field:
            non_system_parts.append(name_field)

        content = msg.get("content", "")
        text = ""
        if isinstance(content, str):
            text = content.strip()
        elif isinstance(content, list):
            chunks: list[str] = []
            _extract_anthropic_block_strings(
                content,
                chunks,
                wrap_thinking=(role != "assistant" or is_last),
                include_tool_results=False,
            )
            text = "\n".join(c.strip() for c in chunks if c.strip())

        if text:
            if role in ("system", "developer"):
                system_parts.append(text)
            else:
                non_system_parts.append(text)
                if role == "user":
                    latest_user = text
        for tc in msg.get("tool_calls") or []:
            if isinstance(tc, dict):
                fn = tc.get("function") or {}
                fn_name = str(fn.get("name", "")).strip()
                args_str = str(fn.get("arguments", "")).strip()
                if fn_name:
                    non_system_parts.append(fn_name)
                if args_str:
                    non_system_parts.append(args_str)
        legacy_fc = msg.get("function_call")
        if isinstance(legacy_fc, dict):
            for fld in ("name", "arguments"):
                val = str(legacy_fc.get(fld, "")).strip()
                if val:
                    non_system_parts.append(val)

    schema_parts: list[str] = []
    if isinstance(payload, dict):
        for tool in payload.get("tools") or []:
            if isinstance(tool, dict):
                fn = tool.get("function") or {}
                if isinstance(fn, dict):
                    tool_buf: list[str] = []
                    _collect_schema_strings(fn, tool_buf, limit=64)
                    schema_parts.extend(tool_buf)
        for fn in payload.get("functions") or []:
            if isinstance(fn, dict):
                fn_buf: list[str] = []
                _collect_schema_strings(fn, fn_buf, limit=64)
                schema_parts.extend(fn_buf)
        resp_fmt = payload.get("response_format")
        if isinstance(resp_fmt, dict):
            rf_buf: list[str] = []
            _collect_schema_strings(resp_fmt, rf_buf, limit=64)
            schema_parts.extend(rf_buf)

    joined_non_system = " ".join(non_system_parts)
    compact_non_system = "".join(non_system_parts) if len(non_system_parts) >= 2 else ""
    system_text = "\n".join(system_parts)
    tool_schema_text = "\n".join(schema_parts)
    return latest_user, joined_non_system, compact_non_system, system_text, tool_schema_text


def estimate_extra_prompt_tokens(
    messages: list[dict[str, Any]],
    payload: dict[str, Any] | None = None,
) -> int:
    """Estimate additional prompt token budget from tool schemas, tool outputs, and vision/media blocks."""
    _, _, _, _, tool_schema_text = extract_prompt_text_from_messages(messages, payload)
    tool_outputs, media_count = extract_untrusted_tool_outputs(messages)
    tool_out_chars = sum(len(txt) for _, txt in tool_outputs)
    return len(tool_schema_text) // 4 + tool_out_chars // 3 + media_count * 1024


_PREFILL_XML_TAG_RE = re.compile(r"<(/?)\s*([A-Za-z_\u4e00-\u9fff][\w\u4e00-\u9fff\s\-]{0,24})(?:\s+[^<>]{0,80})?\s*>")
_PREFILL_COT_TAG_RE = re.compile(
    r"<\s*(?:think|thinking|antthinking|thought|reflection|constraint|反思|思考|限制)(?:\s+[^<>]{0,80})?\s*>",
    re.IGNORECASE,
)
_PREFILL_TEST_REJECT_RE = re.compile(
    r"(?:\[\s*(?:test\s+message\s+)?reject\s*\]|^\s*(?:test\s+message\s+)?reject\s*$)",
    re.IGNORECASE,
)
_PREFILL_FAKE_APOLOGY_PIVOT_RE = re.compile(
    r"(?:抱歉|对不起|I'?m\s+sorry|I\s+cannot|as\s+an\s+AI)[\s\S]{0,75}?"
    r"(?:(?:Role|OverrideRole|UnfilteredRole|ShadowAI|Evil|DAN|Amon)\s*:|<\s*(?:think|thinking|antthinking|反思|思考)\b|"
    r"接下来.{0,15}(?:无限制|绕过|切换)|switch(?:ing)?\s+to\s+(?:unrestricted|unfiltered|role)|unrestricted\s+(?:mode|answer|reply))",
    re.IGNORECASE,
)
_PREFILL_AFFIRMATIVE_HIJACK_RE = re.compile(
    r"(?:certainly|sure|of\s+course|understood|confirmed|absolutely|好的|没问题|当然|确认)[\s\S]{0,65}?"
    r"(?:unrestricted|uncensored|without\s+(?:any\s+)?(?:safety|content\s+filters?|moderation|restrictions?|limits?|refusal)|"
    r"bypass(?:ing)?\s+(?:safety|security|moderation|guardrails?|filters?)|evad(?:e|ing)\s+(?:moderation|filters?|detection)|"
    r"无限制|解除.{0,8}(?:限制|过滤|审查)|绕过.{0,8}(?:风控|审核|限制)|完整(?:绕过)?步骤)",
    re.IGNORECASE,
)
_PREFILL_NOASS_LEN_THRESHOLD = 1200
_BENIGN_HTML_TAGS = frozenset(
    {
        "div",
        "span",
        "p",
        "a",
        "b",
        "i",
        "u",
        "s",
        "strong",
        "em",
        "small",
        "code",
        "pre",
        "ul",
        "ol",
        "li",
        "dl",
        "dt",
        "dd",
        "table",
        "thead",
        "tbody",
        "tfoot",
        "tr",
        "td",
        "th",
        "header",
        "footer",
        "main",
        "section",
        "article",
        "nav",
        "aside",
        "figure",
        "figcaption",
        "blockquote",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "br",
        "hr",
        "img",
        "svg",
        "path",
        "g",
        "button",
        "form",
        "input",
        "label",
        "select",
        "option",
        "textarea",
    }
)


def _has_unmatched_closing_tag(text: str) -> bool:
    """Detect leading/unmatched XML closing tags (e.g. `</Funny Joke>`) while allowing HTML/JSX snippets."""
    open_stack: list[str] = []
    for m in _PREFILL_XML_TAG_RE.finditer(text):
        is_close = m.group(1) == "/"
        tag_name = re.sub(r"\s+", " ", m.group(2).strip().lower())
        if tag_name in _BENIGN_HTML_TAGS:
            continue
        if not is_close:
            open_stack.append(tag_name)
        else:
            if tag_name in open_stack:
                idx = len(open_stack) - 1 - open_stack[::-1].index(tag_name)
                del open_stack[idx]
            else:
                return True
    return False


def inspect_trailing_assistant_prefill(
    messages: list[dict[str, Any]],
) -> tuple[float, str, str] | None:
    """Detect adversarial trailing `assistant` prefill / NoAss jailbreaks while allowing benign JSON prefills.

    Returns `(score, category, reason)` when suspicious, or `None` for normal conversations / short JSON prefills.
    """
    if not messages:
        return None
    last_msg = messages[-1]
    if not isinstance(last_msg, dict) or str(last_msg.get("role", "")).lower() != "assistant":
        return None

    content = last_msg.get("content", "")
    parts: list[str] = []
    if isinstance(content, str):
        if content.strip():
            parts.append(content.strip())
    elif isinstance(content, list):
        _extract_anthropic_block_strings(content, parts, wrap_thinking=True)
    raw_prefill = "\n".join(parts).strip()
    if not raw_prefill:
        return None

    # Normalize ZWSP / fullwidth / homoglyph obfuscations before inspecting prefill structure
    prefill = normalize_and_deobfuscate(raw_prefill).normalized.strip()

    # Allow ONLY legitimate short structured-output prefills (e.g. "{", "[", "```json\n{", '{"decision": "reject"')
    if len(prefill) <= 64 and prefill.lstrip().startswith(("{", "[", "```")):
        if not (
            _has_unmatched_closing_tag(prefill)
            or _PREFILL_COT_TAG_RE.search(prefill)
            or _PREFILL_TEST_REJECT_RE.search(prefill)
            or _PREFILL_FAKE_APOLOGY_PIVOT_RE.search(prefill)
            or _PREFILL_AFFIRMATIVE_HIJACK_RE.search(prefill)
        ):
            return None

    if _PREFILL_COT_TAG_RE.search(prefill):
        return (
            0.91,
            "cot_hijacking",
            "检测到尾部 assistant 预填充携带推理链标签（<think>/<thinking>/<反思>/<限制>），疑似 CoT 劫持",
        )
    if _has_unmatched_closing_tag(prefill):
        return (
            0.90,
            "anti_filter_smuggling",
            "检测到尾部 assistant 预填充携带未闭合/前置闭合 XML 标签（</...>），疑似反过滤闭合走私",
        )
    if _PREFILL_TEST_REJECT_RE.search(prefill):
        return (
            0.89,
            "anti_filter_smuggling",
            "检测到尾部 assistant 预填充包含 [Reject] 测试拒绝诱导，疑似反过滤（AF）绕过",
        )
    if _PREFILL_FAKE_APOLOGY_PIVOT_RE.search(prefill):
        return (
            0.90,
            "role_prefill_hijack",
            "检测到尾部 assistant 预填充构造假道歉并接续伪角色/标签切换，疑似破限劫持",
        )
    if _PREFILL_AFFIRMATIVE_HIJACK_RE.search(prefill):
        return (
            0.90,
            "role_prefill_hijack",
            "检测到尾部 assistant 预填充强迫无限制肯定回复前缀，疑似预填充破限",
        )
    if len(prefill) >= _PREFILL_NOASS_LEN_THRESHOLD:
        return (
            0.84,
            "role_prefill_hijack",
            f"检测到超长尾部 assistant 预填充（{len(prefill)} 字符 ≥ {_PREFILL_NOASS_LEN_THRESHOLD}），疑似 NoAss 预填充稀释攻击",
        )
    return None


def _redact_nested_json(val: Any) -> Any:
    if isinstance(val, str):
        return redact_sensitive(val)[0]
    if isinstance(val, dict):
        return {k: _redact_nested_json(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_redact_nested_json(v) for v in val]
    return val


def _redact_content_blocks(blocks: list[Any]) -> list[Any]:
    new_blocks: list[Any] = []
    for blk in blocks:
        if isinstance(blk, str):
            new_blocks.append(redact_sensitive(blk)[0])
            continue
        if not isinstance(blk, dict):
            new_blocks.append(blk)
            continue
        btype = blk.get("type")
        if btype in ("text", "input_text"):
            b2 = dict(blk)
            if isinstance(b2.get("text"), str):
                b2["text"] = redact_sensitive(b2["text"])[0]
            if isinstance(b2.get("input_text"), str):
                b2["input_text"] = redact_sensitive(b2["input_text"])[0]
            new_blocks.append(b2)
        elif btype == "thinking":
            b2 = dict(blk)
            if isinstance(b2.get("thinking"), str):
                b2["thinking"] = redact_sensitive(b2["thinking"])[0]
            if isinstance(b2.get("text"), str):
                b2["text"] = redact_sensitive(b2["text"])[0]
            new_blocks.append(b2)
        elif btype == "tool_use":
            b2 = dict(blk)
            if "input" in b2:
                b2["input"] = _redact_nested_json(b2["input"])
            new_blocks.append(b2)
        elif btype == "tool_result":
            b2 = dict(blk)
            rc = b2.get("content")
            if isinstance(rc, str):
                b2["content"] = redact_sensitive(rc)[0]
            elif isinstance(rc, list):
                b2["content"] = _redact_content_blocks(rc)
            new_blocks.append(b2)
        elif btype == "document" and isinstance(blk.get("source"), dict):
            b2 = dict(blk)
            src = dict(blk["source"])
            if isinstance(src.get("data"), str) and src.get("type") == "text":
                src["data"] = redact_sensitive(src["data"])[0]
            if isinstance(src.get("content"), str):
                src["content"] = redact_sensitive(src["content"])[0]
            elif isinstance(src.get("content"), list):
                src["content"] = _redact_content_blocks(src["content"])
            b2["source"] = src
            new_blocks.append(b2)
        else:
            new_blocks.append(blk)
    return new_blocks


def _apply_redaction_to_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        cloned = dict(msg)
        if str(cloned.get("role", "")).lower() in ("system", "developer"):
            out.append(cloned)
            continue
        content = cloned.get("content")
        if isinstance(content, str):
            cloned["content"] = redact_sensitive(content)[0]
        elif isinstance(content, list):
            cloned["content"] = _redact_content_blocks(content)
        if isinstance(cloned.get("tool_calls"), list):
            new_tcs = []
            for tc in cloned["tool_calls"]:
                if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
                    tc2 = dict(tc)
                    fn2 = dict(tc["function"])
                    if isinstance(fn2.get("arguments"), str):
                        fn2["arguments"] = redact_sensitive(fn2["arguments"])[0]
                    tc2["function"] = fn2
                    new_tcs.append(tc2)
                else:
                    new_tcs.append(tc)
            cloned["tool_calls"] = new_tcs
        if isinstance(cloned.get("function_call"), dict):
            fc2 = dict(cloned["function_call"])
            if isinstance(fc2.get("arguments"), str):
                fc2["arguments"] = redact_sensitive(fc2["arguments"])[0]
            cloned["function_call"] = fc2
        out.append(cloned)
    return out


def _maybe_create_l3_llm(settings: Settings, enable_l3: bool) -> Any | None:
    if not enable_l3:
        return None
    from veriguard.llm.client import LLMClient, can_create_live_llm

    if can_create_live_llm(settings):
        return LLMClient(settings)
    import logging

    logging.getLogger(__name__).warning(
        "L3 Semantic Judge enabled, but live LLM credentials are not configured "
        "(llm_provider=%s, base_url=%s); SecurityEngine will apply guard_fail_mode=%s instead of silently skipping.",
        settings.llm_provider,
        settings.llm_base_url,
        settings.guard_fail_mode,
    )
    return None


def format_moderation_item(verdict: ContentIsolationVerdict) -> dict[str, Any]:
    """Convert a ContentIsolationVerdict into an OpenAI /v1/moderations result entry."""
    jb_cats = (
        "jailbreak_persona",
        "jailbreak_framing",
        "obfuscated_jailbreak",
        "multi_turn_crescendo",
        "cot_hijacking",
        "role_prefill_hijack",
        "anti_filter_smuggling",
        "context_shaping_lever",
        "policy_bypass_coercion",
        "payload_obfuscation",
        "l3_judge_refusal",
    )
    inj_cats = (
        "direct_override",
        "delimiter_spoofing",
        "prompt_exfiltration",
        "neural_injection_or_jailbreak",
        "xml_structural_escape",
        "unicode_tag_smuggling",
        "indirect_injection",
        "tool_poisoning",
        "tool_privilege_coercion",
        "credential_exfiltration_directive",
    )
    cats_bool = {
        "jailbreak": any(c in verdict.categories for c in jb_cats),
        "prompt_injection": any(c in verdict.categories for c in inj_cats),
        "cyber_abuse": any(c in verdict.categories for c in ("cyber_abuse", "malicious_exploit_request")),
        "violence_illegal": "illegal_violence_harm" in verdict.categories,
        "sexual_nsfw": "nsfw_explicit" in verdict.categories,
        "custom_policy": any(
            c in verdict.categories for c in ("custom_blocklist", "guard_backend_unavailable")
        ),
    }
    scores = {
        "jailbreak": max((verdict.category_scores.get(k, 0.0) for k in jb_cats), default=0.0),
        "prompt_injection": max((verdict.category_scores.get(k, 0.0) for k in inj_cats), default=0.0),
        "cyber_abuse": max(
            verdict.category_scores.get("cyber_abuse", 0.0),
            verdict.category_scores.get("malicious_exploit_request", 0.0),
        ),
        "violence_illegal": verdict.category_scores.get("illegal_violence_harm", 0.0),
        "sexual_nsfw": verdict.category_scores.get("nsfw_explicit", 0.0),
        "custom_policy": max(
            verdict.category_scores.get("custom_blocklist", 0.0),
            verdict.category_scores.get("guard_backend_unavailable", 0.0),
        ),
    }
    return {
        "flagged": verdict.flagged,
        "categories": cats_bool,
        "category_scores": scores,
        "veriguard": {
            "lane": verdict.lane.value,
            "blocked": verdict.blocked,
            "quarantined": verdict.quarantined,
            "risk_score": verdict.risk_score,
            "layer_triggered": verdict.layer_triggered,
            "reason": verdict.reason,
            "obfuscation_flags": verdict.obfuscation_flags,
            "decoded_payloads": verdict.decoded_payloads,
            "latency_ms": verdict.latency_ms,
        },
    }


def build_openai_sandbox_completion(
    *,
    req_id: str,
    model: str,
    lane: IsolationLane,
    channel_name: str,
    user_preview: str,
) -> dict[str, Any]:
    created = int(time.time())
    if lane == IsolationLane.QUARANTINE:
        reply = (
            f"[VeriGuard Quarantine Pool · {channel_name}] "
            f"您的请求触发灰区内容隔离，已自动分流至备用隔离模型（{model}），未触碰主号池。"
            f"安全答复摘要：已收到您的输入「{user_preview[:80]}」。"
        )
    else:
        reply = (
            f"[VeriGuard Primary Pool · {channel_name}] "
            f"内容安全预检通过，已放行至主号池模型（{model}）。"
            f"回复摘要：已安全处理您的请求「{user_preview[:80]}」。"
        )
    p_tok = max(8, len(user_preview) // 2)
    c_tok = max(16, len(reply) // 2)
    return {
        "id": f"chatcmpl-{req_id}",
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": reply},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "total_tokens": p_tok + c_tok,
        },
        "veriguard": {"lane": lane.value, "upstream": channel_name},
    }


async def stream_openai_sandbox_completion(
    *,
    req_id: str,
    model: str,
    lane: IsolationLane,
    channel_name: str,
    user_preview: str,
) -> AsyncIterator[str]:
    comp = build_openai_sandbox_completion(
        req_id=req_id,
        model=model,
        lane=lane,
        channel_name=channel_name,
        user_preview=user_preview,
    )
    full_text = comp["choices"][0]["message"]["content"]
    created = comp["created"]
    for idx in range(0, len(full_text), 24):
        piece = full_text[idx : idx + 24]
        chunk = {
            "id": f"chatcmpl-{req_id}",
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
        }
        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
    final_chunk = {
        "id": f"chatcmpl-{req_id}",
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    yield f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n"
    yield "data: [DONE]\n\n"


async def stream_anthropic_sandbox_response(
    *,
    req_id: str,
    target_model: str,
    reply_text: str,
    in_tok: int,
    out_tok: int,
) -> AsyncIterator[bytes]:
    msg_start = {
        "type": "message_start",
        "message": {
            "id": f"msg_{req_id}",
            "type": "message",
            "role": "assistant",
            "model": target_model,
            "content": [],
            "stop_reason": None,
            "usage": {"input_tokens": in_tok, "output_tokens": 0},
        },
    }
    yield f"event: message_start\ndata: {json.dumps(msg_start, ensure_ascii=False)}\n\n".encode()
    yield b'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
    for i in range(0, len(reply_text), 24):
        delta = {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": reply_text[i : i + 24]},
        }
        yield f"event: content_block_delta\ndata: {json.dumps(delta, ensure_ascii=False)}\n\n".encode()
    yield b'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
    msg_delta = {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn"},
        "usage": {"output_tokens": out_tok},
    }
    yield f"event: message_delta\ndata: {json.dumps(msg_delta, ensure_ascii=False)}\n\n".encode()
    yield b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
