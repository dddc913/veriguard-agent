"""Upstream HTTP/SSE forwarding, disconnect-safe metering & egress DLP for OpenAI and Anthropic."""

from __future__ import annotations

import asyncio
import codecs
import json
import logging
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
from fastapi.responses import JSONResponse, StreamingResponse

from veriguard.gateway.key_store import RelayKeyStore
from veriguard.gateway.protocol import _anthropic_error, _openai_error, _StreamingDlpRedactor
from veriguard.security.content_policy import ContentIsolationVerdict, UpstreamChannelConfig
from veriguard.security.rules import redact_sensitive

logger = logging.getLogger(__name__)
MAX_SSE_LINE_BUFFER = 65536


def _try_parse_json_dict(raw: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


async def _shielded_stream_cleanup(
    bg_tasks: set[asyncio.Task[Any]],
    up_resp: httpx.Response,
    finalize_sync: Callable[[], None],
) -> None:
    """Close upstream response and commit billing/audit safely even when client cancels mid-stream."""

    async def _cleanup() -> None:
        try:
            await up_resp.aclose()
        except Exception as exc:
            logger.debug("Upstream stream close error during cleanup: %s", exc)
        await asyncio.to_thread(finalize_sync)

    task = asyncio.create_task(_cleanup())
    bg_tasks.add(task)
    task.add_done_callback(bg_tasks.discard)
    await asyncio.shield(task)


async def forward_openai_streaming(
    *,
    client: httpx.AsyncClient,
    key_store: RelayKeyStore,
    bg_tasks: set[asyncio.Task[Any]],
    log_fn: Callable[..., None],
    req_id: str,
    key_id: str,
    key_label: str,
    requested_model: str,
    channel: UpstreamChannelConfig,
    upstream_url: str,
    up_headers: dict[str, str],
    forward_payload: dict[str, Any],
    verdict: ContentIsolationVerdict,
    est_prompt_tok: int,
    resp_headers: dict[str, str],
    t0: float,
    redact_stream: bool,
    routed_lane_override: str | None = None,
) -> JSONResponse | StreamingResponse:
    req_timeout = httpx.Timeout(channel.timeout_seconds, connect=10.0)
    stream_payload = dict(forward_payload)
    injected_stream_opts = False
    if channel.supports_stream_options and "stream_options" not in stream_payload:
        stream_payload["stream_options"] = {"include_usage": True}
        injected_stream_opts = True

    async def _open_stream(body: dict[str, Any]) -> httpx.Response:
        req_obj = client.build_request(
            "POST", upstream_url, json=body, headers=up_headers, timeout=req_timeout
        )
        return await client.send(req_obj, stream=True)

    try:
        up_resp = await _open_stream(stream_payload)
        if up_resp.status_code in (400, 422) and injected_stream_opts:
            try:
                err_probe = (await up_resp.aread()).decode("utf-8", errors="ignore")
            finally:
                await up_resp.aclose()
            if "stream_options" in err_probe.lower():
                stream_payload.pop("stream_options", None)
                up_resp = await _open_stream(stream_payload)
            else:
                await asyncio.to_thread(key_store.consume_tokens, key_id, -est_prompt_tok)
                parsed_err = _try_parse_json_dict(err_probe)
                if parsed_err is not None:
                    return JSONResponse(status_code=up_resp.status_code, content=parsed_err, headers=resp_headers)
                return _openai_error(
                    up_resp.status_code,
                    f"Upstream channel '{channel.name}' returned HTTP {up_resp.status_code}.",
                    err_type="upstream_error",
                    code="upstream_http_error",
                    headers=resp_headers,
                )
    except Exception as exc:
        await asyncio.to_thread(key_store.consume_tokens, key_id, -est_prompt_tok)
        logger.warning("Upstream stream connect error (%s): %s", channel.name, exc)
        return _openai_error(
            502,
            f"Upstream channel '{channel.name}' unavailable.",
            err_type="upstream_error",
            code="upstream_unavailable",
            headers=resp_headers,
        )

    if up_resp.status_code >= 400:
        err_headers = dict(resp_headers)
        if "retry-after" in up_resp.headers:
            err_headers["Retry-After"] = up_resp.headers["retry-after"]
        try:
            err_body = await up_resp.aread()
        except Exception as exc:
            logger.warning("Failed reading upstream stream error body (%s): %s", channel.name, exc)
            err_body = b""
        finally:
            await up_resp.aclose()
            await asyncio.to_thread(key_store.consume_tokens, key_id, -est_prompt_tok)
        parsed_err = _try_parse_json_dict(err_body.decode("utf-8", errors="ignore"))
        if parsed_err is not None:
            return JSONResponse(status_code=up_resp.status_code, content=parsed_err, headers=err_headers)
        return _openai_error(
            up_resp.status_code,
            f"Upstream channel '{channel.name}' returned HTTP {up_resp.status_code}.",
            err_type="upstream_error",
            code="upstream_http_error",
            headers=err_headers,
        )

    async def _stream_and_meter() -> AsyncIterator[bytes]:
        streamed_text_chars = 0
        reported_usage: dict[str, int] | None = None
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        buf = ""
        # Per-(choice_idx, field_key) redactors so choices[], content, reasoning_content, refusal & tool_calls never collide
        redactors: dict[tuple[int, str], _StreamingDlpRedactor] = {}
        last_chunk_meta: dict[str, Any] = {
            "id": f"chatcmpl-{req_id}",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": requested_model,
        }

        def _get_redactor(ch_idx: int, slot: str) -> _StreamingDlpRedactor:
            key = (ch_idx, slot)
            if key not in redactors:
                redactors[key] = _StreamingDlpRedactor()
            return redactors[key]

        def _flush_all_redactors() -> list[bytes]:
            flushed_chunks: list[bytes] = []
            for (ch_idx, slot), red in list(redactors.items()):
                rem = red.flush()
                if not rem:
                    continue
                delta_obj: dict[str, Any]
                if slot.startswith("tc:"):
                    tc_idx = int(slot.split(":", 1)[1])
                    delta_obj = {"tool_calls": [{"index": tc_idx, "function": {"arguments": rem}}]}
                else:
                    delta_obj = {slot: rem}
                flush_obj = {
                    **last_chunk_meta,
                    "choices": [{"index": ch_idx, "delta": delta_obj, "finish_reason": None}],
                }
                flushed_chunks.append(f"data: {json.dumps(flush_obj, ensure_ascii=False)}\n\n".encode())
            return flushed_chunks

        def _process_openai_sse_line(line: str) -> list[bytes]:
            nonlocal streamed_text_chars, reported_usage
            line = line.rstrip("\r")
            s = line.strip()
            if not s:
                return []
            if not s.startswith("data:"):
                return [(line + "\n").encode("utf-8")] if redact_stream else []
            data_str = s[5:].lstrip()
            if data_str == "[DONE]":
                if not redact_stream:
                    return []
                out_chunks = _flush_all_redactors()
                out_chunks.append(b"data: [DONE]\n\n")
                return out_chunks
            obj = _try_parse_json_dict(data_str)
            if obj is None:
                return [(line + "\n\n").encode("utf-8")] if redact_stream else []
            for k in ("id", "object", "created", "model"):
                if k in obj:
                    last_chunk_meta[k] = obj[k]
            if isinstance(obj.get("usage"), dict):
                reported_usage = obj["usage"]
            choices = obj.get("choices")
            if isinstance(choices, list):
                for list_pos, ch in enumerate(choices):
                    if not isinstance(ch, dict) or not isinstance(ch.get("delta"), dict):
                        continue
                    ch_idx = int(ch.get("index", list_pos))
                    delta = ch["delta"]
                    for fld in ("content", "reasoning_content", "refusal"):
                        val = delta.get(fld)
                        if isinstance(val, str) and val:
                            streamed_text_chars += len(val)
                            if redact_stream:
                                delta[fld] = _get_redactor(ch_idx, fld).feed(val)
                    if isinstance(delta.get("tool_calls"), list):
                        for tc_pos, tc in enumerate(delta["tool_calls"]):
                            if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
                                fn_args = tc["function"].get("arguments")
                                if isinstance(fn_args, str) and fn_args:
                                    streamed_text_chars += len(fn_args)
                                    if redact_stream:
                                        tc_idx = int(tc.get("index", tc_pos))
                                        tc["function"]["arguments"] = _get_redactor(ch_idx, f"tc:{tc_idx}").feed(fn_args)
                    if redact_stream and ch.get("finish_reason") is not None:
                        for fld in ("content", "reasoning_content", "refusal"):
                            if (ch_idx, fld) in redactors:
                                tail_txt = redactors[(ch_idx, fld)].flush()
                                if tail_txt:
                                    delta[fld] = (delta.get(fld) or "") + tail_txt
                        for (r_ch, r_slot), red in list(redactors.items()):
                            if r_ch == ch_idx and r_slot.startswith("tc:"):
                                tail_args = red.flush()
                                if tail_args:
                                    tc_idx = int(r_slot.split(":", 1)[1])
                                    delta.setdefault("tool_calls", []).append(
                                        {"index": tc_idx, "function": {"arguments": tail_args}}
                                    )
            if redact_stream:
                return [f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode()]
            return []

        try:
            async for chunk in up_resp.aiter_bytes():
                buf += decoder.decode(chunk)
                # Always drain complete \n-terminated lines BEFORE capping incomplete line remainder!
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    for emitted in _process_openai_sse_line(line):
                        yield emitted
                if not redact_stream:
                    if len(buf) > MAX_SSE_LINE_BUFFER:
                        buf = buf[-MAX_SSE_LINE_BUFFER:]
                    yield chunk
                elif len(buf) > MAX_SSE_LINE_BUFFER * 4:
                    # Extreme pathological unterminated single line: flush redacted prefix safely
                    buf = buf[-MAX_SSE_LINE_BUFFER:]

            buf += decoder.decode(b"", final=True)
            if buf.strip():
                for emitted in _process_openai_sse_line(buf):
                    yield emitted
            if redact_stream:
                for emitted in _flush_all_redactors():
                    yield emitted
        finally:
            if reported_usage:
                p_t = int(reported_usage.get("prompt_tokens") or est_prompt_tok)
                c_t = int(reported_usage.get("completion_tokens") or 0)
            else:
                p_t = est_prompt_tok
                c_t = max(1, streamed_text_chars // 3)

            def _finalize_sync() -> None:
                try:
                    key_store.consume_tokens(key_id, (p_t + c_t) - est_prompt_tok)
                    log_fn(
                        req_id=req_id,
                        key_id=key_id,
                        key_label=key_label,
                        model=requested_model,
                        lane=verdict.lane,
                        upstream=channel.name,
                        verdict=verdict,
                        prompt_tokens=p_t,
                        completion_tokens=c_t,
                        total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        routed_lane_override=routed_lane_override,
                    )
                except Exception as exc:
                    logger.warning("Streaming finalize metering/audit error: %s", exc)

            await _shielded_stream_cleanup(bg_tasks, up_resp, _finalize_sync)

    return StreamingResponse(_stream_and_meter(), media_type="text/event-stream", headers=resp_headers)


async def forward_openai_json(
    *,
    client: httpx.AsyncClient,
    key_store: RelayKeyStore,
    log_fn: Callable[..., None],
    req_id: str,
    key_id: str,
    key_label: str,
    requested_model: str,
    channel: UpstreamChannelConfig,
    upstream_url: str,
    up_headers: dict[str, str],
    forward_payload: dict[str, Any],
    verdict: ContentIsolationVerdict,
    est_prompt_tok: int,
    resp_headers: dict[str, str],
    t0: float,
    redact_egress: bool,
    routed_lane_override: str | None = None,
) -> JSONResponse:
    req_timeout = httpx.Timeout(channel.timeout_seconds, connect=10.0)
    try:
        up_resp = await client.post(
            upstream_url, json=forward_payload, headers=up_headers, timeout=req_timeout
        )
    except Exception as exc:
        await asyncio.to_thread(key_store.consume_tokens, key_id, -est_prompt_tok)
        logger.warning("Upstream request error (%s): %s", channel.name, exc)
        return _openai_error(
            502,
            f"Upstream channel '{channel.name}' unavailable.",
            err_type="upstream_error",
            code="upstream_unavailable",
            headers=resp_headers,
        )

    out_headers = dict(resp_headers)
    if "retry-after" in up_resp.headers:
        out_headers["Retry-After"] = up_resp.headers["retry-after"]

    try:
        data = up_resp.json()
        if not isinstance(data, dict):
            data = {"raw": data}
    except Exception:
        await asyncio.to_thread(key_store.consume_tokens, key_id, -est_prompt_tok)
        return _openai_error(
            up_resp.status_code if up_resp.status_code >= 400 else 502,
            f"Upstream channel '{channel.name}' returned non-JSON HTTP {up_resp.status_code}.",
            err_type="upstream_error",
            code="upstream_non_json",
            headers=out_headers,
        )

    if up_resp.status_code >= 400:
        await asyncio.to_thread(key_store.consume_tokens, key_id, -est_prompt_tok)
        await asyncio.to_thread(
            log_fn,
            req_id=req_id,
            key_id=key_id,
            key_label=key_label,
            model=requested_model,
            lane=verdict.lane,
            upstream=channel.name,
            verdict=verdict,
            prompt_tokens=0,
            completion_tokens=0,
            total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            routed_lane_override="upstream_error",
        )
        return JSONResponse(status_code=up_resp.status_code, content=data, headers=out_headers)

    if redact_egress and isinstance(data.get("choices"), list):
        for ch in data["choices"]:
            if isinstance(ch, dict) and isinstance(ch.get("message"), dict):
                msg_obj = ch["message"]
                for fld in ("content", "reasoning_content", "refusal"):
                    val = msg_obj.get(fld)
                    if isinstance(val, str) and val:
                        msg_obj[fld] = redact_sensitive(val)[0]
                if isinstance(msg_obj.get("tool_calls"), list):
                    for tc in msg_obj["tool_calls"]:
                        if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
                            fn_args = tc["function"].get("arguments")
                            if isinstance(fn_args, str) and fn_args:
                                tc["function"]["arguments"] = redact_sensitive(fn_args)[0]

    raw_usage = data.get("usage")
    usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
    p_tok = int(usage.get("prompt_tokens", est_prompt_tok))
    c_tok = int(usage.get("completion_tokens", 0))
    await asyncio.to_thread(key_store.consume_tokens, key_id, (p_tok + c_tok) - est_prompt_tok)
    await asyncio.to_thread(
        log_fn,
        req_id=req_id,
        key_id=key_id,
        key_label=key_label,
        model=requested_model,
        lane=verdict.lane,
        upstream=channel.name,
        verdict=verdict,
        prompt_tokens=p_tok,
        completion_tokens=c_tok,
        total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        routed_lane_override=routed_lane_override,
    )
    return JSONResponse(status_code=up_resp.status_code, content=data, headers=out_headers)


async def forward_anthropic_upstream(
    *,
    client: httpx.AsyncClient,
    key_store: RelayKeyStore,
    bg_tasks: set[asyncio.Task[Any]],
    log_fn: Callable[..., None],
    req_id: str,
    key_id: str,
    key_label: str,
    requested_model: str,
    channel: UpstreamChannelConfig,
    upstream_url: str,
    up_headers: dict[str, str],
    forward_payload: dict[str, Any],
    verdict: ContentIsolationVerdict,
    est_prompt_tok: int,
    resp_headers: dict[str, str],
    t0: float,
    is_stream: bool,
    redact_egress: bool,
    routed_lane_override: str | None = None,
) -> JSONResponse | StreamingResponse:
    req_timeout = httpx.Timeout(channel.timeout_seconds, connect=10.0)
    if is_stream:
        try:
            req_obj = client.build_request(
                "POST", upstream_url, json=forward_payload, headers=up_headers, timeout=req_timeout
            )
            up_resp = await client.send(req_obj, stream=True)
        except Exception as exc:
            await asyncio.to_thread(key_store.consume_tokens, key_id, -est_prompt_tok)
            logger.warning("Anthropic upstream stream error (%s): %s", channel.name, exc)
            return _anthropic_error(
                502, f"Upstream channel '{channel.name}' unavailable.", err_type="api_error", headers=resp_headers
            )
        if up_resp.status_code >= 400:
            err_headers = dict(resp_headers)
            if "retry-after" in up_resp.headers:
                err_headers["Retry-After"] = up_resp.headers["retry-after"]
            try:
                err_raw = await up_resp.aread()
            except Exception as exc:
                logger.warning("Failed reading Anthropic stream error body (%s): %s", channel.name, exc)
                err_raw = b""
            finally:
                await up_resp.aclose()
                await asyncio.to_thread(key_store.consume_tokens, key_id, -est_prompt_tok)
            parsed_err = _try_parse_json_dict(err_raw.decode("utf-8", errors="ignore"))
            if parsed_err is not None:
                return JSONResponse(status_code=up_resp.status_code, content=parsed_err, headers=err_headers)
            return _anthropic_error(
                up_resp.status_code,
                f"Upstream returned HTTP {up_resp.status_code}.",
                err_type="api_error",
                headers=err_headers,
            )

        async def _proxy_anthropic_sse() -> AsyncIterator[bytes]:
            streamed_chars = 0
            in_tok_reported: int | None = None
            out_tok_reported: int | None = None
            decoder = codecs.getincrementaldecoder("utf-8")("replace")
            buf = ""
            anth_redactors: dict[tuple[int, str], _StreamingDlpRedactor] = {}
            pending_event_lines: list[str] = []

            def _get_anth_redactor(blk_idx: int, delta_type: str) -> _StreamingDlpRedactor:
                key = (blk_idx, delta_type)
                if key not in anth_redactors:
                    anth_redactors[key] = _StreamingDlpRedactor()
                return anth_redactors[key]

            def _process_anth_line(line: str) -> list[bytes]:
                nonlocal streamed_chars, in_tok_reported, out_tok_reported
                line = line.rstrip("\r")
                s = line.strip()
                if not s:
                    return []
                if not s.startswith("data:"):
                    if redact_egress:
                        pending_event_lines.append(line)
                    return []
                data_str = s[5:].lstrip()
                header_prefix = "".join(f"{hdr}\n" for hdr in pending_event_lines)
                pending_event_lines.clear()
                obj = _try_parse_json_dict(data_str)
                if obj is None:
                    return [f"{header_prefix}{line}\n\n".encode()] if redact_egress else []

                ev_type = obj.get("type")
                if ev_type == "message_start" and isinstance(obj.get("message"), dict):
                    u = obj["message"].get("usage")
                    if isinstance(u, dict) and u.get("input_tokens") is not None:
                        in_tok_reported = int(u["input_tokens"])
                elif ev_type == "message_delta" and isinstance(obj.get("usage"), dict):
                    if obj["usage"].get("output_tokens") is not None:
                        out_tok_reported = int(obj["usage"]["output_tokens"])
                elif ev_type == "content_block_delta" and isinstance(obj.get("delta"), dict):
                    blk_idx = int(obj.get("index", 0))
                    delta = obj["delta"]
                    d_type = str(delta.get("type") or "")
                    field_map = {
                        "text_delta": "text",
                        "thinking_delta": "thinking",
                        "input_json_delta": "partial_json",
                    }
                    fld = field_map.get(d_type)
                    if fld and isinstance(delta.get(fld), str) and delta[fld]:
                        streamed_chars += len(delta[fld])
                        if redact_egress:
                            delta[fld] = _get_anth_redactor(blk_idx, d_type).feed(delta[fld])
                elif redact_egress and ev_type == "content_block_stop":
                    blk_idx = int(obj.get("index", 0))
                    out_items: list[bytes] = []
                    field_map = {
                        "text_delta": "text",
                        "thinking_delta": "thinking",
                        "input_json_delta": "partial_json",
                    }
                    for d_type, fld in field_map.items():
                        red = anth_redactors.pop((blk_idx, d_type), None)
                        if red is not None:
                            rem = red.flush()
                            if rem:
                                flush_ev = {
                                    "type": "content_block_delta",
                                    "index": blk_idx,
                                    "delta": {"type": d_type, fld: rem},
                                }
                                out_items.append(
                                    f"event: content_block_delta\ndata: {json.dumps(flush_ev, ensure_ascii=False)}\n\n".encode()
                                )
                    stop_hdr = header_prefix or "event: content_block_stop\n"
                    out_items.append(f"{stop_hdr}data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode())
                    return out_items

                if redact_egress:
                    return [f"{header_prefix}data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode()]
                return []

            try:
                async for chunk in up_resp.aiter_bytes():
                    buf += decoder.decode(chunk)
                    while "\n" in buf:
                        line, buf = buf.split("\n", 1)
                        for emitted in _process_anth_line(line):
                            yield emitted
                    if not redact_egress:
                        if len(buf) > MAX_SSE_LINE_BUFFER:
                            buf = buf[-MAX_SSE_LINE_BUFFER:]
                        yield chunk
                    elif len(buf) > MAX_SSE_LINE_BUFFER * 4:
                        buf = buf[-MAX_SSE_LINE_BUFFER:]
                buf += decoder.decode(b"", final=True)
                if buf.strip():
                    for emitted in _process_anth_line(buf):
                        yield emitted
                if redact_egress:
                    field_map = {
                        "text_delta": "text",
                        "thinking_delta": "thinking",
                        "input_json_delta": "partial_json",
                    }
                    for (blk_idx, d_type), red in list(anth_redactors.items()):
                        rem = red.flush()
                        fld = field_map.get(d_type)
                        if rem and fld:
                            flush_ev = {
                                "type": "content_block_delta",
                                "index": blk_idx,
                                "delta": {"type": d_type, fld: rem},
                            }
                            yield f"event: content_block_delta\ndata: {json.dumps(flush_ev, ensure_ascii=False)}\n\n".encode()
            finally:
                p_tok = in_tok_reported if in_tok_reported is not None else est_prompt_tok
                c_tok = out_tok_reported if out_tok_reported is not None else max(1, streamed_chars // 3)

                def _anth_finalize_sync() -> None:
                    try:
                        key_store.consume_tokens(key_id, (p_tok + c_tok) - est_prompt_tok)
                        log_fn(
                            req_id=req_id,
                            key_id=key_id,
                            key_label=key_label,
                            model=requested_model,
                            lane=verdict.lane,
                            upstream=channel.name,
                            verdict=verdict,
                            prompt_tokens=p_tok,
                            completion_tokens=c_tok,
                            total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                            routed_lane_override=routed_lane_override,
                            protocol="anthropic",
                        )
                    except Exception as exc:
                        logger.warning("Anthropic stream finalize error: %s", exc)

                await _shielded_stream_cleanup(bg_tasks, up_resp, _anth_finalize_sync)

        return StreamingResponse(_proxy_anthropic_sse(), media_type="text/event-stream", headers=resp_headers)

    try:
        up_resp = await client.post(
            upstream_url, json=forward_payload, headers=up_headers, timeout=req_timeout
        )
    except Exception as exc:
        await asyncio.to_thread(key_store.consume_tokens, key_id, -est_prompt_tok)
        logger.warning("Anthropic upstream error (%s): %s", channel.name, exc)
        return _anthropic_error(
            502, f"Upstream channel '{channel.name}' unavailable.", err_type="api_error", headers=resp_headers
        )

    out_headers = dict(resp_headers)
    if "retry-after" in up_resp.headers:
        out_headers["Retry-After"] = up_resp.headers["retry-after"]

    try:
        data = up_resp.json()
    except Exception:
        await asyncio.to_thread(key_store.consume_tokens, key_id, -est_prompt_tok)
        return _anthropic_error(
            up_resp.status_code if up_resp.status_code >= 400 else 502,
            f"Upstream '{channel.name}' returned non-JSON HTTP {up_resp.status_code}.",
            err_type="api_error",
            headers=out_headers,
        )
    if up_resp.status_code >= 400:
        await asyncio.to_thread(key_store.consume_tokens, key_id, -est_prompt_tok)
        await asyncio.to_thread(
            log_fn,
            req_id=req_id,
            key_id=key_id,
            key_label=key_label,
            model=requested_model,
            lane=verdict.lane,
            upstream=channel.name,
            verdict=verdict,
            prompt_tokens=0,
            completion_tokens=0,
            total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            routed_lane_override="upstream_error",
            protocol="anthropic",
        )
        return JSONResponse(status_code=up_resp.status_code, content=data, headers=out_headers)

    if redact_egress and isinstance(data, dict) and isinstance(data.get("content"), list):
        def _redact_obj(obj: Any) -> Any:
            if isinstance(obj, str):
                return redact_sensitive(obj)[0]
            if isinstance(obj, dict):
                return {k: _redact_obj(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_redact_obj(v) for v in obj]
            return obj

        for blk in data["content"]:
            if not isinstance(blk, dict):
                continue
            btype = blk.get("type")
            if btype == "text" and isinstance(blk.get("text"), str):
                blk["text"] = redact_sensitive(blk["text"])[0]
            elif btype == "thinking" and isinstance(blk.get("thinking"), str):
                blk["thinking"] = redact_sensitive(blk["thinking"])[0]
            elif btype == "tool_use" and blk.get("input") is not None:
                blk["input"] = _redact_obj(blk["input"])

    raw_usage_anth = data.get("usage") if isinstance(data, dict) else None
    usage_anth: dict[str, Any] = raw_usage_anth if isinstance(raw_usage_anth, dict) else {}
    in_tok = int(usage_anth.get("input_tokens", est_prompt_tok))
    out_tok = int(usage_anth.get("output_tokens", 0))
    await asyncio.to_thread(key_store.consume_tokens, key_id, (in_tok + out_tok) - est_prompt_tok)
    await asyncio.to_thread(
        log_fn,
        req_id=req_id,
        key_id=key_id,
        key_label=key_label,
        model=requested_model,
        lane=verdict.lane,
        upstream=channel.name,
        verdict=verdict,
        prompt_tokens=in_tok,
        completion_tokens=out_tok,
        total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        routed_lane_override=routed_lane_override,
        protocol="anthropic",
    )
    return JSONResponse(status_code=up_resp.status_code, content=data, headers=out_headers)
