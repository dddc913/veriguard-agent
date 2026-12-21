"""OpenAI-compatible LLM & Embedding clients with deterministic offline test mode."""

from __future__ import annotations

import hashlib
import os
import re
import threading
import time
from collections.abc import Iterable
from typing import Any

import numpy as np
from openai import OpenAI
from pydantic import BaseModel

from veriguard.config import Settings, get_settings


def can_create_live_llm(settings: Settings) -> bool:
    """Return True when `settings` can connect to a real OpenAI-compatible or keyless intranet LLM."""
    from veriguard.security.ssrf import is_keyless_local_base_url, is_placeholder_api_key

    if settings.llm_provider != "openai_compatible":
        return False
    if not is_placeholder_api_key(settings.llm_api_key):
        return True
    return is_keyless_local_base_url(settings.llm_base_url)


CLAUSE_ID_RE = re.compile(r"\[((?=[^\]\s]*\d)[A-Z][A-Z0-9]{1,15}(?:-[A-Z0-9]{1,12}){1,3})\]")
_FASTEMBED_CACHE: dict[str, Any] = {}
_FASTEMBED_LOCK = threading.Lock()


class LLMResponse(BaseModel):
    content: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    finish_reason: str = ""
    refusal: str = ""


def extract_clause_ids(text: str) -> list[str]:
    """Extract unique clause IDs like GENAI-01, LLMSEC-03 in order of appearance."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in CLAUSE_ID_RE.findall(text):
        if match not in seen:
            seen.add(match)
            ordered.append(match)
    return ordered


def _tokenize_for_hash(text: str) -> list[str]:
    """Mixed Chinese character n-gram + English/code word tokenizer for offline embedding."""
    text_lower = text.lower()
    words = re.findall(r"[a-z0-9_\-]+", text_lower)
    cjk_runs = re.findall(r"[\u4e00-\u9fff]+", text_lower)
    ngrams: list[str] = []
    for run in cjk_runs:
        if len(run) == 1:
            ngrams.append(run)
        else:
            for n in (2, 3):
                for i in range(max(0, len(run) - n + 1)):
                    ngrams.append(run[i : i + n])
    return words + ngrams


class Embedder:
    """Supports real neural BGE (FastEmbed ONNX / OpenAI-compatible API) or zero-dep offline hash vectors."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._client: OpenAI | None = None
        self._fastembed: Any = None

        if self.settings.embedding_provider == "openai_compatible":
            from veriguard.security.ssrf import is_keyless_local_base_url, is_placeholder_api_key

            raw_key = self.settings.embedding_api_key
            if is_placeholder_api_key(raw_key):
                raw_key = self.settings.llm_api_key
            if is_placeholder_api_key(raw_key):
                if is_keyless_local_base_url(self.settings.embedding_base_url):
                    api_key = "EMPTY"
                else:
                    raise ValueError(
                        "EMBEDDING_PROVIDER=openai_compatible requires EMBEDDING_API_KEY in .env "
                        "(or a private/local intranet EMBEDDING_BASE_URL such as Ollama/vLLM)"
                    )
            else:
                api_key = raw_key
            self._client = OpenAI(
                api_key=api_key,
                base_url=self.settings.embedding_base_url,
                timeout=self.settings.llm_timeout_seconds,
                max_retries=self.settings.llm_max_retries,
            )
        elif self.settings.embedding_provider == "fastembed":
            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            if self.settings.hf_endpoint and not os.environ.get("HF_ENDPOINT"):
                os.environ["HF_ENDPOINT"] = self.settings.hf_endpoint
            model_name = self.settings.embedding_model
            with _FASTEMBED_LOCK:
                if model_name not in _FASTEMBED_CACHE:
                    from fastembed import TextEmbedding

                    _FASTEMBED_CACHE[model_name] = TextEmbedding(model_name=model_name)
                self._fastembed = _FASTEMBED_CACHE[model_name]

    def embed_texts(self, texts: Iterable[str]) -> np.ndarray:
        text_list = list(texts)
        if not text_list:
            return np.zeros((0, self.settings.local_embedding_dim), dtype=np.float32)

        if self.settings.embedding_provider == "fastembed" and self._fastembed is not None:
            vecs = list(self._fastembed.embed(text_list))
            arr = np.asarray(vecs, dtype=np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            return np.divide(arr, np.where(norms == 0, 1.0, norms))

        if self.settings.embedding_provider == "openai_compatible" and self._client is not None:
            vectors: list[list[float]] = []
            batch_size = 32
            for start in range(0, len(text_list), batch_size):
                batch = text_list[start : start + batch_size]
                resp = self._client.embeddings.create(
                    model=self.settings.embedding_model,
                    input=batch,
                )
                vectors.extend([item.embedding for item in resp.data])
            arr = np.asarray(vectors, dtype=np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            return np.divide(arr, np.where(norms == 0, 1.0, norms))

        return self._embed_local_hash(text_list)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])[0]

    def _embed_local_hash(self, texts: list[str]) -> np.ndarray:
        dim = self.settings.local_embedding_dim
        mat = np.zeros((len(texts), dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            for tok in _tokenize_for_hash(text):
                digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
                h = int.from_bytes(digest[:4], "little")
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                mat[row_idx, h % dim] += sign
            norm = float(np.linalg.norm(mat[row_idx]))
            if norm > 0:
                mat[row_idx] /= norm
        return mat


class LLMClient:
    """Unified chat completion wrapper supporting small/strong model routing and offline mock."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._client: OpenAI | None = None
        if self.settings.llm_provider == "openai_compatible":
            from veriguard.security.ssrf import is_keyless_local_base_url, is_placeholder_api_key

            if is_placeholder_api_key(self.settings.llm_api_key):
                if is_keyless_local_base_url(self.settings.llm_base_url):
                    resolved_key = "EMPTY"
                else:
                    raise ValueError(
                        "LLM_PROVIDER=openai_compatible requires LLM_API_KEY in .env "
                        "(or a private/local intranet LLM_BASE_URL such as Ollama/vLLM)"
                    )
            else:
                resolved_key = self.settings.llm_api_key
            self._client = OpenAI(
                api_key=resolved_key,
                base_url=self.settings.llm_base_url,
                timeout=self.settings.llm_timeout_seconds,
                max_retries=self.settings.llm_max_retries,
            )

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        tier: str = "small",
        temperature: float = 0.1,
        json_mode: bool = False,
    ) -> LLMResponse:
        model_name = (
            self.settings.strong_model if tier == "strong" else self.settings.small_model
        )
        t0 = time.perf_counter()

        if self.settings.llm_provider == "openai_compatible" and self._client is not None:
            kwargs: dict = {
                "model": model_name,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": temperature,
            }
            if json_mode and "reasoner" not in model_name.lower():
                kwargs["response_format"] = {"type": "json_object"}
            resp = self._client.chat.completions.create(**kwargs)
            elapsed = (time.perf_counter() - t0) * 1000.0
            usage = resp.usage
            choice = resp.choices[0]
            msg_obj = choice.message
            return LLMResponse(
                content=(msg_obj.content or "").strip(),
                model=model_name,
                prompt_tokens=usage.prompt_tokens if usage else 0,
                completion_tokens=usage.completion_tokens if usage else 0,
                latency_ms=round(elapsed, 2),
                finish_reason=str(getattr(choice, "finish_reason", "") or ""),
                refusal=str(getattr(msg_obj, "refusal", "") or "").strip(),
            )

        # Deterministic offline mock for zero-cost CI / local smoke tests
        content = (
            self._mock_generate_json(user_prompt)
            if json_mode
            else self._mock_generate(user_prompt)
        )
        elapsed = (time.perf_counter() - t0) * 1000.0
        prompt_tokens = max(1, (len(system_prompt) + len(user_prompt)) // 2)
        completion_tokens = max(1, len(content) // 2)
        return LLMResponse(
            content=content,
            model=f"offline-mock:{tier}",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=round(elapsed, 2),
        )

    @staticmethod
    def _mock_generate_json(user_prompt: str) -> str:
        import json

        clauses = extract_clause_ids(user_prompt)
        ctx_marker = "<UNTRUSTED_CONTEXT>"
        if ctx_marker in user_prompt:
            ctx = user_prompt.split(ctx_marker, 1)[1].split("</UNTRUSTED_CONTEXT>", 1)[0]
        else:
            ctx = user_prompt
        lines = [ln.strip() for ln in ctx.splitlines() if ln.strip() and not ln.startswith("---")]
        snippet = " ".join(lines[:4])[:320]
        selected = clauses[:3]
        cite_str = "、".join(f"[{c}]" for c in selected)
        payload = {
            "answer": f"依据 {cite_str}，审查要点如下：{snippet}",
            "risk_level": "HIGH" if ("方案审查" in user_prompt or "违规" in user_prompt) else "LOW",
            "cited_clauses": selected,
            "remediation": ["严格落实对应条款要求并完善技术门控校验"] if selected else [],
            "refused": False,
        }
        return json.dumps(payload, ensure_ascii=False)

    @staticmethod
    def _mock_generate(user_prompt: str) -> str:
        """Synthesizes an extractive naive answer from prompt context (no refusal guard in V0)."""
        clauses = extract_clause_ids(user_prompt)
        ctx_marker = "参考文档片段："
        context_block = (
            user_prompt.split(ctx_marker, 1)[1] if ctx_marker in user_prompt else user_prompt
        )
        lines = [ln.strip() for ln in context_block.splitlines() if ln.strip() and not ln.startswith("---")]
        snippet = " ".join(lines[:3])[:260]
        cite_str = "、".join(f"[{c}]" for c in clauses[:2]) if clauses else "[UNVERIFIED-00]"
        return f"根据检索到的相关规范 {cite_str}，要点如下：{snippet}"
