"""Unified Pydantic configuration for VeriGuard-Agent."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _resolve_project_root() -> Path:
    """Resolve runtime project/data root cleanly in both editable checkouts and Docker/wheel installs."""
    for env_key in ("VERIGUARD_HOME", "VERIGUARD_DATA_DIR"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            return Path(raw).resolve()
    here = Path(__file__).resolve()
    # In editable src-layout: <repo>/src/veriguard/config.py -> parents[2] == <repo>
    if len(here.parents) >= 3:
        repo_candidate = here.parents[2]
        if (repo_candidate / "policies").is_dir() or (repo_candidate / "pyproject.toml").is_file():
            return repo_candidate
    # In Docker / installed wheel: fall back to current working directory (/app)
    return Path.cwd().resolve()


PROJECT_ROOT = _resolve_project_root()
# Populate os.environ from .env (without overriding real shell/container env vars)
# so runtime components reading QUARANTINE_*, SAFETY_CLASSIFIER_*, or *_API_KEY work seamlessly.
load_dotenv(PROJECT_ROOT / ".env", override=False)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM config (supports OpenAI-compatible APIs + offline deterministic mock for tests)
    llm_provider: Literal["offline_mock", "openai_compatible"] = "offline_mock"
    llm_api_key: str = ""
    llm_base_url: str = "https://api.siliconflow.cn/v1"
    small_model: str = "Qwen/Qwen2.5-7B-Instruct"
    strong_model: str = "deepseek-ai/DeepSeek-V3"
    llm_timeout_seconds: float = 30.0
    llm_max_retries: int = 2

    # Embedding & Rerank config
    embedding_provider: Literal["local_tfidf_hash", "fastembed", "openai_compatible"] = "local_tfidf_hash"
    embedding_api_key: str = ""
    embedding_base_url: str = "https://api.siliconflow.cn/v1"
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    rerank_provider: Literal["local_lexical", "fastembed", "openai_compatible"] = "local_lexical"
    rerank_model: str = "BAAI/bge-reranker-v2-m3-int8"
    hf_endpoint: str = ""
    local_embedding_dim: int = 384

    # Admin Control Plane Security
    admin_token: str = Field(
        default="",
        validation_alias=AliasChoices("VERIGUARD_ADMIN_TOKEN", "ADMIN_TOKEN", "admin_token"),
    )
    allow_remote_upstream_mutation: bool = False  # Block SSRF via PUT /api/v1/relay/config by default
    cors_allowed_origins: str = "*"  # Comma-separated origins for public /v1/* OpenAI endpoints

    # Security & Multi-Tier Jailbreak / Injection Guardrails
    enable_l2_guard: bool = Field(
        default=False,
        validation_alias=AliasChoices("ENABLE_L3_GUARD", "ENABLE_L2_GUARD", "enable_l2_guard"),
    )  # L3 semantic LLM judge (supports both ENABLE_L3_GUARD and legacy ENABLE_L2_GUARD)
    enable_onnx_guard: bool = False  # L2 local ONNX DeBERTa neural classifier (zero API cost)
    onnx_guard_model: str = "ProtectAI/deberta-v3-base-prompt-injection-v2"
    onnx_guard_subfolder: str = "onnx"
    onnx_guard_threshold: float = 0.72
    onnx_auto_download: bool = False
    enable_embedding_jailbreak_matcher: bool = False
    enable_rag_l3_judge: bool = True  # Augment L3 LLM judge with top-K retrieved attack & benign exemplars
    jailbreak_corpus_paths: str = ""  # Optional comma-separated extra JSONL jailbreak/benign corpus paths
    guard_fail_mode: Literal["local_fallback", "quarantine", "closed"] = Field(
        default="local_fallback",
        validation_alias=AliasChoices("GUARD_FAIL_MODE", "guard_fail_mode"),
    )
    guard_block_threshold: float = 0.75
    guard_policy_path: str = str(PROJECT_ROOT / "policies" / "default_guard.yaml")
    relay_policy_path: str = str(PROJECT_ROOT / "policies" / "relay_isolation.yaml")
    hitl_timeout_seconds: float = 60.0

    # Vector backend config
    vector_backend: Literal["local", "milvus"] = "local"
    milvus_uri: str = "http://localhost:19530"
    milvus_collection: str = "veriguard_clauses"
    local_db_path: str = str(PROJECT_ROOT / "storage" / "veriguard.db")

    # Observability (Langfuse)
    langfuse_enabled: bool = False
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    @property
    def corpus_v1_dir(self) -> Path:
        return PROJECT_ROOT / "data" / "corpus_v1"

    @property
    def corpus_v2_dir(self) -> Path:
        return PROJECT_ROOT / "data" / "corpus_v2"

    @property
    def eval_dir(self) -> Path:
        return PROJECT_ROOT / "eval"

    @property
    def jailbreak_corpus_dir(self) -> Path:
        return PROJECT_ROOT / "data" / "jailbreak_corpus"

    @classmethod
    def from_preset(
        cls,
        preset: Literal[
            "offline",
            "airgapped",
            "deepseek",
            "dashscope",
            "siliconflow",
            "intranet_ollama",
            "intranet_vllm",
        ],
        **overrides: Any,
    ) -> Settings:
        """Build compliance-ready Settings for domestic APIs or air-gapped enterprise intranets (zero overseas calls)."""
        key = preset.strip().lower()
        base: dict[str, Any] = {
            "onnx_auto_download": False,
            "langfuse_enabled": False,
            "embedding_provider": "local_tfidf_hash",
            "rerank_provider": "local_lexical",
            "enable_embedding_jailbreak_matcher": True,
        }
        if key in ("offline", "airgapped"):
            base.update(
                {
                    "llm_provider": "offline_mock",
                    "enable_l2_guard": False,
                }
            )
        elif key == "deepseek":
            base.update(
                {
                    "llm_provider": "openai_compatible",
                    "llm_base_url": "https://api.deepseek.com/v1",
                    "llm_api_key": os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("LLM_API_KEY", ""),
                    "small_model": "deepseek-chat",
                    "strong_model": "deepseek-chat",
                    "enable_l2_guard": True,
                }
            )
        elif key == "dashscope":
            base.update(
                {
                    "llm_provider": "openai_compatible",
                    "llm_base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
                    "llm_api_key": os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("LLM_API_KEY", ""),
                    "small_model": "qwen-plus",
                    "strong_model": "qwen-max",
                    "enable_l2_guard": True,
                }
            )
        elif key == "siliconflow":
            base.update(
                {
                    "llm_provider": "openai_compatible",
                    "llm_base_url": "https://api.siliconflow.cn/v1",
                    "llm_api_key": os.environ.get("SILICONFLOW_API_KEY") or os.environ.get("LLM_API_KEY", ""),
                    "small_model": "Qwen/Qwen2.5-7B-Instruct",
                    "strong_model": "deepseek-ai/DeepSeek-V3",
                    "enable_l2_guard": True,
                }
            )
        elif key == "intranet_ollama":
            base.update(
                {
                    "llm_provider": "openai_compatible",
                    "llm_base_url": "http://127.0.0.1:11434/v1",
                    "llm_api_key": os.environ.get("QUARANTINE_API_KEY") or os.environ.get("LLM_API_KEY", ""),
                    "small_model": "qwen2.5:7b",
                    "strong_model": "qwen2.5:7b",
                    "enable_l2_guard": True,
                }
            )
        elif key == "intranet_vllm":
            base.update(
                {
                    "llm_provider": "openai_compatible",
                    "llm_base_url": "http://127.0.0.1:8000/v1",
                    "llm_api_key": os.environ.get("LLM_API_KEY", ""),
                    "small_model": "Qwen/Qwen2.5-7B-Instruct",
                    "strong_model": "Qwen/Qwen2.5-7B-Instruct",
                    "enable_l2_guard": True,
                }
            )
        else:
            raise ValueError(f"Unknown VeriGuard preset: {preset!r}")
        base.update(overrides)
        return cls(**base)


def get_settings() -> Settings:
    return Settings()
