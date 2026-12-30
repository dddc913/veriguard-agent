"""Unified Pydantic configuration & packaged resource resolution for VeriGuard-Agent.

Security invariants:
1. NEVER auto-load `.env` from an arbitrary `Path.cwd()` (prevents untrusted repositories from
   hijacking `GUARD_POLICY_PATH`, `LOCAL_DB_PATH`, or `LLM_BASE_URL` during `veriguard scan-repo .`).
2. Always resolve default YAML policies and the 232-entry bilingual jailbreak corpus from packaged
   `veriguard/resources/` when running from a wheel install outside the git checkout (eliminating
   silent Fail-Open `FirewallPolicy()` degradation).
3. Store default SQLite runtime state under `~/.veriguard/veriguard.db` (or `$VERIGUARD_HOME`)
   instead of polluting every scanned git workspace with `./storage/veriguard.db`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PACKAGE_DIR = Path(__file__).resolve().parent
PACKAGE_RESOURCES_DIR = PACKAGE_DIR / "resources"


def _detect_veriguard_checkout_root() -> Path | None:
    """Return VeriGuard's own repository root ONLY in an editable/source checkout (never arbitrary CWD)."""
    if len(PACKAGE_DIR.parents) >= 2:
        cand = PACKAGE_DIR.parents[1]
        if (cand / "src" / "veriguard" / "config.py").is_file() and (cand / "pyproject.toml").is_file():
            return cand
    return None


def _resolve_user_state_dir() -> Path:
    """Resolve stable user/operator state directory (`$VERIGUARD_HOME` or `~/.veriguard`)."""
    for env_key in ("VERIGUARD_HOME", "VERIGUARD_DATA_DIR"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            return Path(raw).expanduser().resolve()
    return (Path.home() / ".veriguard").resolve()


_CHECKOUT_ROOT = _detect_veriguard_checkout_root()
USER_STATE_DIR = _resolve_user_state_dir()
PROJECT_ROOT = _CHECKOUT_ROOT if _CHECKOUT_ROOT is not None else USER_STATE_DIR


def _resolve_trusted_env_file() -> Path | None:
    """Locate a trusted `.env` file without ever trusting an arbitrary scanned CWD's `.env`."""
    explicit = os.environ.get("VERIGUARD_ENV_FILE", "").strip()
    if explicit:
        p = Path(explicit).expanduser().resolve()
        return p if p.is_file() else None
    user_env = USER_STATE_DIR / ".env"
    if user_env.is_file():
        return user_env
    if _CHECKOUT_ROOT is not None and (_CHECKOUT_ROOT / ".env").is_file():
        return _CHECKOUT_ROOT / ".env"
    return None


def resolve_default_guard_policy_path() -> Path:
    """Return default MCP `default_guard.yaml` from checkout or packaged wheel resources."""
    for base in filter(None, [USER_STATE_DIR if os.environ.get("VERIGUARD_HOME") else None, _CHECKOUT_ROOT]):
        cand = base / "policies" / "default_guard.yaml"
        if cand.is_file():
            return cand
    pkg_cand = PACKAGE_RESOURCES_DIR / "policies" / "default_guard.yaml"
    return pkg_cand


def resolve_default_relay_policy_path() -> Path:
    """Return default Gateway `relay_isolation.yaml` from checkout or packaged wheel resources."""
    for base in filter(None, [USER_STATE_DIR if os.environ.get("VERIGUARD_HOME") else None, _CHECKOUT_ROOT]):
        cand = base / "policies" / "relay_isolation.yaml"
        if cand.is_file():
            return cand
    pkg_cand = PACKAGE_RESOURCES_DIR / "policies" / "relay_isolation.yaml"
    return pkg_cand


def resolve_default_jailbreak_corpus_dir() -> Path:
    """Return default bilingual `jailbreak_corpus/` directory from checkout or packaged wheel resources."""
    for base in filter(None, [USER_STATE_DIR if os.environ.get("VERIGUARD_HOME") else None, _CHECKOUT_ROOT]):
        cand = base / "data" / "jailbreak_corpus"
        if cand.is_dir():
            return cand
    return PACKAGE_RESOURCES_DIR / "jailbreak_corpus"


_TRUSTED_ENV_FILE = _resolve_trusted_env_file()
if _TRUSTED_ENV_FILE is not None:
    load_dotenv(_TRUSTED_ENV_FILE, override=False)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=_TRUSTED_ENV_FILE,
        env_file_encoding="utf-8",
        case_sensitive=False,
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
        validation_alias=AliasChoices(
            "VERIGUARD_ADMIN_TOKEN",
            "veriguard_admin_token",
            "ADMIN_TOKEN",
            "admin_token",
        ),
    )
    allow_remote_upstream_mutation: bool = False  # Block SSRF via PUT /api/v1/relay/config by default
    allow_api_sandbox_exec: bool = False  # Disabled on network gateways by default; opt-in via ALLOW_API_SANDBOX_EXEC=true
    cors_allowed_origins: str = "*"  # Comma-separated origins for public /v1/* OpenAI endpoints

    # Security & Multi-Tier Jailbreak / Injection Guardrails
    enable_l2_guard: bool = Field(
        default=False,
        validation_alias=AliasChoices(
            "ENABLE_L3_GUARD",
            "enable_l3_guard",
            "ENABLE_L2_GUARD",
            "enable_l2_guard",
        ),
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
    guard_policy_path: str = Field(default_factory=lambda: str(resolve_default_guard_policy_path()))
    relay_policy_path: str = Field(default_factory=lambda: str(resolve_default_relay_policy_path()))
    hitl_timeout_seconds: float = 60.0

    # Vector & SQLite Audit/State backend config
    vector_backend: Literal["local", "milvus"] = "local"
    milvus_uri: str = "http://localhost:19530"
    milvus_collection: str = "veriguard_clauses"
    local_db_path: str = Field(default_factory=lambda: str(USER_STATE_DIR / "veriguard.db"))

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
        return resolve_default_jailbreak_corpus_dir()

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
