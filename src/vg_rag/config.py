"""Configuration loader merging YAML files and `.env` environment overrides."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class EnvSettings(BaseSettings):
    """Environment variables loaded from `.env` (never committed to git)."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    LLM_BASE_URL: str = "http://localhost:11434/v1"
    LLM_API_KEY: str = "ollama"
    LLM_MODEL: str = ""

    GEMINI_BASE_URL: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = ""

    HF_TOKEN: str = ""
    EMBEDDER_DEVICE: str = "cpu"


class PathsConfig(BaseModel):
    raw_data: Path = Path("data/raw")
    staged_data: Path = Path("data/staged")
    processed_data: Path = Path("data/processed")
    eval_data: Path = Path("data/eval")
    qdrant_storage: Path = Path("storage/qdrant")
    outputs: Path = Path("outputs")


class EmbedderConfig(BaseModel):
    model_name: str = "BAAI/bge-m3"
    device: str = "cpu"
    dense_dim: int = 1024
    batch_size: int = 8
    max_length: int = 4096
    use_fp16: bool = True


class RetrievalConfig(BaseModel):
    collection_name: str = "vg_rag_financial"
    top_k: int = 5
    prefetch_limit: int = 20
    use_dense: bool = True
    use_sparse: bool = True
    fallback_unfiltered: bool = True


class PipelineConfig(BaseModel):
    max_steps: int = 3


class LLMConfig(BaseModel):
    provider: str = "ollama"
    base_url: str = "http://localhost:11434/v1"
    api_key_env: str = "LLM_API_KEY"
    api_key: str = "ollama"
    model: str = "qwen3:4b"
    disable_thinking: bool = True
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout_seconds: float = 120.0
    num_ctx: int | None = None
    repeat_penalty: float | None = None


class VerifierRulesConfig(BaseModel):
    r1_period_entity_scope: bool = True
    r2_unit_scale: bool = True
    r3_numerical_grounding: bool = True
    r4_symbolic_arithmetic: bool = True
    r5_section_note_completeness: bool = True
    relative_tolerance: float = 0.01
    absolute_tolerance: float = 1e-4
    auto_correct_r4_only: bool = True


class ExperimentConfig(BaseModel):
    name: str = "vg_rag"
    mode: Literal["baseline", "multistep", "vg_rag"] = "vg_rag"
    dataset: str = "financebench"
    top_k: int | None = None
    max_steps: int | None = None
    description: str = ""


class AppConfig(BaseModel):
    paths: PathsConfig = Field(default_factory=PathsConfig)
    embedder: EmbedderConfig = Field(default_factory=EmbedderConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    verifier: VerifierRulesConfig = Field(default_factory=VerifierRulesConfig)
    experiment: ExperimentConfig | None = None


def _read_yaml(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Config file not found: {file_path}")
    with file_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


def load_config(
    base_config_path: str | Path = "configs/base.yaml",
    llm_config_path: str | Path = "configs/llm_ollama.yaml",
    verifier_config_path: str | Path = "configs/verifier_rules.yaml",
    experiment_config_path: str | Path | None = None,
    env_file: str | Path | None = ".env",
) -> AppConfig:
    """Load and merge base, LLM, verifier, and optional experiment YAML configs with `.env`."""
    env = EnvSettings(_env_file=env_file) if env_file is not None else EnvSettings()

    base_data = _read_yaml(base_config_path)
    llm_data = _read_yaml(llm_config_path)
    verifier_data = _read_yaml(verifier_config_path)
    experiment_data = _read_yaml(experiment_config_path) if experiment_config_path else None

    llm_cfg = LLMConfig(**llm_data)
    if llm_cfg.provider == "ollama":
        llm_cfg.base_url = env.LLM_BASE_URL or llm_cfg.base_url
        runtime_model = os.environ.get("LLM_MODEL", "").strip()
        is_default_yaml = Path(llm_config_path).name == "llm_ollama.yaml"
        if runtime_model:
            llm_cfg.model = runtime_model
        elif is_default_yaml and env.LLM_MODEL:
            llm_cfg.model = env.LLM_MODEL
        llm_cfg.api_key = env.LLM_API_KEY or "ollama"
    elif llm_cfg.provider == "gemini":
        llm_cfg.base_url = env.GEMINI_BASE_URL or llm_cfg.base_url
        runtime_gemini = os.environ.get("GEMINI_MODEL", "").strip()
        llm_cfg.model = runtime_gemini or env.GEMINI_MODEL or llm_cfg.model
        llm_cfg.api_key = env.GEMINI_API_KEY
    else:
        llm_cfg.api_key = getattr(env, llm_cfg.api_key_env, "") or ""

    embedder_cfg = EmbedderConfig(**base_data.get("embedder", {}))
    if env.EMBEDDER_DEVICE:
        embedder_cfg.device = env.EMBEDDER_DEVICE

    retrieval_cfg = RetrievalConfig(**base_data.get("retrieval", {}))
    pipeline_cfg = PipelineConfig(**base_data.get("pipeline", {}))
    paths_cfg = PathsConfig(**base_data.get("paths", {}))
    verifier_cfg = VerifierRulesConfig(**verifier_data)
    experiment_cfg = ExperimentConfig(**experiment_data) if experiment_data else None

    if experiment_cfg is not None:
        if experiment_cfg.top_k is not None:
            retrieval_cfg.top_k = experiment_cfg.top_k
        if experiment_cfg.max_steps is not None:
            pipeline_cfg.max_steps = experiment_cfg.max_steps

    return AppConfig(
        paths=paths_cfg,
        embedder=embedder_cfg,
        retrieval=retrieval_cfg,
        pipeline=pipeline_cfg,
        llm=llm_cfg,
        verifier=verifier_cfg,
        experiment=experiment_cfg,
    )
