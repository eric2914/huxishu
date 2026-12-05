"""
1. 配置层：统一读取环境变量与核心辨证参数阈值。
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Neo4jConfig:
    uri: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user: str = os.getenv("NEO4J_USER", "neo4j")
    password: str = os.getenv("NEO4J_PASSWORD", "Ab123456.")
    database: str = os.getenv("NEO4J_DATABASE", "neo4j")


@dataclass(frozen=True)
class LLMConfig:
    api_key: str = (
        os.getenv("LLM_API_KEY")
        or os.getenv("DEEPSEEK_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or ""
    )
    base_url: str = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
    model: str = os.getenv("LLM_MODEL", "deepseek-chat")


@dataclass(frozen=True)
class DiagnosisThresholds:
    secondary_pos_ratio: float = 0.25
    per_position_k: int = 3
    min_pos_score: float = 0.05
    bayes_temperature: float = 2.5
    context_mismatch_penalty: float = -3.5


DEFAULT_NEO4J_CONFIG = Neo4jConfig()
DEFAULT_LLM_CONFIG = LLMConfig()
DEFAULT_THRESHOLDS = DiagnosisThresholds()