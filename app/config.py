from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(slots=True)
class ModelConfig:
    name: str = ""
    model: str = ""
    api_key: str = ""
    base_url: str = ""
    method: str = "api"

    @classmethod
    def from_mapping(cls, data: dict[str, Any] | None) -> "ModelConfig":
        data = data or {}
        return cls(
            name=str(data.get("name") or ""),
            model=str(data.get("modelType") or data.get("model") or ""),
            api_key=str(data.get("apiKey") or data.get("api_key") or ""),
            base_url=str(data.get("base_url") or "").rstrip("/"),
            method=str(data.get("method") or "api"),
        )


@dataclass(slots=True)
class Settings:
    base_dir: Path
    db_path: Path
    upload_dir: Path
    config_path: Path
    index_backend: str = "sqlite"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "studypilot_chunks"
    offline: bool = False
    min_confidence: float = 0.34
    max_rewrites: int = 2
    parent_chunk_size: int = 1800
    child_chunk_size: int = 480
    child_overlap: int = 80
    chat: ModelConfig = field(default_factory=ModelConfig)
    embed: ModelConfig = field(default_factory=ModelConfig)
    mineru_api_key: str = ""

    @classmethod
    def load(cls, base_dir: Path | None = None) -> "Settings":
        root = (base_dir or Path(__file__).resolve().parents[1]).resolve()
        config_value = os.getenv("STUDYPILOT_CONFIG_PATH", "config.local.json")
        config_path = Path(config_value)
        if not config_path.is_absolute():
            config_path = root / config_path
        raw: dict[str, Any] = {}
        if config_path.exists():
            with config_path.open("r", encoding="utf-8") as stream:
                raw = json.load(stream)
        db_value = os.getenv("STUDYPILOT_DB_PATH", "data/studypilot.db")
        db_path = Path(db_value)
        if not db_path.is_absolute():
            db_path = root / db_path
        mineru = raw.get("mineru") or {}
        settings = cls(
            base_dir=root,
            db_path=db_path,
            upload_dir=root / "data" / "uploads",
            config_path=config_path,
            index_backend=os.getenv("STUDYPILOT_INDEX_BACKEND", "sqlite").lower(),
            qdrant_url=os.getenv("STUDYPILOT_QDRANT_URL", "http://localhost:6333"),
            qdrant_collection=os.getenv("STUDYPILOT_QDRANT_COLLECTION", "studypilot_chunks"),
            offline=_as_bool(os.getenv("STUDYPILOT_OFFLINE")),
            min_confidence=float(os.getenv("STUDYPILOT_MIN_CONFIDENCE", "0.34")),
            max_rewrites=int(os.getenv("STUDYPILOT_MAX_REWRITES", "2")),
            chat=ModelConfig.from_mapping(raw.get("chatmodel")),
            embed=ModelConfig.from_mapping(raw.get("embedmodel")),
            mineru_api_key=str(mineru.get("apiKey") or ""),
        )
        settings.db_path.parent.mkdir(parents=True, exist_ok=True)
        settings.upload_dir.mkdir(parents=True, exist_ok=True)
        return settings

    def public_summary(self) -> dict[str, Any]:
        return {
            "index_backend": self.index_backend,
            "offline": self.offline,
            "chat_provider": self.chat.name or "offline",
            "chat_model": self.chat.model or "extractive",
            "embedding_provider": self.embed.name or "offline",
            "embedding_model": self.embed.model or "hashed-dense",
            "mineru_configured": bool(self.mineru_api_key),
        }
