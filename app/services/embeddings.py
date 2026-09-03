from __future__ import annotations

import hashlib
import json
import math
import re
import urllib.error
import urllib.request
from typing import Iterable

from app.config import ModelConfig


TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u3400-\u9fff]")


def tokens(text: str) -> list[str]:
    basic = [item.lower() for item in TOKEN_RE.findall(text)]
    han = "".join(item for item in basic if len(item) == 1 and "\u3400" <= item <= "\u9fff")
    basic.extend(han[i : i + 2] for i in range(max(0, len(han) - 1)))
    return basic


def hashed_dense(text: str, dimensions: int = 384) -> list[float]:
    vector = [0.0] * dimensions
    for token in tokens(text):
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "big")
        index = value % dimensions
        vector[index] += -1.0 if value & 1 else 1.0
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def cosine(left: Iterable[float], right: Iterable[float]) -> float:
    a, b = list(left), list(right)
    if not a or not b or len(a) != len(b):
        return 0.0
    denom = math.sqrt(sum(v * v for v in a)) * math.sqrt(sum(v * v for v in b))
    if not denom:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / denom


class EmbeddingService:
    def __init__(self, config: ModelConfig, offline: bool = False, timeout: int = 60):
        self.config = config
        self.offline = offline or not (config.api_key and config.model and config.base_url)
        self.timeout = timeout

    def _endpoint(self) -> str:
        base = self.config.base_url.rstrip("/")
        return base if base.endswith("/embeddings") else f"{base}/embeddings"

    def _api_embed(self, texts: list[str]) -> list[list[float]]:
        payload = json.dumps({"model": self.config.model, "input": texts}).encode("utf-8")
        request = urllib.request.Request(
            self._endpoint(), data=payload, method="POST",
            headers={"Authorization": f"Bearer {self.config.api_key}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
        ordered = sorted(data["data"], key=lambda item: item.get("index", 0))
        return [item["embedding"] for item in ordered]

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if not self.offline:
            try:
                return self._api_embed(texts)
            except (OSError, KeyError, ValueError, urllib.error.HTTPError):
                pass
        return [hashed_dense(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.embed([text])[0]
