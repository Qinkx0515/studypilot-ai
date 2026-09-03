from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, Iterator


class Observability:
    def __init__(self):
        self.client = None
        if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
            try:
                from langfuse import Langfuse

                self.client = Langfuse()
            except Exception:
                self.client = None

    def record_agent_run(self, *, session_id: str, query: str, knowledge_base_ids: list[str],
                         mode: str, trace: list[dict[str, Any]], output: str,
                         confidence: float, refused: bool) -> None:
        if self.client is None:
            return
        metadata = {
            "session_id": session_id,
            "knowledge_base_ids": knowledge_base_ids,
            "mode": mode,
            "confidence": confidence,
            "refused": refused,
            "workflow": trace,
        }
        try:
            if hasattr(self.client, "trace"):
                self.client.trace(name="studypilot-agent", input=query, output=output, metadata=metadata)
            elif hasattr(self.client, "start_observation"):
                observation = self.client.start_observation(
                    name="studypilot-agent", as_type="span", input=query, metadata=metadata
                )
                observation.update(output=output)
                observation.end()
            self.client.flush()
        except Exception:
            pass

    @contextmanager
    def trace(self, name: str, **metadata: Any) -> Iterator[Any]:
        if self.client is None:
            yield None
            return
        trace = self.client.trace(name=name, metadata=metadata)
        try:
            yield trace
        finally:
            try:
                self.client.flush()
            except Exception:
                pass
