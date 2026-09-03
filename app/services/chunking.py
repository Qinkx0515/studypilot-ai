from __future__ import annotations

import re
from dataclasses import dataclass

from app.services.parsing import ParsedSection
from app.storage import new_id


@dataclass(slots=True)
class ChunkingResult:
    parents: list[dict]
    children: list[dict]


def _split_units(text: str) -> list[str]:
    units = re.split(r"(?<=[。！？!?；;\.])\s*|\n+", text)
    return [unit.strip() for unit in units if unit.strip()]


def split_text(text: str, size: int, overlap: int = 0) -> list[str]:
    text = re.sub(r"[ \t]+", " ", text).strip()
    if len(text) <= size:
        return [text] if text else []
    units = _split_units(text)
    chunks: list[str] = []
    current = ""
    for unit in units:
        if len(unit) > size:
            if current:
                chunks.append(current.strip())
                current = ""
            step = max(1, size - overlap)
            chunks.extend(unit[i : i + size] for i in range(0, len(unit), step))
            continue
        candidate = f"{current}\n{unit}".strip() if current else unit
        if len(candidate) > size and current:
            chunks.append(current.strip())
            tail = current[-overlap:] if overlap else ""
            current = f"{tail}{unit}".strip()
        else:
            current = candidate
    if current:
        chunks.append(current.strip())
    return [chunk for chunk in chunks if chunk]


def build_parent_child_chunks(
    sections: list[ParsedSection], *, document_id: str, knowledge_base_id: str,
    filename: str, parent_size: int = 1800, child_size: int = 480, child_overlap: int = 80,
) -> ChunkingResult:
    parents: list[dict] = []
    children: list[dict] = []
    parent_ordinal = 0
    child_ordinal = 0
    for section in sections:
        header = section.heading.strip()
        body = section.text.strip()
        if header and not body.startswith(header):
            body = f"{header}\n{body}"
        for parent_text in split_text(body, parent_size, 120):
            parent_id = new_id("parent")
            source_label = filename
            if section.source_url:
                source_label += f" · {section.source_url}"
            if section.page_number:
                source_label += f" · 第 {section.page_number} 页"
            if header:
                source_label += f" · {header}"
            parents.append({
                "id": parent_id,
                "document_id": document_id,
                "knowledge_base_id": knowledge_base_id,
                "ordinal": parent_ordinal,
                "content": parent_text,
                "section_path": header,
                "page_number": section.page_number,
                "source_label": source_label,
            })
            for child_text in split_text(parent_text, child_size, child_overlap):
                children.append({
                    "id": new_id("chunk"),
                    "parent_id": parent_id,
                    "document_id": document_id,
                    "knowledge_base_id": knowledge_base_id,
                    "ordinal": child_ordinal,
                    "content": child_text,
                    "section_path": header,
                    "page_number": section.page_number,
                    "embedding": "[]",
                })
                child_ordinal += 1
            parent_ordinal += 1
    return ChunkingResult(parents=parents, children=children)
