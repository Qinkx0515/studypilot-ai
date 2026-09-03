from __future__ import annotations

import io
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path


@dataclass(slots=True)
class ParsedSection:
    text: str
    heading: str = ""
    page_number: int | None = None
    source_url: str | None = None


class UnsupportedDocument(ValueError):
    pass


def _decode_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "big5"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def parse_markdown(data: bytes) -> list[ParsedSection]:
    text = _decode_text(data).replace("\r\n", "\n")
    sections: list[ParsedSection] = []
    headings: list[str] = []
    buffer: list[str] = []

    def flush() -> None:
        content = "\n".join(buffer).strip()
        if content:
            sections.append(ParsedSection(content, " / ".join(headings)))
        buffer.clear()

    for line in text.splitlines():
        match = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
        if match:
            flush()
            level = len(match.group(1))
            heading = match.group(2).strip()
            headings[:] = headings[: level - 1]
            headings.append(heading)
            buffer.append(heading)
        else:
            buffer.append(line)
    flush()
    return sections or [ParsedSection(text.strip())]


def parse_txt(data: bytes) -> list[ParsedSection]:
    text = _decode_text(data).replace("\r\n", "\n").strip()
    blocks = [block.strip() for block in re.split(r"\n\s*\n+", text) if block.strip()]
    return [ParsedSection(block) for block in blocks] or [ParsedSection(text)]


class _StructuredHTMLParser(HTMLParser):
    block_tags = {"p", "li", "blockquote", "pre", "td", "th", "figcaption", "dd", "dt"}
    ignored_tags = {"script", "style", "noscript", "svg", "canvas", "nav", "header", "footer", "aside", "form"}

    def __init__(self, source_url: str | None = None):
        super().__init__(convert_charrefs=True)
        self.source_url = source_url
        self.sections: list[ParsedSection] = []
        self.title = ""
        self.headings: list[str] = []
        self.capture_tag: str | None = None
        self.buffer: list[str] = []
        self.all_text: list[str] = []
        self.skip_depth = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        tag = tag.lower()
        if tag in self.ignored_tags:
            self.skip_depth += 1
            return
        if self.skip_depth:
            return
        if tag == "title" or re.fullmatch(r"h[1-6]", tag) or tag in self.block_tags:
            if self.capture_tag is None:
                self.capture_tag = tag
                self.buffer = []

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in self.ignored_tags and self.skip_depth:
            self.skip_depth -= 1
            return
        if self.skip_depth or tag != self.capture_tag:
            return
        text = re.sub(r"\s+", " ", " ".join(self.buffer)).strip()
        if text:
            if tag == "title":
                self.title = text
            elif re.fullmatch(r"h[1-6]", tag):
                level = int(tag[1])
                self.headings[:] = self.headings[: level - 1]
                self.headings.append(text)
            else:
                self.sections.append(ParsedSection(
                    text=text,
                    heading=" / ".join([part for part in (self.title, *self.headings) if part]),
                    source_url=self.source_url,
                ))
        self.capture_tag = None
        self.buffer = []

    def handle_data(self, data: str) -> None:
        if self.skip_depth:
            return
        value = data.strip()
        if not value:
            return
        self.all_text.append(value)
        if self.capture_tag is not None:
            self.buffer.append(value)


def parse_html(data: bytes, source_url: str | None = None) -> list[ParsedSection]:
    parser = _StructuredHTMLParser(source_url)
    parser.feed(_decode_text(data))
    parser.close()
    if parser.sections:
        return parser.sections
    text = re.sub(r"\s+", " ", " ".join(parser.all_text)).strip()
    if not text:
        raise UnsupportedDocument("HTML 页面没有可提取的正文内容。")
    return [ParsedSection(
        text=text,
        heading=" / ".join([part for part in (parser.title, *parser.headings) if part]),
        source_url=source_url,
    )]


def parse_pdf(data: bytes) -> list[ParsedSection]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise UnsupportedDocument("PDF 解析需要安装 pypdf，或使用 Docker 镜像。") from exc
    reader = PdfReader(io.BytesIO(data))
    sections: list[ParsedSection] = []
    for page_number, page in enumerate(reader.pages, 1):
        text = (page.extract_text() or "").replace("\x00", " ").strip()
        if text:
            sections.append(ParsedSection(text=text, heading=f"第 {page_number} 页", page_number=page_number))
    if not sections:
        raise UnsupportedDocument("PDF 未包含可提取文本；扫描版 PDF 请先使用 MinerU/OCR 转为 Markdown。")
    return sections


def parse_document(filename: str, data: bytes, *, source_url: str | None = None,
                   media_type: str = "") -> list[ParsedSection]:
    suffix = Path(filename).suffix.lower()
    if suffix in {".md", ".markdown"}:
        return parse_markdown(data)
    if suffix == ".txt":
        return parse_txt(data)
    if suffix == ".pdf":
        return parse_pdf(data)
    if suffix in {".html", ".htm"} or "text/html" in media_type or "application/xhtml+xml" in media_type:
        return parse_html(data, source_url)
    raise UnsupportedDocument("仅支持 PDF、Markdown、TXT、HTML 文件和网页 URL。")
