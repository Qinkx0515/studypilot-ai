from __future__ import annotations

import ipaddress
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path


class WebsiteFetchError(ValueError):
    pass


def validate_public_url(url: str) -> str:
    value = url.strip()
    parsed = urllib.parse.urlsplit(value)
    if parsed.scheme.lower() not in {"http", "https"}:
        raise WebsiteFetchError("网站地址必须使用 http 或 https。")
    if not parsed.hostname or parsed.username or parsed.password:
        raise WebsiteFetchError("网站地址格式不正确。")
    hostname = parsed.hostname.rstrip(".").lower()
    if hostname == "localhost" or hostname.endswith(".local"):
        raise WebsiteFetchError("不能导入本机或局域网地址。")
    try:
        addresses = {item[4][0] for item in socket.getaddrinfo(hostname, parsed.port or 443, type=socket.SOCK_STREAM)}
    except socket.gaierror as exc:
        raise WebsiteFetchError("无法解析网站域名。") from exc
    for address in addresses:
        ip = ipaddress.ip_address(address)
        if not ip.is_global:
            raise WebsiteFetchError("不能导入本机、局域网或保留网络地址。")
    return urllib.parse.urlunsplit((parsed.scheme.lower(), parsed.netloc, parsed.path or "/", parsed.query, ""))


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return super().redirect_request(req, fp, code, msg, headers, validate_public_url(newurl))


@dataclass(slots=True)
class FetchedWebsite:
    url: str
    filename: str
    media_type: str
    data: bytes


class WebsiteFetcher:
    def __init__(self, *, timeout: int = 20, max_bytes: int = 8 * 1024 * 1024):
        self.timeout = timeout
        self.max_bytes = max_bytes
        self.opener = urllib.request.build_opener(_SafeRedirectHandler())

    @staticmethod
    def _filename(url: str) -> str:
        parsed = urllib.parse.urlsplit(url)
        tail = Path(parsed.path).name or "index"
        stem = re.sub(r"[^A-Za-z0-9._-]+", "-", f"{parsed.hostname}-{tail}").strip("-.")
        if not stem.lower().endswith((".html", ".htm")):
            stem += ".html"
        return stem[:180] or "website.html"

    def fetch(self, url: str) -> FetchedWebsite:
        safe_url = validate_public_url(url)
        request = urllib.request.Request(safe_url, headers={
            "User-Agent": "StudyPilotAI/1.0 (+local knowledge base importer)",
            "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9",
        })
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                final_url = validate_public_url(response.geturl())
                media_type = response.headers.get_content_type().lower()
                if media_type not in {"text/html", "application/xhtml+xml", "text/plain"}:
                    raise WebsiteFetchError(f"网站返回了不支持的内容类型：{media_type}")
                data = response.read(self.max_bytes + 1)
        except WebsiteFetchError:
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise WebsiteFetchError(f"网站抓取失败：{exc}") from exc
        if len(data) > self.max_bytes:
            raise WebsiteFetchError("网页内容超过 8 MB 限制。")
        if not data.strip():
            raise WebsiteFetchError("网站返回了空内容。")
        return FetchedWebsite(final_url, self._filename(final_url), media_type, data)
