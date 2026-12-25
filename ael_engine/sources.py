# -*- coding: utf-8 -*-
"""
SSRF-Hardened Remote URL & GitHub Repository Streamer (`ael_ingest_source`)
===========================================================================
Allows Claude Web, ChatGPT, and everyday product teams to index live documentation
URLs, specs, raw files, and GitHub repositories directly into an isolated ISOM-R2
session manifold in RAM — with zero disk writes, zero `git` CLI dependency, and
strict DNS/IP SSRF protection.
"""
from __future__ import annotations

from html.parser import HTMLParser
import io
import ipaddress
from pathlib import Path
import re
import socket
import ssl
import tarfile
from typing import List, Optional, Set, Tuple
from urllib.parse import urlparse

import httpx


_GITHUB_REPO_RE = re.compile(
    r"^(?:https?://github\.com/)?([A-Za-z0-9_.\-]+)/([A-Za-z0-9_.\-]+?)(?:\.git)?(?:/tree/([A-Za-z0-9_.\-/]+))?/?$"
)

_ALLOWED_REPO_EXTENSIONS: Set[str] = {
    ".py", ".ts", ".tsx", ".js", ".jsx", ".rs", ".go", ".java", ".kt",
    ".c", ".cpp", ".h", ".hpp", ".cs", ".rb", ".php", ".sql",
    ".md", ".mdx", ".txt", ".rst", ".yaml", ".yml", ".toml", ".json", ".graphql", ".proto",
}

_SKIP_REPO_PARTS: Set[str] = {
    ".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build", ".next", "target", "vendor",
}


class _ReadableHTMLStripper(HTMLParser):
    """Lightweight stdlib HTML-to-readable-text converter (preserves headings and paragraphs)."""

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._parts: List[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript", "svg"):
            self._skip_depth += 1
        elif self._skip_depth == 0:
            if t in ("h1", "h2", "h3", "h4"):
                level = int(t[1])
                self._parts.append(f"\n\n{'#' * level} ")
            elif t in ("p", "div", "section", "article", "br", "tr", "pre", "blockquote"):
                self._parts.append("\n")
            elif t == "li":
                self._parts.append("\n- ")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript", "svg") and self._skip_depth > 0:
            self._skip_depth -= 1
        elif self._skip_depth == 0 and t in ("h1", "h2", "h3", "h4", "p", "pre"):
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data:
            self._parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw.splitlines()]
        cleaned: List[str] = []
        blank_run = 0
        for ln in lines:
            if not ln:
                blank_run += 1
                if blank_run <= 1:
                    cleaned.append("")
            else:
                blank_run = 0
                cleaned.append(ln)
        return "\n".join(cleaned).strip()


def validate_public_https_url(url: str) -> str:
    """
    Enforces strict SSRF protection:
      - Requires `https://` scheme
      - Resolves DNS and blocks loopback, private, link-local, multicast, reserved, and cloud metadata IPs.
    """
    parsed = urlparse(url.strip())
    if parsed.scheme.lower() != "https":
        raise PermissionError("SSRF protection: only `https://` URLs are permitted.")
    host = (parsed.hostname or "").strip()
    if not host:
        raise ValueError("Invalid URL: missing hostname.")
    if host.lower() in ("localhost", "metadata.google.internal"):
        raise PermissionError(f"SSRF protection: blocked internal hostname `{host}`.")

    # Resolve all A/AAAA records and verify every resolved IP is globally routable public internet
    try:
        addr_infos = socket.getaddrinfo(host, parsed.port or 443, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise ValueError(f"DNS resolution failed for `{host}`: {exc}") from exc

    if not addr_infos:
        raise ValueError(f"No IP addresses resolved for `{host}`.")

    for info in addr_infos:
        ip_str = info[4][0]
        ip_obj = ipaddress.ip_address(ip_str)
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        ):
            raise PermissionError(f"SSRF protection: blocked non-public IP `{ip_str}` for `{host}`.")

    return url.strip()


def _stream_https_bytes(
    safe_url: str,
    headers: dict,
    max_bytes: int,
    truncate_on_cap: bool,
    timeout_sec: float = 30.0,
    max_redirects: int = 4,
) -> Tuple[bytes, str]:
    """
    Streams an HTTPS response with automatic IPv4 fallback if the host's IPv6 route times out,
    re-validating the final redirect target against SSRF before reading body bytes.
    """
    def _attempt(force_ipv4: bool) -> Tuple[bytes, str]:
        transport = httpx.HTTPTransport(local_address="0.0.0.0") if force_ipv4 else None
        timeout = httpx.Timeout(timeout_sec, connect=4.5 if not force_ipv4 else 12.0)
        with httpx.Client(
            timeout=timeout,
            follow_redirects=True,
            max_redirects=max_redirects,
            transport=transport,
        ) as client:
            with client.stream("GET", safe_url, headers=headers) as resp:
                validate_public_https_url(str(resp.url))
                resp.raise_for_status()
                ctype = (resp.headers.get("content-type") or "").lower()
                buf = bytearray()
                for chunk in resp.iter_bytes():
                    buf.extend(chunk)
                    if len(buf) > max_bytes:
                        if truncate_on_cap:
                            break
                        raise ValueError(
                            f"Remote archive exceeds {max_bytes // 1_000_000} MB streaming cap."
                        )
                return bytes(buf), ctype

    try:
        return _attempt(force_ipv4=False)
    except (httpx.TimeoutException, httpx.ConnectError, ssl.SSLError, OSError):
        return _attempt(force_ipv4=True)


def fetch_url_document(url: str, max_bytes: int = 4_000_000) -> Tuple[str, str]:
    """Fetches a public HTTPS documentation page, Markdown/JSON spec, or raw file into (label, text)."""
    safe_url = validate_public_https_url(url)
    headers = {"User-Agent": "Ael-ISOM-R2-Context-Engine/2.3 (+https://github.com/prannesshkva/ael)"}
    raw_bytes, ctype = _stream_https_bytes(
        safe_url, headers=headers, max_bytes=max_bytes, truncate_on_cap=True, timeout_sec=25.0, max_redirects=4
    )

    raw_text = raw_bytes.decode("utf-8", errors="ignore")
    if "text/html" in ctype or raw_text.lstrip()[:64].lower().startswith(("<!doctype html", "<html")):
        stripper = _ReadableHTMLStripper()
        stripper.feed(raw_text)
        body = stripper.get_text()
    else:
        body = raw_text.strip()

    parsed = urlparse(safe_url)
    label = f"url/{parsed.netloc}{parsed.path}".rstrip("/")
    return label, f"# SOURCE: {safe_url}\n{body}\n"


def fetch_github_repo_documents(
    repo_spec: str,
    ref: Optional[str] = None,
    github_token: Optional[str] = None,
    max_archive_bytes: int = 25_000_000,
    max_files: int = 450,
    max_single_file_bytes: int = 512_000,
) -> List[Tuple[str, str]]:
    """
    Streams a GitHub repository tarball (`owner/repo` or `https://github.com/owner/repo`)
    directly into memory and extracts clean text/code/doc files with zero disk writes.
    """
    m = _GITHUB_REPO_RE.match(repo_spec.strip())
    if not m:
        raise ValueError(
            f"Invalid GitHub repository specification `{repo_spec}`. Expected `owner/repo` or `https://github.com/owner/repo`."
        )
    owner, repo, url_ref = m.group(1), m.group(2), m.group(3)
    target_ref = (ref or url_ref or "HEAD").strip()
    tar_url = f"https://codeload.github.com/{owner}/{repo}/tar.gz/{target_ref}"
    validate_public_https_url(tar_url)

    headers = {"User-Agent": "Ael-ISOM-R2-Context-Engine/2.3"}
    if github_token and github_token.strip():
        headers["Authorization"] = f"Bearer {github_token.strip()}"

    raw_archive, _ = _stream_https_bytes(
        tar_url,
        headers=headers,
        max_bytes=max_archive_bytes,
        truncate_on_cap=False,
        timeout_sec=45.0,
        max_redirects=3,
    )

    docs: List[Tuple[str, str]] = []
    with tarfile.open(fileobj=io.BytesIO(raw_archive), mode="r:gz") as tf:
        for member in tf.getmembers():
            if len(docs) >= max_files:
                break
            if not member.isfile() or member.size <= 0 or member.size > max_single_file_bytes:
                continue
            # Strip top-level `<repo>-<sha>/` archive prefix
            parts = Path(member.name).parts
            rel_parts = parts[1:] if len(parts) > 1 else parts
            if any(p in _SKIP_REPO_PARTS for p in rel_parts):
                continue
            rel_path = "/".join(rel_parts)
            ext = Path(rel_path).suffix.lower()
            if ext not in _ALLOWED_REPO_EXTENSIONS and Path(rel_path).name not in ("Dockerfile", "Makefile"):
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            content = fobj.read().decode("utf-8", errors="ignore")
            if content.strip():
                label = f"{owner}/{repo}/{rel_path}"
                docs.append((label, f"# FILE: {label}\n{content}\n"))

    return docs


def ingest_remote_source(
    source: str,
    ref: Optional[str] = None,
    github_token: Optional[str] = None,
) -> Tuple[str, List[Tuple[str, str]]]:
    """
    Auto-dispatches `source`:
      - `owner/repo` or `https://github.com/owner/repo` (repo root / tree) -> GitHub tarball streamer
      - Any other `https://...` URL (docs, PRs, raw files, specs) -> SSRF-safe URL document fetcher
    """
    s = source.strip()
    is_gh_repo = bool(_GITHUB_REPO_RE.match(s)) and "/blob/" not in s and "/raw/" not in s
    if is_gh_repo:
        docs = fetch_github_repo_documents(s, ref=ref, github_token=github_token)
        return "github_repo", docs
    label, doc_text = fetch_url_document(s)
    return "https_url", [(label, doc_text)]
