#!/usr/bin/env python3
"""Ask the ``nuclear_docs_2026`` LightRAG index from CLI or agent tools.

This module only opens the persisted LightRAG storage and queries it. It does
not parse or insert the source documents again.

Environment-driven usage:

    export NUCLEAR_WORKING_DIR=/path/to/rag_storage/nuclear_docs_2026
    export QUERY_LLM_MODEL=gpt-4o-mini
    export EMBEDDING_MODEL=text-embedding-3-large

Agent usage:

    from lightrag.tools.ask_nuclear_docs import ask_nuclear_docs
    result = ask_nuclear_docs("压水堆核动力厂安全分析报告有哪些主要章节？")
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import html
import inspect
import json
import mimetypes
import os
import re
import threading
from collections.abc import Coroutine
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


def _normalize_proxy_environment() -> None:
    """Drop proxy values that this client stack cannot consume.

    The repo-local environment sometimes exports ``ALL_PROXY=socks://...``.
    ``httpx`` / ``openai`` reject that scheme unless optional SOCKS support is
    installed, which breaks query initialization. Keep plain HTTP proxies and
    remove only the incompatible SOCKS entries.
    """

    for name in ("ALL_PROXY", "all_proxy"):
        value = os.getenv(name, "").strip()
        if value.startswith(("socks://", "socks5://", "socks4://")):
            os.environ.pop(name, None)


_normalize_proxy_environment()

from lightrag import LightRAG, QueryParam  # noqa: E402
from lightrag.utils import EmbeddingFunc  # noqa: E402


DEFAULT_WORKING_DIR = Path("./rag_storage/nuclear_docs_2026")
DEFAULT_REPORT_DIR = Path("./query_reports")
DEFAULT_INPUT_DIR = Path("./inputs/nuclear_docs_2026")
DEMO_HTML_PATH = Path(__file__).with_name("nuclear_docs_demo.html")
CONSOLE = Console()
_TEXT_CHUNKS_CACHE: dict[str, dict[str, Any]] = {}
_VISUAL_TAG_RE = re.compile(
    r"<(?P<tag>drawing|table)\b(?P<attrs>[^>]*)/?>",
    re.IGNORECASE,
)
_ATTR_RE = re.compile(
    r"(?P<name>[A-Za-z_][\w:.-]*)\s*=\s*"
    r"(?P<quote>['\"])(?P<value>.*?)(?P=quote)",
    re.DOTALL,
)


@dataclass(frozen=True)
class NuclearDocsConfig:
    working_dir: Path
    input_dir: Path
    report_dir: Path
    mode: str
    top_k: int
    chunk_top_k: int
    answer: bool
    write_report: bool
    max_items: int


@dataclass(frozen=True)
class VisualAsset:
    kind: str
    visual_id: str
    format: str
    path: str
    resolved_path: Path | None


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean value, got {raw!r}")


def _env_path(name: str, default: Path) -> Path:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    return Path(raw).expanduser()


def _load_dotenv_if_available() -> None:
    from dotenv import load_dotenv

    load_dotenv(dotenv_path=Path.cwd() / ".env", override=False)


def load_nuclear_docs_config(
    *,
    working_dir: Path | str | None = None,
    input_dir: Path | str | None = None,
    report_dir: Path | str | None = None,
    mode: str | None = None,
    top_k: int | None = None,
    chunk_top_k: int | None = None,
    answer: bool | None = None,
    write_report: bool | None = None,
    max_items: int | None = None,
) -> NuclearDocsConfig:
    return NuclearDocsConfig(
        working_dir=Path(
            working_dir
            if working_dir is not None
            else _env_path(
                "NUCLEAR_WORKING_DIR",
                _env_path("WORKING_DIR", DEFAULT_WORKING_DIR),
            )
        ).expanduser(),
        input_dir=Path(
            input_dir
            if input_dir is not None
            else _env_path("NUCLEAR_INPUT_DIR", DEFAULT_INPUT_DIR)
        ).expanduser(),
        report_dir=Path(
            report_dir
            if report_dir is not None
            else _env_path(
                "NUCLEAR_REPORT_DIR",
                DEFAULT_REPORT_DIR,
            )
        ).expanduser(),
        mode=mode or os.getenv("NUCLEAR_DEFAULT_MODE", "hybrid"),
        top_k=(
            int(top_k)
            if top_k is not None
            else int(os.getenv("NUCLEAR_DEFAULT_TOP_K", "60"))
        ),
        chunk_top_k=(
            int(chunk_top_k)
            if chunk_top_k is not None
            else int(os.getenv("NUCLEAR_DEFAULT_CHUNK_TOP_K", "20"))
        ),
        answer=(
            bool(answer)
            if answer is not None
            else _env_bool("NUCLEAR_DEFAULT_ANSWER", False)
        ),
        write_report=(
            bool(write_report)
            if write_report is not None
            else _env_bool("NUCLEAR_WRITE_REPORT", True)
        ),
        max_items=(
            int(max_items)
            if max_items is not None
            else int(os.getenv("NUCLEAR_MAX_ITEMS", "8"))
        ),
    )


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def _load_text_chunks(working_dir: Path) -> dict[str, Any]:
    cache_key = str(working_dir.resolve())
    cached = _TEXT_CHUNKS_CACHE.get(cache_key)
    if cached is not None:
        return cached

    path = working_dir / "kv_store_text_chunks.json"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        _TEXT_CHUNKS_CACHE[cache_key] = json.load(fh)
    return _TEXT_CHUNKS_CACHE[cache_key]


def _dedupe_tokens(text: str) -> list[str]:
    tokens = re.findall(r"\d+(?:\.\d+)+|[A-Za-z]+|[\u4e00-\u9fff]{2,}", text)
    seen: set[str] = set()
    ordered: list[str] = []
    for token in tokens:
        if token in seen:
            continue
        seen.add(token)
        ordered.append(token)
    return ordered


def _augment_query(query: str) -> str:
    hints: list[str] = []

    if re.search(r"10\.4\.5(?:\.\d+)?", query):
        hints.extend(
            [
                "循环水系统",
                "CRF",
                "主控室",
                "DCS",
                "流量开关",
                "联锁",
                "循环水泵",
            ]
        )
    if "测量仪表" in query or "仪表" in query:
        hints.extend(["测量仪表", "主控室", "DCS", "流量开关"])
    if "循环水" in query:
        hints.extend(["循环水系统", "CRF", "循环水泵", "主控室"])
    if "测量仪表的要求" in query:
        hints.extend(["系统控制功能要求", "仪控失效分析", "I/O 清单"])
    if _looks_like_image_query(query):
        hints.extend(["总图", "流程图", "图 1", "图1", "图示", "示意图"])

    if not hints:
        return query

    merged = []
    seen: set[str] = set()
    for item in [query, *hints]:
        if item not in seen:
            merged.append(item)
            seen.add(item)
    return " ".join(merged)


def _normalize_query_fragment(text: str, *, limit: int | None = None) -> str:
    compact = " ".join(text.split())
    if limit is not None and len(compact) > limit:
        return compact[: limit - 3].rstrip() + "..."
    return compact


def build_retrieval_query(
    query: str,
    *,
    priority_text: str | None = None,
    priority_terms: list[str] | None = None,
) -> str:
    """Build a retrieval query that prefers exact source overlap."""

    parts: list[str] = [_augment_query(query)]
    if priority_text:
        parts.append(
            "原文优先："
            + _normalize_query_fragment(priority_text, limit=220)
        )
    if priority_terms:
        parts.extend(term for term in priority_terms if term)
    parts.append(
        "请优先返回与原文表述完全一致或高度一致的片段，"
        "把命中章节名、系统名、缩写、编号和连续原句的chunk排在前面。"
    )

    merged: list[str] = []
    seen: set[str] = set()
    for part in parts:
        part = part.strip()
        if not part or part in seen:
            continue
        seen.add(part)
        merged.append(part)
    return " ".join(merged)


def _looks_like_image_query(query: str) -> bool:
    return bool(
        re.search(
            r"(图片|总图|流程图|示意图|图\s*\d+|图\d+)",
            query,
        )
    )


def _chunk_source_kind(chunk: dict[str, Any]) -> str:
    chunk_id = str(chunk.get("chunk_id") or chunk.get("_id") or "")
    if "-mm-drawing-" in chunk_id:
        return "drawing"
    if "-mm-table-" in chunk_id:
        return "table"

    sidecar = chunk.get("sidecar")
    if isinstance(sidecar, dict):
        kind = sidecar.get("type")
        if kind:
            return str(kind)
    content = str(chunk.get("content", ""))
    if "<drawing id=" in content:
        return "drawing"
    if "<table id=" in content:
        return "table"
    return "text"


def _score_chunk(query: str, chunk: dict[str, Any]) -> int:
    content = str(chunk.get("content", ""))
    file_path = str(chunk.get("file_path", ""))
    haystack = f"{file_path}\n{content}"
    score = 0

    query_terms = _dedupe_tokens(query)
    for term in query_terms:
        if len(term) < 2:
            continue
        hits = haystack.count(term)
        if hits:
            score += hits * (20 + len(term) * 4)

    if "10.4.5" in query and "10.4.5" in content:
        score += 500
    if "10.4.5" in query and "10.4.5" in file_path:
        score += 200
    if "循环水" in query and ("CRF" in haystack or "循环水系统" in haystack):
        score += 250
    if "测量仪表" in query and any(
        term in haystack for term in ("主控室", "DCS", "流量开关", "联锁", "仪表和控制")
    ):
        score += 120
    if "测量仪表的要求" in query and "仪表和控制" in haystack:
        score += 160
    if "不适用" in query and "不适用" in haystack:
        score += 900
    if _looks_like_image_query(query):
        source_kind = _chunk_source_kind(chunk)
        if source_kind == "drawing":
            score += 650
        if "[Image Name]" in content or "[Image Type]" in content:
            score += 160
        if any(token in haystack for token in ("图 1", "总图", "流程图", "示意图")):
            score += 90

    return score


def _lexical_candidates(working_dir: Path, query: str, *, limit: int = 5) -> list[dict[str, Any]]:
    chunks = _load_text_chunks(working_dir)
    scored: list[tuple[int, str, dict[str, Any]]] = []
    for chunk_id, chunk in chunks.items():
        score = _score_chunk(query, chunk)
        if score <= 0:
            continue
        scored.append((score, chunk_id, chunk))

    scored.sort(key=lambda item: (-item[0], item[1]))
    results: list[dict[str, Any]] = []
    for rank, (score, chunk_id, chunk) in enumerate(scored[:limit], start=1):
        results.append(
            {
                "content": chunk.get("content", ""),
                "file_path": chunk.get("file_path", ""),
                "reference_id": f"lexical:{rank}",
                "chunk_id": chunk_id,
                "score": score,
            }
        )
    return results


def _merge_chunks(primary: list[dict[str, Any]], secondary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    for chunk in [*secondary, *primary]:
        key = (str(chunk.get("file_path", "")), str(chunk.get("content", "")))
        if key in seen:
            continue
        seen.add(key)
        merged.append(chunk)
    return merged


def _split_source_paths(file_path: Any) -> list[str]:
    return [
        item.strip()
        for item in str(file_path or "").split("<SEP>")
        if item and item.strip()
    ]


def _visual_tag_attrs(raw_attrs: str) -> dict[str, str]:
    attrs: dict[str, str] = {}
    for match in _ATTR_RE.finditer(raw_attrs):
        attrs[match.group("name").lower()] = html.unescape(match.group("value"))
    return attrs


def _safe_resolve(path: Path, allowed_roots: list[Path]) -> Path | None:
    try:
        resolved = path.resolve()
    except OSError:
        return None
    for root in allowed_roots:
        try:
            resolved.relative_to(root)
        except ValueError:
            continue
        return resolved if resolved.is_file() else None
    return None


def _candidate_visual_dirs(input_dir: Path, source_paths: list[str]) -> list[Path]:
    parsed_root = input_dir / "__parsed__"
    candidates: list[Path] = []
    for source in source_paths:
        source_path = Path(source)
        names = [source, source_path.name]
        for name in names:
            if not name:
                continue
            candidates.extend(
                [
                    parsed_root / f"{name}.parsed",
                    parsed_root / f"{name}.mineru_raw",
                    parsed_root / name,
                ]
            )
    candidates.extend([parsed_root, input_dir])

    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        unique.append(candidate)
    return unique


def _find_visual_path(
    *,
    input_dir: Path,
    source_paths: list[str],
    visual_path: str,
) -> Path | None:
    if not visual_path:
        return None

    input_root = input_dir.resolve()
    parsed_root = (input_dir / "__parsed__").resolve()
    allowed_roots = [input_root, parsed_root]
    raw_path = Path(visual_path)

    if raw_path.is_absolute():
        return _safe_resolve(raw_path, allowed_roots)

    for candidate_dir in _candidate_visual_dirs(input_dir, source_paths):
        resolved = _safe_resolve(candidate_dir / raw_path, allowed_roots)
        if resolved is not None:
            return resolved

    filename = raw_path.name
    if not filename:
        return None
    for candidate_dir in _candidate_visual_dirs(input_dir, source_paths):
        if not candidate_dir.exists():
            continue
        for match in candidate_dir.rglob(filename):
            resolved = _safe_resolve(match, allowed_roots)
            if resolved is not None:
                return resolved
    return None


def _extract_visual_assets(chunk: dict[str, Any], *, input_dir: Path) -> list[VisualAsset]:
    content = str(chunk.get("content", ""))
    source_paths = _split_source_paths(chunk.get("file_path"))
    assets: list[VisualAsset] = []
    seen: set[tuple[str, str]] = set()

    for match in _VISUAL_TAG_RE.finditer(content):
        attrs = _visual_tag_attrs(match.group("attrs"))
        visual_path = attrs.get("path", "")
        if not visual_path:
            continue
        visual_id = attrs.get("id", "")
        kind = match.group("tag").lower()
        key = (visual_id, visual_path)
        if key in seen:
            continue
        seen.add(key)
        assets.append(
            VisualAsset(
                kind=kind,
                visual_id=visual_id,
                format=attrs.get("format", ""),
                path=visual_path,
                resolved_path=_find_visual_path(
                    input_dir=input_dir,
                    source_paths=source_paths,
                    visual_path=visual_path,
                ),
            )
        )
    return assets


def _strip_visual_tags(content: Any) -> str:
    def replace(match: re.Match[str]) -> str:
        attrs = _visual_tag_attrs(match.group("attrs"))
        return "" if attrs.get("path") else match.group(0)

    return _VISUAL_TAG_RE.sub(replace, str(content or "")).strip()


def _public_chunk(
    chunk: dict[str, Any],
    *,
    index: int,
    input_dir: Path,
    asset_urls: dict[Path, str],
) -> dict[str, Any]:
    visuals = []
    for asset in _extract_visual_assets(chunk, input_dir=input_dir):
        url = None
        if asset.resolved_path is not None:
            url = asset_urls.get(asset.resolved_path)
        visuals.append(
            {
                "kind": asset.kind,
                "id": asset.visual_id,
                "format": asset.format,
                "path": asset.path,
                "url": url,
                "available": url is not None,
            }
        )

    return {
        "rank": index,
        "chunk_id": chunk.get("chunk_id") or chunk.get("_id") or "",
        "source_kind": _chunk_source_kind(chunk),
        "file_path": chunk.get("file_path") or "",
        "reference_id": chunk.get("reference_id") or "",
        "score": chunk.get("score"),
        "tokens": chunk.get("tokens"),
        "heading": chunk.get("heading"),
        "content": _strip_visual_tags(chunk.get("content")),
        "raw_content": chunk.get("content") or "",
        "visuals": visuals,
    }


def _register_visual_assets(
    chunks: list[dict[str, Any]],
    *,
    input_dir: Path,
    registry: dict[str, Path],
) -> dict[Path, str]:
    asset_urls: dict[Path, str] = {}
    for chunk in chunks:
        for asset in _extract_visual_assets(chunk, input_dir=input_dir):
            if asset.resolved_path is None:
                continue
            digest = hashlib.sha256(str(asset.resolved_path).encode("utf-8")).hexdigest()[:20]
            registry[digest] = asset.resolved_path
            asset_urls[asset.resolved_path] = f"/api/assets/{digest}"
    return asset_urls


def _public_retrieval_payload(
    *,
    question: str,
    config: NuclearDocsConfig,
    result: dict[str, Any],
    registry: dict[str, Path],
    report_path: Path | None = None,
    answer_text: str | None = None,
) -> dict[str, Any]:
    data = result.get("data") or {}
    chunks = data.get("chunks") or []
    public_chunks = [
        _public_chunk(
            raw_chunk,
            index=index,
            input_dir=config.input_dir.resolve(),
            asset_urls={},
        )
        for index, raw_chunk in enumerate(chunks, start=1)
    ]
    asset_urls = _register_visual_assets(
        chunks,
        input_dir=config.input_dir.resolve(),
        registry=registry,
    )
    for public_chunk in public_chunks:
        source_chunk = chunks[public_chunk["rank"] - 1]
        visuals = []
        for asset in _extract_visual_assets(
            source_chunk,
            input_dir=config.input_dir.resolve(),
        ):
            url = None
            if asset.resolved_path is not None:
                url = asset_urls.get(asset.resolved_path)
            visuals.append(
                {
                    "kind": asset.kind,
                    "id": asset.visual_id,
                    "format": asset.format,
                    "path": asset.path,
                    "url": url,
                    "available": url is not None,
                }
            )
        public_chunk["visuals"] = visuals

    metadata = result.get("metadata") or {}
    processing_info = metadata.get("processing_info") or {}

    payload: dict[str, Any] = {
        "question": question,
        "config": {
            "working_dir": str(config.working_dir.resolve()),
            "input_dir": str(config.input_dir.resolve()),
            "report_dir": str(config.report_dir.resolve()),
            "mode": config.mode,
            "top_k": config.top_k,
            "chunk_top_k": config.chunk_top_k,
            "answer": config.answer,
            "write_report": config.write_report,
            "max_items": config.max_items,
        },
        "summary": {
            "entities": len(data.get("entities") or []),
            "relationships": len(data.get("relationships") or []),
            "chunks": len(chunks),
            "references": len(data.get("references") or []),
            "visuals": sum(len(chunk.get("visuals") or []) for chunk in public_chunks),
            "processing_info": processing_info,
            "lexical_boost": metadata.get("lexical_boost") or {},
        },
        "chunks": public_chunks,
        "entities": data.get("entities") or [],
        "relationships": data.get("relationships") or [],
        "references": data.get("references") or [],
        "metadata": metadata,
    }
    if report_path is not None:
        payload["report_path"] = str(report_path)
    if answer_text is not None:
        payload["answer_text"] = answer_text
    return payload


def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        value = value.model_dump()
    elif hasattr(value, "dict") and callable(value.dict):
        value = value.dict()

    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, set):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _graph_display_name(node: dict[str, Any]) -> str:
    properties = node.get("properties") or {}
    labels = node.get("labels") or []
    primary = str(properties.get("entity_name") or properties.get("name") or "")
    if primary:
        return primary
    if labels:
        return str(labels[0])
    return str(node.get("id") or "")


def _public_graph_payload(
    graph: Any,
    *,
    label: str,
    max_depth: int,
    max_nodes: int,
) -> dict[str, Any]:
    raw = _jsonable(graph)
    nodes = raw.get("nodes") or []
    edges = raw.get("edges") or []

    degree_map: dict[str, int] = {}
    for edge in edges:
        source = str(edge.get("source", ""))
        target = str(edge.get("target", ""))
        if source:
            degree_map[source] = degree_map.get(source, 0) + 1
        if target:
            degree_map[target] = degree_map.get(target, 0) + 1

    public_nodes: list[dict[str, Any]] = []
    for node in nodes:
        node_id = str(node.get("id") or "")
        properties = node.get("properties") or {}
        labels = [str(item) for item in (node.get("labels") or []) if item]
        public_nodes.append(
            {
                "id": node_id,
                "labels": labels,
                "label": _graph_display_name(node),
                "group": str(
                    properties.get("entity_type")
                    or (labels[0] if labels else "")
                    or "entity"
                ),
                "degree": degree_map.get(node_id, 0),
                "properties": properties,
            }
        )

    public_edges: list[dict[str, Any]] = []
    for edge in edges:
        source = str(edge.get("source") or "")
        target = str(edge.get("target") or "")
        public_edges.append(
            {
                "id": str(edge.get("id") or f"{source}-{target}"),
                "source": source,
                "target": target,
                "type": edge.get("type"),
                "properties": edge.get("properties") or {},
            }
        )

    return {
        "label": label,
        "max_depth": max_depth,
        "max_nodes": max_nodes,
        "summary": {
            "nodes": len(public_nodes),
            "edges": len(public_edges),
            "is_truncated": bool(raw.get("is_truncated")),
        },
        "nodes": public_nodes,
        "edges": public_edges,
    }


def _sanitize_filename(text: str, *, default: str = "query") -> str:
    cleaned = re.sub(r"[^\w\u4e00-\u9fff.-]+", "_", text.strip())
    cleaned = cleaned.strip("._")
    return cleaned or default


def _markdown_escape(text: Any) -> str:
    value = "" if text is None else str(text)
    return value.replace("\\", "\\\\").replace("|", "\\|").replace("\r\n", "\n")


def _write_query_report(
    *,
    question: str,
    result: dict[str, Any],
    output_dir: Path,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = result.get("metadata") or {}
    mode = metadata.get("query_mode", "unknown")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{stamp}-{mode}-{_sanitize_filename(question)[:60]}.md"
    path = output_dir / name

    data = result.get("data") or {}
    entities = data.get("entities") or []
    relationships = data.get("relationships") or []
    chunks = data.get("chunks") or []
    references = data.get("references") or []

    lines: list[str] = []
    lines.append("# LightRAG Query Report\n")
    lines.append(f"- Question: {_markdown_escape(question)}")
    lines.append(f"- Query mode: {_markdown_escape(mode)}")
    if metadata.get("lexical_boost"):
        lexical_boost = metadata["lexical_boost"]
        lines.append(
            f"- Lexical boost query: {_markdown_escape(lexical_boost.get('query'))}"
        )
        lines.append(
            f"- Added chunks: {_markdown_escape(lexical_boost.get('added_chunks'))}"
        )
    lines.append("")

    lines.append("## Metadata")
    lines.append("```json")
    lines.append(json.dumps(metadata, ensure_ascii=False, indent=2))
    lines.append("```")
    lines.append("")

    lines.append(f"## Entities ({len(entities)})")
    if entities:
        for index, entity in enumerate(entities, start=1):
            lines.append(f"### Entity {index}")
            lines.append(f"- entity_name: {_markdown_escape(entity.get('entity_name'))}")
            lines.append(f"- entity_type: {_markdown_escape(entity.get('entity_type'))}")
            lines.append(f"- file_path: {_markdown_escape(entity.get('file_path'))}")
            lines.append(f"- reference_id: {_markdown_escape(entity.get('reference_id'))}")
            lines.append("- description:")
            lines.append("```text")
            lines.append(_markdown_escape(entity.get("description")))
            lines.append("```")
            lines.append("")
    else:
        lines.append("_None_")
        lines.append("")

    lines.append(f"## Relationships ({len(relationships)})")
    if relationships:
        for index, relation in enumerate(relationships, start=1):
            lines.append(f"### Relation {index}")
            lines.append(f"- src_id: {_markdown_escape(relation.get('src_id'))}")
            lines.append(f"- tgt_id: {_markdown_escape(relation.get('tgt_id'))}")
            lines.append(f"- file_path: {_markdown_escape(relation.get('file_path'))}")
            lines.append(f"- reference_id: {_markdown_escape(relation.get('reference_id'))}")
            lines.append(f"- keywords: {_markdown_escape(relation.get('keywords'))}")
            lines.append("- description:")
            lines.append("```text")
            lines.append(_markdown_escape(relation.get("description")))
            lines.append("```")
            lines.append("")
    else:
        lines.append("_None_")
        lines.append("")

    lines.append(f"## Chunks ({len(chunks)})")
    if chunks:
        for index, chunk in enumerate(chunks, start=1):
            lines.append(f"### Chunk {index}")
            lines.append(f"- file_path: {_markdown_escape(chunk.get('file_path'))}")
            lines.append(f"- reference_id: {_markdown_escape(chunk.get('reference_id'))}")
            lines.append(f"- chunk_id: {_markdown_escape(chunk.get('chunk_id'))}")
            lines.append(f"- source_kind: {_markdown_escape(_chunk_source_kind(chunk))}")
            if "score" in chunk:
                lines.append(f"- score: {_markdown_escape(chunk.get('score'))}")
            lines.append("- content:")
            lines.append("```text")
            lines.append(_markdown_escape(chunk.get("content")))
            lines.append("```")
            lines.append("")
    else:
        lines.append("_None_")
        lines.append("")

    lines.append(f"## References ({len(references)})")
    if references:
        for index, reference in enumerate(references, start=1):
            lines.append(f"- [{index}] {_markdown_escape(reference.get('file_path'))}")
            if reference.get("reference_id"):
                lines.append(f"  - reference_id: {_markdown_escape(reference.get('reference_id'))}")
    else:
        lines.append("_None_")
    lines.append("")

    lines.append("## Raw Result")
    lines.append("```json")
    lines.append(json.dumps(result, ensure_ascii=False, indent=2))
    lines.append("```")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


async def llm_model_func(
    prompt: str,
    system_prompt: str | None = None,
    history_messages: list[dict[str, Any]] | None = None,
    **kwargs: Any,
) -> str:
    """Call the OpenAI-compatible endpoint configured via environment variables."""
    from lightrag.llm.openai import openai_complete_if_cache

    # LightRAG passes internal cache/control kwargs such as ``hashing_kv``;
    # openai_complete_if_cache accepts and uses them, so keep them intact.
    model = kwargs.pop("model", None) or os.getenv(
        "QUERY_LLM_MODEL", os.getenv("LLM_MODEL", "gpt-4o-mini")
    )
    base_url = kwargs.pop("base_url", None) or os.getenv(
        "QUERY_LLM_BINDING_HOST", os.getenv("LLM_BINDING_HOST", "")
    )
    api_key = kwargs.pop("api_key", None) or os.getenv(
        "QUERY_LLM_BINDING_API_KEY",
        os.getenv("LLM_BINDING_API_KEY") or os.getenv("OPENAI_API_KEY"),
    )

    if not api_key:
        raise RuntimeError(
            "No LLM API key found. Set LLM_BINDING_API_KEY (or OPENAI_API_KEY) in .env."
        )

    return await openai_complete_if_cache(
        model=model,
        prompt=prompt,
        system_prompt=system_prompt,
        history_messages=history_messages or [],
        base_url=base_url or None,
        api_key=api_key,
        **kwargs,
    )


def build_embedding_func() -> EmbeddingFunc:
    """Build an embedding function compatible with the persisted vectors."""
    from lightrag.llm.openai import openai_embed

    model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")
    dimension = _env_int("EMBEDDING_DIM", 3072)
    token_limit = _env_int("EMBEDDING_TOKEN_LIMIT", 8192)
    base_url = os.getenv("EMBEDDING_BINDING_HOST", "")
    api_key = os.getenv("EMBEDDING_BINDING_API_KEY") or os.getenv(
        "OPENAI_API_KEY"
    )

    if not api_key:
        raise RuntimeError(
            "No embedding API key found. Set EMBEDDING_BINDING_API_KEY "
            "(or OPENAI_API_KEY) in .env."
        )

    # openai_embed is already decorated with EmbeddingFunc.  Use .func here
    # and wrap it once with the dimension recorded by this existing index.
    return EmbeddingFunc(
        embedding_dim=dimension,
        max_token_size=token_limit,
        send_dimensions=_env_bool("EMBEDDING_SEND_DIM", False),
        model_name=model,
        supports_asymmetric=True,
        func=partial(
            openai_embed.func,
            model=model,
            base_url=base_url or None,
            api_key=api_key,
        ),
    )


async def create_rag(working_dir: Path) -> LightRAG:
    storage_names = {
        "kv": os.getenv("LIGHTRAG_KV_STORAGE", "JsonKVStorage"),
        "vector": os.getenv("LIGHTRAG_VECTOR_STORAGE", "NanoVectorDBStorage"),
        "graph": os.getenv("LIGHTRAG_GRAPH_STORAGE", "NetworkXStorage"),
        "doc_status": os.getenv(
            "LIGHTRAG_DOC_STATUS_STORAGE", "JsonDocStatusStorage"
        ),
    }
    file_backends = {
        "JsonKVStorage",
        "NanoVectorDBStorage",
        "NetworkXStorage",
        "JsonDocStatusStorage",
        "FaissVectorDBStorage",
    }
    if not working_dir.exists() and file_backends.intersection(storage_names.values()):
        raise FileNotFoundError(
            f"LightRAG storage does not exist: {working_dir}\n"
            "Check --working-dir/NUCLEAR_WORKING_DIR or parse/insert the documents first."
        )

    rag = LightRAG(
        working_dir=str(working_dir),
        workspace=os.getenv("WORKSPACE", ""),
        kv_storage=storage_names["kv"],
        vector_storage=storage_names["vector"],
        graph_storage=storage_names["graph"],
        doc_status_storage=storage_names["doc_status"],
        llm_model_func=llm_model_func,
        embedding_func=build_embedding_func(),
        llm_model_name=os.getenv("LLM_MODEL", "gpt-4o-mini"),
    )
    # Required before querying persisted storages.
    await rag.initialize_storages()
    return rag


def _run_sync(coro: Coroutine[Any, Any, Any]) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    result: list[Any] = []
    error: list[BaseException] = []

    def _runner() -> None:
        try:
            result.append(asyncio.run(coro))
        except BaseException as exc:  # pragma: no cover - surfaced to caller
            error.append(exc)

    thread = threading.Thread(target=_runner, daemon=True)
    thread.start()
    thread.join()
    if error:
        raise error[0]
    return result[0]


def _shorten(value: Any, limit: int = 240) -> str:
    text = "" if value is None else str(value)
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _print_retrieval_results(result: dict[str, Any], *, max_items: int = 8) -> None:
    """Render structured retrieval results as terminal UI tables."""

    data = result.get("data") or {}
    metadata = result.get("metadata") or {}
    entities = data.get("entities") or []
    relationships = data.get("relationships") or []
    chunks = data.get("chunks") or []
    references = data.get("references") or []

    summary = Text()
    summary.append(f"实体 {len(entities)}", style="bold cyan")
    summary.append("   •   ")
    summary.append(f"关系 {len(relationships)}", style="bold magenta")
    summary.append("   •   ")
    summary.append(f"文本块 {len(chunks)}", style="bold green")
    summary.append("   •   ")
    summary.append(f"来源 {len(references)}", style="bold yellow")
    if metadata.get("query_mode"):
        summary.append(f"\n检索模式：{metadata['query_mode']}", style="dim")

    processing_info = metadata.get("processing_info") or {}
    if processing_info:
        summary.append(
            "\n候选统计："
            f"实体 {processing_info.get('total_entities_found', '?')} → "
            f"{processing_info.get('entities_after_truncation', '?')}，"
            f"关系 {processing_info.get('total_relations_found', '?')} → "
            f"{processing_info.get('relations_after_truncation', '?')}",
            style="dim",
        )
    CONSOLE.print(Panel(summary, title="[bold]检索概览[/bold]", border_style="blue"))

    if entities:
        table = Table(
            title="检索实体",
            box=box.ROUNDED,
            header_style="bold cyan",
            show_lines=True,
            expand=True,
        )
        table.add_column("#", justify="right", width=3)
        table.add_column("实体", ratio=2)
        table.add_column("类型", ratio=1)
        table.add_column("描述", ratio=5)
        table.add_column("来源 / 引用", ratio=3)
        for index, entity in enumerate(entities[:max_items], start=1):
            name = entity.get("entity_name", "未知实体")
            entity_type = entity.get("entity_type", "")
            source = _shorten(entity.get("file_path"), 100)
            reference = _shorten(entity.get("reference_id"), 40)
            source_ref = source
            if reference:
                source_ref += ("\n" if source_ref else "") + f"[dim]{reference}[/dim]"
            table.add_row(
                str(index),
                str(name),
                str(entity_type or "-"),
                _shorten(entity.get("description"), 300),
                source_ref or "-",
            )
        CONSOLE.print(table)
    else:
        CONSOLE.print(
            Panel(
                "当前检索模式没有返回实体；naive 模式属于正常情况。",
                title="检索实体",
                border_style="dim",
            )
        )

    if relationships:
        table = Table(
            title="检索关系",
            box=box.ROUNDED,
            header_style="bold magenta",
            show_lines=True,
            expand=True,
        )
        table.add_column("#", justify="right", width=3)
        table.add_column("源实体", ratio=2)
        table.add_column("目标实体", ratio=2)
        table.add_column("关键词 / 描述", ratio=5)
        table.add_column("来源 / 引用", ratio=3)
        for index, relation in enumerate(relationships[:max_items], start=1):
            source = relation.get("src_id", "未知")
            target = relation.get("tgt_id", "未知")
            keywords = _shorten(relation.get("keywords"), 120)
            description = _shorten(relation.get("description"), 260)
            detail = f"[bold]关键词：[/bold]{keywords}\n{description}" if keywords else description
            file_path = _shorten(relation.get("file_path"), 100)
            reference = _shorten(relation.get("reference_id"), 40)
            source_ref = file_path
            if reference:
                source_ref += ("\n" if source_ref else "") + f"[dim]{reference}[/dim]"
            table.add_row(
                str(index), str(source), str(target), detail, source_ref or "-"
            )
        CONSOLE.print(table)
    else:
        CONSOLE.print(
            Panel(
                "当前检索模式没有返回关系；naive 模式属于正常情况。",
                title="检索关系",
                border_style="dim",
            )
        )

    if chunks:
        table = Table(
            title="命中文本块",
            box=box.ROUNDED,
            header_style="bold green",
            show_lines=True,
            expand=True,
        )
        table.add_column("#", justify="right", width=3)
        table.add_column("内容", ratio=7)
        table.add_column("来源 / 引用", ratio=3)
        for index, chunk in enumerate(chunks[:max_items], start=1):
            file_path = _shorten(chunk.get("file_path"), 100)
            reference = _shorten(chunk.get("reference_id"), 40)
            source_ref = file_path
            if reference:
                source_ref += ("\n" if source_ref else "") + f"[dim]{reference}[/dim]"
            table.add_row(
                str(index), _shorten(chunk.get("content"), 440), source_ref or "-"
            )
        CONSOLE.print(table)
    else:
        CONSOLE.print(Panel("没有返回文本块。", title="命中文本块", border_style="dim"))

    hidden_entities = max(0, len(entities) - max_items)
    hidden_relationships = max(0, len(relationships) - max_items)
    hidden_chunks = max(0, len(chunks) - max_items)
    if hidden_entities or hidden_relationships or hidden_chunks:
        CONSOLE.print(
            f"\n仅展示前 {max_items} 条；未展示：实体 {hidden_entities}、"
            f"关系 {hidden_relationships}、文本块 {hidden_chunks}。",
            style="dim",
        )


def _print_answer(answer: str) -> None:
    CONSOLE.print(
        Panel(
            answer,
            title="[bold green]答案[/bold green]",
            border_style="green",
            padding=(1, 2),
        )
    )


async def ask_once(
    rag: LightRAG,
    question: str,
    *,
    mode: str,
    top_k: int,
    chunk_top_k: int,
    generate_answer: bool = False,
    priority_text: str | None = None,
    priority_terms: list[str] | None = None,
) -> dict[str, Any]:
    """Retrieve context and optionally generate an answer.

    Retrieval is the default. Answer generation is optional because this
    script is primarily for checking retrieval precision.
    """

    retrieval_query = build_retrieval_query(
        question,
        priority_text=priority_text,
        priority_terms=priority_terms,
    )
    param = QueryParam(
        mode=mode,
        top_k=top_k,
        chunk_top_k=chunk_top_k,
        stream=False,
        enable_rerank=False,
        user_prompt=(
            "请只返回与问题最直接相关的原文依据，优先给出与查询中章节名、"
            "系统名、缩写、编号和连续原句高度一致的片段；如果有多个候选，"
            "把最贴近原文表述的chunk排在前面；如果现有资料无法确定，请"
            "明确说明，不要臆测。"
        ),
    )

    if generate_answer:
        result = await rag.aquery_llm(retrieval_query, param=param)
    else:
        result = await rag.aquery_data(retrieval_query, param=param)

    lexical = _lexical_candidates(Path(rag.working_dir), retrieval_query, limit=5)
    data = result.setdefault("data", {})
    data["chunks"] = _merge_chunks(data.get("chunks") or [], lexical)
    metadata = result.setdefault("metadata", {})
    metadata["lexical_boost"] = {
        "query": retrieval_query,
        "added_chunks": len(lexical),
    }
    return result


async def aask_nuclear_docs(
    question: str,
    *,
    working_dir: Path | str | None = None,
    input_dir: Path | str | None = None,
    report_dir: Path | str | None = None,
    mode: str | None = None,
    top_k: int | None = None,
    chunk_top_k: int | None = None,
    answer: bool | None = None,
    write_report: bool | None = None,
    max_items: int | None = None,
) -> dict[str, Any]:
    config = load_nuclear_docs_config(
        working_dir=working_dir,
        input_dir=input_dir,
        report_dir=report_dir,
        mode=mode,
        top_k=top_k,
        chunk_top_k=chunk_top_k,
        answer=answer,
        write_report=write_report,
        max_items=max_items,
    )
    rag = await create_rag(config.working_dir.resolve())
    try:
        result = await ask_once(
            rag,
            question,
            mode=config.mode,
            top_k=config.top_k,
            chunk_top_k=config.chunk_top_k,
            generate_answer=config.answer,
        )
        payload: dict[str, Any] = {
            "question": question,
            "config": {
                "working_dir": str(config.working_dir.resolve()),
                "input_dir": str(config.input_dir.resolve()),
                "report_dir": str(config.report_dir.resolve()),
                "mode": config.mode,
                "top_k": config.top_k,
                "chunk_top_k": config.chunk_top_k,
                "answer": config.answer,
                "write_report": config.write_report,
                "max_items": config.max_items,
            },
            "result": result,
        }
        if config.answer:
            payload["answer_text"] = await _answer_text(result)
        if config.write_report:
            payload["report_path"] = str(
                _write_query_report(
                    question=question,
                    result=result,
                    output_dir=config.report_dir.resolve(),
                )
            )
        return payload
    finally:
        await rag.finalize_storages()


def ask_nuclear_docs(
    question: str,
    *,
    working_dir: Path | str | None = None,
    input_dir: Path | str | None = None,
    report_dir: Path | str | None = None,
    mode: str | None = None,
    top_k: int | None = None,
    chunk_top_k: int | None = None,
    answer: bool | None = None,
    write_report: bool | None = None,
    max_items: int | None = None,
) -> str:
    """Agent-friendly synchronous wrapper that returns JSON."""

    payload = _run_sync(
        aask_nuclear_docs(
            question,
            working_dir=working_dir,
            input_dir=input_dir,
            report_dir=report_dir,
            mode=mode,
            top_k=top_k,
            chunk_top_k=chunk_top_k,
            answer=answer,
            write_report=write_report,
            max_items=max_items,
        )
    )
    return json.dumps(payload, ensure_ascii=False, default=str)


def get_agent_tools() -> dict[str, Any]:
    """Return tool callables for agent frameworks that want a registry."""

    return {"ask_nuclear_docs": ask_nuclear_docs}


async def _answer_text(result: dict[str, Any]) -> str:
    """Extract a non-streaming answer, tolerating a provider stream fallback."""

    llm_response = result.get("llm_response") or {}
    content = llm_response.get("content")
    if content is not None:
        return str(content)

    response_iterator = llm_response.get("response_iterator")
    if response_iterator is not None and inspect.isasyncgen(response_iterator):
        pieces: list[str] = []
        async for piece in response_iterator:
            pieces.append(str(piece))
        return "".join(pieces)
    return "未生成答案。"


DEFAULT_DEMO_HOST = "127.0.0.1"
DEFAULT_DEMO_PORT = 8787


class NuclearDocsDemoRuntime:
    """Own the shared LightRAG instance behind the demo HTTP server."""

    def __init__(self, config: NuclearDocsConfig) -> None:
        self.config = config
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.ready = threading.Event()
        self._shutdown = threading.Event()
        self._init_error: BaseException | None = None
        self._rag: LightRAG | None = None
        self._query_lock: asyncio.Lock | None = None
        self.asset_registry: dict[str, Path] = {}

    def start(self) -> None:
        self.thread.start()
        self.ready.wait()
        if self._init_error is not None:
            raise self._init_error

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.create_task(self._bootstrap())
        try:
            self.loop.run_forever()
        finally:
            pending = asyncio.all_tasks(self.loop)
            for task in pending:
                task.cancel()
            if pending:
                self.loop.run_until_complete(
                    asyncio.gather(*pending, return_exceptions=True)
                )
            self.loop.run_until_complete(self.loop.shutdown_asyncgens())
            self.loop.close()

    async def _bootstrap(self) -> None:
        try:
            self._query_lock = asyncio.Lock()
            self._rag = await create_rag(self.config.working_dir.resolve())
        except BaseException as exc:  # pragma: no cover - surfaced to caller
            self._init_error = exc
        finally:
            self.ready.set()
            if self._init_error is not None:
                self.loop.call_soon(self.loop.stop)

    async def _query(
        self,
        question: str,
        *,
        mode: str,
        top_k: int,
        chunk_top_k: int,
        answer: bool,
        write_report: bool,
        priority_text: str | None = None,
    ) -> dict[str, Any]:
        if self._rag is None or self._query_lock is None:
            raise RuntimeError("demo runtime is not ready")
        async with self._query_lock:
            result = await ask_once(
                self._rag,
                question,
                mode=mode,
                top_k=top_k,
                chunk_top_k=chunk_top_k,
                generate_answer=answer,
                priority_text=priority_text,
            )
            report_path = None
            if write_report:
                report_path = _write_query_report(
                    question=question,
                    result=result,
                    output_dir=self.config.report_dir.resolve(),
                )
            answer_text = await _answer_text(result) if answer else None
            return _public_retrieval_payload(
                question=question,
                config=self.config,
                result=result,
                registry=self.asset_registry,
                report_path=report_path,
                answer_text=answer_text,
            )

    def query(
        self,
        question: str,
        *,
        mode: str | None = None,
        top_k: int | None = None,
        chunk_top_k: int | None = None,
        answer: bool | None = None,
        write_report: bool | None = None,
        priority_text: str | None = None,
    ) -> dict[str, Any]:
        if not question.strip():
            raise ValueError("question is required")
        future = asyncio.run_coroutine_threadsafe(
            self._query(
                question.strip(),
                mode=mode or self.config.mode,
                top_k=top_k or self.config.top_k,
                chunk_top_k=chunk_top_k or self.config.chunk_top_k,
                answer=self.config.answer if answer is None else answer,
                write_report=self.config.write_report
                if write_report is None
                else write_report,
                priority_text=priority_text,
            ),
            self.loop,
        )
        return future.result()

    async def _popular_labels(self, limit: int) -> list[str]:
        if self._rag is None or self._query_lock is None:
            raise RuntimeError("demo runtime is not ready")
        async with self._query_lock:
            graph_storage = self._rag.chunk_entity_relation_graph
            return await graph_storage.get_popular_labels(limit)

    def popular_labels(self, *, limit: int = 40) -> list[str]:
        limit = max(1, min(int(limit), 200))
        future = asyncio.run_coroutine_threadsafe(
            self._popular_labels(limit),
            self.loop,
        )
        return future.result()

    async def _search_labels(self, query: str, limit: int) -> list[str]:
        if self._rag is None or self._query_lock is None:
            raise RuntimeError("demo runtime is not ready")
        async with self._query_lock:
            graph_storage = self._rag.chunk_entity_relation_graph
            if not query.strip():
                return await graph_storage.get_popular_labels(limit)
            return await graph_storage.search_labels(query.strip(), limit)

    def search_labels(self, *, query: str, limit: int = 20) -> list[str]:
        limit = max(1, min(int(limit), 100))
        future = asyncio.run_coroutine_threadsafe(
            self._search_labels(query, limit),
            self.loop,
        )
        return future.result()

    async def _knowledge_graph(
        self,
        *,
        label: str,
        max_depth: int,
        max_nodes: int,
    ) -> dict[str, Any]:
        if self._rag is None or self._query_lock is None:
            raise RuntimeError("demo runtime is not ready")
        async with self._query_lock:
            graph = await self._rag.get_knowledge_graph(
                node_label=label,
                max_depth=max_depth,
                max_nodes=max_nodes,
            )
            return _public_graph_payload(
                graph,
                label=label,
                max_depth=max_depth,
                max_nodes=max_nodes,
            )

    def knowledge_graph(
        self,
        *,
        label: str,
        max_depth: int = 2,
        max_nodes: int = 120,
    ) -> dict[str, Any]:
        label = label.strip() or "*"
        max_depth = max(1, min(int(max_depth), 6))
        max_nodes = max(1, min(int(max_nodes), 500))
        future = asyncio.run_coroutine_threadsafe(
            self._knowledge_graph(
                label=label,
                max_depth=max_depth,
                max_nodes=max_nodes,
            ),
            self.loop,
        )
        return future.result()

    def resolve_asset(self, asset_id: str) -> Path | None:
        path = self.asset_registry.get(asset_id)
        if path is None:
            return None
        return path if path.exists() else None

    def shutdown(self) -> None:
        if self._shutdown.is_set():
            return
        self._shutdown.set()

        async def _close() -> None:
            if self._rag is not None:
                await self._rag.finalize_storages()

        future = asyncio.run_coroutine_threadsafe(_close(), self.loop)
        try:
            future.result()
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(timeout=15)


class NuclearDocsDemoHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], runtime: NuclearDocsDemoRuntime):
        super().__init__(server_address, NuclearDocsDemoRequestHandler)
        self.runtime = runtime


class NuclearDocsDemoRequestHandler(BaseHTTPRequestHandler):
    server: NuclearDocsDemoHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
        CONSOLE.print(f"[demo] {self.address_string()} {format % args}")

    def _send_bytes(
        self,
        *,
        status: int,
        body: bytes,
        content_type: str,
        cache_control: str = "no-store",
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache_control)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, payload: Any, *, status: int = HTTPStatus.OK) -> None:
        self._send_bytes(
            status=status,
            body=json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"),
            content_type="application/json; charset=utf-8",
        )

    def _send_error_json(self, status: int, message: str) -> None:
        self._send_json({"error": message}, status=status)

    def _serve_index(self) -> None:
        if not DEMO_HTML_PATH.exists():
            self._send_error_json(HTTPStatus.NOT_FOUND, "demo HTML is missing")
            return
        html_text = DEMO_HTML_PATH.read_text(encoding="utf-8")
        self._send_bytes(
            status=HTTPStatus.OK,
            body=html_text.encode("utf-8"),
            content_type="text/html; charset=utf-8",
        )

    def _serve_config(self) -> None:
        config = self.server.runtime.config
        self._send_json(
            {
                "working_dir": str(config.working_dir.resolve()),
                "input_dir": str(config.input_dir.resolve()),
                "report_dir": str(config.report_dir.resolve()),
                "mode": config.mode,
                "top_k": config.top_k,
                "chunk_top_k": config.chunk_top_k,
                "answer": config.answer,
                "write_report": config.write_report,
                "max_items": config.max_items,
            }
        )

    def _serve_popular_labels(self) -> None:
        params = parse_qs(urlparse(self.path).query)
        limit = int((params.get("limit") or ["40"])[0])
        payload = self.server.runtime.popular_labels(limit=limit)
        self._send_json(payload)

    def _serve_search_labels(self) -> None:
        params = parse_qs(urlparse(self.path).query)
        query = (params.get("q") or [""])[0]
        limit = int((params.get("limit") or ["20"])[0])
        payload = self.server.runtime.search_labels(query=query, limit=limit)
        self._send_json(payload)

    def _serve_knowledge_graph(self) -> None:
        params = parse_qs(urlparse(self.path).query)
        label = (params.get("label") or ["*"])[0]
        max_depth = int((params.get("max_depth") or ["2"])[0])
        max_nodes = int((params.get("max_nodes") or ["120"])[0])
        payload = self.server.runtime.knowledge_graph(
            label=label,
            max_depth=max_depth,
            max_nodes=max_nodes,
        )
        self._send_json(payload)

    def _serve_asset(self, asset_id: str) -> None:
        path = self.server.runtime.resolve_asset(asset_id)
        if path is None:
            self._send_error_json(HTTPStatus.NOT_FOUND, "asset not found")
            return
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self._send_bytes(
            status=HTTPStatus.OK,
            body=path.read_bytes(),
            content_type=content_type,
            cache_control="public, max-age=3600",
        )

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path in {"/", "/index.html"}:
            self._serve_index()
            return
        if parsed.path == "/api/config":
            self._serve_config()
            return
        if parsed.path in {"/api/graph/labels/popular", "/api/graph/popular-labels"}:
            self._serve_popular_labels()
            return
        if parsed.path in {"/api/graph/labels/search", "/api/graph/search-labels"}:
            self._serve_search_labels()
            return
        if parsed.path in {"/api/graph", "/api/graphs"}:
            self._serve_knowledge_graph()
            return
        if parsed.path.startswith("/api/assets/"):
            asset_id = parsed.path.removeprefix("/api/assets/").strip("/")
            if not asset_id:
                self._send_error_json(HTTPStatus.BAD_REQUEST, "asset id is required")
                return
            self._serve_asset(unquote(asset_id))
            return
        self._send_error_json(HTTPStatus.NOT_FOUND, "not found")

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/api/query":
            self._send_error_json(HTTPStatus.NOT_FOUND, "not found")
            return
        try:
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            body = json.loads(raw.decode("utf-8") or "{}")
            payload = self.server.runtime.query(
                str(body.get("question", "")),
                mode=body.get("mode"),
                top_k=body.get("top_k"),
                chunk_top_k=body.get("chunk_top_k"),
                answer=body.get("answer"),
                write_report=body.get("write_report"),
                priority_text=body.get("priority_text"),
            )
        except json.JSONDecodeError:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "invalid JSON body")
            return
        except Exception as exc:  # pragma: no cover - server path
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc))
            return
        self._send_json(payload)


def serve_nuclear_docs_demo(
    *,
    working_dir: Path | str | None = None,
    input_dir: Path | str | None = None,
    report_dir: Path | str | None = None,
    mode: str | None = None,
    top_k: int | None = None,
    chunk_top_k: int | None = None,
    answer: bool | None = None,
    write_report: bool | None = None,
    max_items: int | None = None,
    host: str = DEFAULT_DEMO_HOST,
    port: int = DEFAULT_DEMO_PORT,
) -> None:
    _load_dotenv_if_available()
    config = load_nuclear_docs_config(
        working_dir=working_dir,
        input_dir=input_dir,
        report_dir=report_dir,
        mode=mode,
        top_k=top_k,
        chunk_top_k=chunk_top_k,
        answer=answer,
        write_report=write_report,
        max_items=max_items,
    )
    runtime = NuclearDocsDemoRuntime(config)
    runtime.start()
    server = NuclearDocsDemoHTTPServer((host, port), runtime)
    url = f"http://{host}:{port}"
    print(f"Demo server: {url}")
    print(f"Working dir: {config.working_dir.resolve()}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping demo server...")
    finally:
        server.server_close()
        runtime.shutdown()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ask questions against the existing nuclear_docs_2026 index."
    )
    parser.add_argument(
        "question",
        nargs="?",
        help="Ask one question and exit; omit it to enter interactive mode.",
    )
    parser.add_argument(
        "--working-dir",
        type=Path,
        default=None,
        help=f"LightRAG storage directory (default: {DEFAULT_WORKING_DIR})",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help=f"Parsed source directory for visual assets (default: {DEFAULT_INPUT_DIR})",
    )
    parser.add_argument(
        "--mode",
        choices=("hybrid", "mix", "local", "global", "naive"),
        default=None,
        help="Retrieval mode (default: hybrid).",
    )
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--chunk-top-k", type=int, default=None)
    parser.add_argument(
        "--answer",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="生成答案而不是只做检索诊断（默认只看检索结果）。",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=None,
        help=f"Write a full markdown report here (default: {DEFAULT_REPORT_DIR})",
    )
    parser.add_argument(
        "--write-report",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Write a markdown report (default: env-controlled).",
    )
    parser.add_argument(
        "--max-items",
        type=int,
        default=None,
        help="最多展示多少条实体、关系和文本块（默认：8）。",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="启动浏览器演示页面，而不是进入命令行问答。",
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_DEMO_HOST,
        help=f"Demo server host (default: {DEFAULT_DEMO_HOST}).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_DEMO_PORT,
        help=f"Demo server port (default: {DEFAULT_DEMO_PORT}).",
    )
    return parser.parse_args()


def _serve_from_args(args: argparse.Namespace) -> None:
    serve_nuclear_docs_demo(
        working_dir=args.working_dir,
        input_dir=args.input_dir,
        report_dir=args.report_dir,
        mode=args.mode,
        top_k=args.top_k,
        chunk_top_k=args.chunk_top_k,
        answer=args.answer,
        write_report=args.write_report,
        max_items=args.max_items,
        host=args.host,
        port=args.port,
    )


async def _amain_from_args(args: argparse.Namespace) -> None:
    config = load_nuclear_docs_config(
        working_dir=args.working_dir,
        input_dir=args.input_dir,
        report_dir=args.report_dir,
        mode=args.mode,
        top_k=args.top_k,
        chunk_top_k=args.chunk_top_k,
        answer=args.answer,
        write_report=args.write_report,
        max_items=args.max_items,
    )
    rag = await create_rag(config.working_dir.resolve())
    try:
        print(f"已打开索引：{config.working_dir.resolve()}")
        print(f"检索模式：{config.mode}（输入 exit / quit 退出）")

        if args.question:
            result = await ask_once(
                rag,
                args.question,
                mode=config.mode,
                top_k=config.top_k,
                chunk_top_k=config.chunk_top_k,
                generate_answer=config.answer,
            )
            _print_retrieval_results(result, max_items=config.max_items)
            if config.write_report:
                report_path = _write_query_report(
                    question=args.question,
                    result=result,
                    output_dir=config.report_dir,
                )
                print(f"检索报告已写入：{report_path}")
            if config.answer:
                _print_answer(await _answer_text(result))
            return

        while True:
            try:
                question = input("\n问题> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not question:
                continue
            if question.lower() in {"exit", "quit", "q"}:
                break
            try:
                result = await ask_once(
                    rag,
                    question,
                    mode=config.mode,
                    top_k=config.top_k,
                    chunk_top_k=config.chunk_top_k,
                    generate_answer=config.answer,
                )
                _print_retrieval_results(result, max_items=config.max_items)
                if config.write_report:
                    report_path = _write_query_report(
                        question=question,
                        result=result,
                        output_dir=config.report_dir,
                    )
                    print(f"检索报告已写入：{report_path}")
                if config.answer:
                    _print_answer(await _answer_text(result))
            except Exception as exc:
                print(f"\n查询失败：{type(exc).__name__}: {exc}")
    finally:
        await rag.finalize_storages()


async def main() -> None:
    _load_dotenv_if_available()
    args = parse_args()
    if args.serve:
        _serve_from_args(args)
        return
    await _amain_from_args(args)


def sync_main() -> None:
    try:
        _load_dotenv_if_available()
        args = parse_args()
        if args.serve:
            _serve_from_args(args)
            return
        asyncio.run(_amain_from_args(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    sync_main()
