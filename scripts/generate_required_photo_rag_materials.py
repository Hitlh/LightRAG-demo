#!/usr/bin/env python3
"""Generate RAG materials for the 9 images listed in required_photo.md."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lightrag.tools.ask_nuclear_docs import (  # noqa: E402
    _chunk_source_kind,
    _markdown_escape,
    ask_once,
    build_retrieval_query,
    create_rag,
    load_nuclear_docs_config,
)

WORKING_DIR = ROOT / "rag_storage" / "nuclear_docs_2026"
INPUTS_ROOT = ROOT / "inputs" / "nuclear_docs_2026" / "__parsed__"
SOURCE_MD = ROOT / "required_photo.md"
DEFAULT_OUTPUT_DIR = ROOT / "query_reports" / "required_photo_rag_materials"
SECTION_CHUNK_LIMIT = 10

_TEXT_CHUNKS_CACHE: dict[str, dict[str, Any]] = {}
_DRAWINGS_CACHE: dict[str, dict[str, Any]] = {}


@dataclass(frozen=True)
class PhotoItem:
    number: int
    query: str


def _apply_proxy_from_gnome() -> None:
    if os.getenv("HTTPS_PROXY") or os.getenv("https_proxy"):
        return
    proxy = "http://127.0.0.1:7892"
    os.environ.setdefault("HTTP_PROXY", proxy)
    os.environ.setdefault("HTTPS_PROXY", proxy)
    os.environ.setdefault("ALL_PROXY", proxy)
    os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1,::1")


def _load_required_photo_items(path: Path) -> list[PhotoItem]:
    items: list[PhotoItem] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = re.match(r"^(\d+)\.(.+)$", line)
        if not match:
            continue
        items.append(PhotoItem(number=int(match.group(1)), query=match.group(2).strip()))
    return items


def _load_text_chunks(working_dir: Path) -> dict[str, Any]:
    cache_key = str(working_dir.resolve())
    cached = _TEXT_CHUNKS_CACHE.get(cache_key)
    if cached is not None:
        return cached

    path = working_dir / "kv_store_text_chunks.json"
    if not path.exists():
        _TEXT_CHUNKS_CACHE[cache_key] = {}
        return _TEXT_CHUNKS_CACHE[cache_key]

    with path.open("r", encoding="utf-8") as fh:
        _TEXT_CHUNKS_CACHE[cache_key] = json.load(fh)
    return _TEXT_CHUNKS_CACHE[cache_key]


def _load_drawings_index(pdf_name: str) -> dict[str, Any]:
    cached = _DRAWINGS_CACHE.get(pdf_name)
    if cached is not None:
        return cached

    pdf_stem = Path(pdf_name).stem
    drawings_path = INPUTS_ROOT / f"{pdf_name}.parsed" / f"{pdf_stem}.drawings.json"
    if not drawings_path.exists():
        _DRAWINGS_CACHE[pdf_name] = {}
        return _DRAWINGS_CACHE[pdf_name]

    with drawings_path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    drawings = payload.get("drawings") or {}
    _DRAWINGS_CACHE[pdf_name] = drawings
    return drawings


def _enrich_chunk(chunk: dict[str, Any], working_dir: Path) -> dict[str, Any]:
    chunk_id = str(chunk.get("chunk_id") or chunk.get("_id") or "")
    if not chunk_id:
        return chunk
    all_chunks = _load_text_chunks(working_dir)
    stored = all_chunks.get(chunk_id)
    if isinstance(stored, dict):
        merged = dict(stored)
        merged.update(chunk)
        return merged
    return chunk


def _chunk_terms(query: str) -> list[str]:
    raw_terms = re.findall(r"[\u4e00-\u9fff]{2,}|[A-Z]{2,6}|\d+(?:\.\d+)?", query)
    stop = {"图片", "流程图", "示意图", "总图", "系统", "要求", "的", "一个", "单个", "单列"}
    seen: set[str] = set()
    terms: list[str] = []
    for term in raw_terms:
        if term in stop or term in seen:
            continue
        seen.add(term)
        terms.append(term)
    return terms


def _score_chunk(query: str, chunk: dict[str, Any]) -> int:
    content = str(chunk.get("content", ""))
    file_path = str(chunk.get("file_path", ""))
    haystack = f"{file_path}\n{content}"
    score = 0
    terms = _chunk_terms(query)
    for term in terms:
        if term in haystack:
            score += 200 + len(term) * 40

    kind = _chunk_source_kind(chunk)
    if kind == "drawing":
        score += 5000
    elif kind == "table":
        score += 200

    if "图片" in query or "流程图" in query or "示意图" in query:
        if kind == "drawing":
            score += 5000
    if "ARE" in query and "ARE" in haystack:
        score += 1200
    if "蒸汽发生器" in query and "蒸汽发生器" in haystack:
        score += 1000
    if "测量" in query and any(token in haystack for token in ("测量", "仪表", "检查")):
        score += 500
    if "凝结水" in query and "凝结水" in haystack:
        score += 1000
    if "给水" in query and "给水" in haystack:
        score += 700
    return score


def _rerank_chunks(query: str, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    scored: list[tuple[int, int, dict[str, Any]]] = []
    for index, chunk in enumerate(chunks):
        scored.append((_score_chunk(query, chunk), -index, chunk))
    scored.sort(key=lambda item: (-item[0], -item[1]))
    return [chunk for _, _, chunk in scored]


def _resolve_source_image(chunk: dict[str, Any]) -> tuple[Path | None, dict[str, Any] | None]:
    if _chunk_source_kind(chunk) != "drawing":
        return None, None

    file_path = str(chunk.get("file_path", ""))
    pdf_name = Path(file_path).name
    drawings = _load_drawings_index(pdf_name)
    sidecar = chunk.get("sidecar")
    drawing_id = ""
    if isinstance(sidecar, dict):
        drawing_id = str(sidecar.get("id") or "")
    if not drawing_id:
        chunk_id = str(chunk.get("chunk_id") or chunk.get("_id") or "")
        match = re.search(r"(im-[a-f0-9]+-\d{4})", chunk_id)
        if match:
            drawing_id = match.group(1)

    entry = drawings.get(drawing_id) if drawing_id else None
    if not isinstance(entry, dict):
        return None, None

    asset_rel = entry.get("path")
    if not asset_rel:
        return None, entry

    asset_path = INPUTS_ROOT / f"{pdf_name}.parsed" / str(asset_rel)
    if asset_path.exists():
        return asset_path, entry

    fallback = next((p for p in (INPUTS_ROOT / f"{pdf_name}.parsed").rglob(Path(str(asset_rel)).name) if p.is_file()), None)
    return fallback, entry


def _copy_image(source: Path, target_dir: Path, *, prefix: str, suffix: str) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{prefix}{suffix}"
    shutil.copy2(source, target)
    return target


def _priority_terms(query: str) -> list[str]:
    terms = ["原文依据", "图片", "流程图", "示意图", "总图"]
    terms.extend(_chunk_terms(query))
    if "ARE" in query:
        terms.insert(1, "ARE")
    if "蒸汽发生器" in query:
        terms.insert(1, "蒸汽发生器")
    if "测量" in query:
        terms.insert(1, "测量仪表")
    if "给水" in query:
        terms.insert(1, "给水")
    if "凝结水" in query:
        terms.insert(1, "凝结水")
    seen: set[str] = set()
    ordered: list[str] = []
    for term in terms:
        if term and term not in seen:
            seen.add(term)
            ordered.append(term)
    return ordered


def _write_report(rows: list[dict[str, Any]], *, output_dir: Path, mode: str) -> None:
    report_path = output_dir / "required_photo_rag_materials.md"
    json_path = output_dir / "required_photo_rag_materials.json"
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    lines.append("# required_photo RAG检索结果")
    lines.append("")
    lines.append(f"- Generated at: {datetime.now().isoformat(timespec='seconds')}")
    lines.append(f"- Source: `{SOURCE_MD.name}`")
    lines.append(f"- Index: `{WORKING_DIR}`")
    lines.append(f"- Retrieval path: `ask_nuclear_docs.py` / `ask_once`")
    lines.append(f"- Query mode: `{mode}`")
    lines.append(f"- Top chunks per item: {SECTION_CHUNK_LIMIT}")
    lines.append("")

    for row in rows:
        lines.append(f"## {row['number']}. {_markdown_escape(row['query'])}")
        lines.append("")
        lines.append(f"- Retrieval query: {_markdown_escape(row['retrieval_query'])}")
        lines.append(f"- Status: `{row['status']}`")
        lines.append(f"- Selected chunks: {len(row['chunks'])}")
        lines.append("")
        for chunk in row["chunks"]:
            lines.append(f"### Chunk {chunk['rank']}")
            lines.append(f"- chunk_id: `{_markdown_escape(chunk.get('chunk_id'))}`")
            lines.append(f"- file_path: `{_markdown_escape(chunk.get('file_path'))}`")
            lines.append(f"- source_kind: `{_markdown_escape(chunk.get('source_kind'))}`")
            if chunk.get("image_path"):
                lines.append(f"- source_image: `{_markdown_escape(chunk['image_path'])}`")
                lines.append(f"- copied_image: `{_markdown_escape(chunk['copied_image'])}`")
                lines.append(f"![{_markdown_escape(row['query'])}]({_markdown_escape(chunk['copied_image'])})")
                lines.append("")
            lines.append("```text")
            lines.append(_markdown_escape(chunk.get("content")))
            lines.append("```")
            lines.append("")
        lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {report_path}")
    print(f"Wrote {json_path}")


async def _run(args: argparse.Namespace) -> None:
    load_dotenv(dotenv_path=Path.cwd() / ".env", override=False)
    if args.proxy:
        _apply_proxy_from_gnome()

    config = load_nuclear_docs_config(
        working_dir=args.working_dir,
        report_dir=args.report_dir,
        mode=args.mode,
        top_k=args.top_k,
        chunk_top_k=args.chunk_top_k,
        answer=False,
        write_report=False,
        max_items=SECTION_CHUNK_LIMIT,
    )
    items = _load_required_photo_items(args.input_md)
    output_root = args.report_dir.resolve() / args.output_name
    output_root.mkdir(parents=True, exist_ok=True)

    rag = await create_rag(config.working_dir.resolve())
    rows: list[dict[str, Any]] = []
    try:
        for item in items:
            print(f"[{item.number}/{len(items)}] {item.query}", flush=True)
            priority_terms = _priority_terms(item.query)
            retrieval_query = build_retrieval_query(item.query, priority_terms=priority_terms)
            result = await ask_once(
                rag,
                item.query,
                mode=config.mode,
                top_k=config.top_k,
                chunk_top_k=config.chunk_top_k,
                generate_answer=False,
                priority_terms=priority_terms,
            )
            data = result.get("data") or {}
            raw_chunks = data.get("chunks") or []
            enriched = [_enrich_chunk(chunk, config.working_dir) for chunk in raw_chunks]
            ranked = _rerank_chunks(item.query, enriched)[:SECTION_CHUNK_LIMIT]

            prepared_chunks: list[dict[str, Any]] = []
            for rank, chunk in enumerate(ranked, start=1):
                source_kind = _chunk_source_kind(chunk)
                copied_image = ""
                image_path = ""
                caption = ""
                if source_kind == "drawing":
                    source_image, drawing_entry = _resolve_source_image(chunk)
                    if source_image and source_image.exists():
                        suffix = source_image.suffix or ".jpg"
                        safe_query = "".join(
                            ch if ch.isalnum() or ch in "._-" else "_"
                            for ch in item.query
                        ).strip("_")[:48]
                        copied = _copy_image(
                            source_image,
                            output_root / "images",
                            prefix=f"{item.number:02d}-{rank:02d}-{safe_query}-",
                            suffix=suffix,
                        )
                        copied_image = str(copied.relative_to(output_root))
                        image_path = str(source_image)
                        caption = str((drawing_entry or {}).get("caption") or "")
                prepared_chunks.append(
                    {
                        "rank": rank,
                        "chunk_id": chunk.get("chunk_id") or chunk.get("_id") or "",
                        "file_path": chunk.get("file_path") or "",
                        "source_kind": source_kind,
                        "score": chunk.get("score"),
                        "content": chunk.get("content") or "",
                        "image_path": image_path,
                        "copied_image": copied_image,
                        "caption": caption,
                    }
                )

            rows.append(
                {
                    "number": item.number,
                    "query": item.query,
                    "retrieval_query": retrieval_query,
                    "status": "PASS" if any(c["source_kind"] == "drawing" for c in prepared_chunks) else "REVIEW",
                    "chunks": prepared_chunks,
                    "result_metadata": result.get("metadata") or {},
                }
            )
            _write_report(rows, output_dir=output_root, mode=config.mode)
    finally:
        await rag.finalize_storages()

    summary: dict[str, int] = {}
    for row in rows:
        summary[row["status"]] = summary.get(row["status"], 0) + 1
    print(f"Sections: {len(rows)}")
    print(f"Status: {summary}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-md", type=Path, default=SOURCE_MD)
    parser.add_argument("--working-dir", type=Path, default=WORKING_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_OUTPUT_DIR.parent)
    parser.add_argument("--output-name", default=DEFAULT_OUTPUT_DIR.name)
    parser.add_argument("--mode", default="hybrid", choices=("hybrid", "mix", "local", "global", "naive"))
    parser.add_argument("--top-k", type=int, default=60)
    parser.add_argument("--chunk-top-k", type=int, default=20)
    parser.add_argument("--proxy", action="store_true", help="Apply local 127.0.0.1:7892 proxy defaults if env is unset.")
    return parser.parse_args()


def main() -> None:
    asyncio.run(_run(parse_args()))


if __name__ == "__main__":
    main()
