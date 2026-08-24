#!/usr/bin/env python3
"""Generate test.pdf RAG materials through ask_nuclear_docs online retrieval."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lightrag.tools.ask_nuclear_docs import (
    _answer_text,
    _chunk_source_kind,
    _markdown_escape,
    ask_once,
    build_retrieval_query,
    create_rag,
    load_nuclear_docs_config,
)
from scripts.generate_test_pdf_rag_materials import (
    FILES_BY_PARENT,
    PDF_PATH,
    WORKING_DIR,
    _coverage,
    _local_candidates,
    _parse_sections,
    _pdf_text,
    _query_terms,
    _status,
)


SECTION_CHUNK_LIMIT = 10


def _apply_proxy_from_gnome() -> None:
    """Use the desktop proxy in this process when shell env is missing."""

    if os.getenv("HTTPS_PROXY") or os.getenv("https_proxy"):
        return
    proxy = "http://127.0.0.1:7892"
    os.environ.setdefault("HTTP_PROXY", proxy)
    os.environ.setdefault("HTTPS_PROXY", proxy)
    os.environ.setdefault("ALL_PROXY", proxy)
    os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1,::1")


def _write_report(
    rows: list[dict[str, Any]], *, mode: str, report_path: Path, json_path: Path
) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    lines.append("# test.pdf RAG材料批量检索结果")
    lines.append("")
    lines.append(f"- Generated at: {datetime.now().isoformat(timespec='seconds')}")
    lines.append(f"- PDF: `{PDF_PATH.name}`")
    lines.append(f"- Index: `{WORKING_DIR}`")
    lines.append(f"- Retrieval path: `ask_nuclear_docs.py` / `ask_once`")
    lines.append(f"- Query mode: `{mode}`")
    lines.append("")
    lines.append("## 覆盖概览")
    lines.append("")
    lines.append("| # | 题目 | 覆盖率 | 状态 | chunks | report |")
    lines.append("|---:|---|---:|---|---:|---|")
    for index, row in enumerate(rows, start=1):
        report = row.get("individual_report_path") or ""
        report_cell = f"`{Path(report).name}`" if report else ""
        lines.append(
            "| "
            f"{index} | {_markdown_escape(row['query'])} | "
            f"{row['coverage']['coverage']:.0%} | {row['status']} | "
            f"{len(row['chunks'])} | {report_cell} |"
        )
    lines.append("")

    for index, row in enumerate(rows, start=1):
        lines.append(f"## {index}. {_markdown_escape(row['query'])}")
        lines.append("")
        lines.append(f"- Section: `{row['number']}`")
        lines.append(f"- Augmented query: {_markdown_escape(row['augmented_query'])}")
        lines.append(f"- Query mode: `{mode}`")
        lines.append(f"- Coverage: {row['coverage']['coverage']:.0%}")
        lines.append(f"- Status: `{row['status']}`")
        individual_report_path = row.get("individual_report_path")
        if individual_report_path:
            lines.append(f"- Individual report: `{individual_report_path}`")
        missing = row["coverage"]["missing_terms"][:20]
        if missing:
            lines.append(f"- Missing key terms: {_markdown_escape('、'.join(missing))}")
        lines.append("")
        lines.append("### test.pdf对应小节原文")
        lines.append("```text")
        lines.append(_markdown_escape(row["section_text"]))
        lines.append("```")
        lines.append("")
        lines.append(f"### 前{SECTION_CHUNK_LIMIT}个检索chunks")
        chunks = row["chunks"][:SECTION_CHUNK_LIMIT]
        if not chunks:
            lines.append("_No chunks found._")
            lines.append("")
            continue
        for chunk_index, chunk in enumerate(chunks, start=1):
            lines.append(f"#### Chunk {chunk_index}")
            lines.append(f"- file_path: {_markdown_escape(chunk.get('file_path'))}")
            lines.append(f"- reference_id: {_markdown_escape(chunk.get('reference_id'))}")
            lines.append(f"- chunk_id: {_markdown_escape(chunk.get('chunk_id'))}")
            lines.append(f"- source_kind: {_markdown_escape(_chunk_source_kind(chunk))}")
            if "score" in chunk:
                lines.append(f"- score: {_markdown_escape(chunk.get('score'))}")
            lines.append("```text")
            lines.append(_markdown_escape(chunk.get("content")))
            lines.append("```")
            lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


def _rerank_chunks_for_section(
    section: Any, chunks: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    terms = _query_terms_for_rerank(section.text)
    file_hints = FILES_BY_PARENT.get(section.parent, ())
    not_applicable = "不适用" in section.text
    scored: list[tuple[int, int, dict[str, Any]]] = []
    for index, chunk in enumerate(chunks):
        content = str(chunk.get("content", ""))
        file_path = str(chunk.get("file_path", ""))
        haystack = f"{file_path}\n{content}"
        score = 0
        if not_applicable:
            if "不适用" in haystack:
                score += 5000
            else:
                score -= 2500
        for term in terms:
            if term in haystack:
                score += 100 + min(len(term), 30) * 5
        if section.parent in haystack:
            score += 500
        if section.title in haystack:
            score += 350
        if file_hints and any(hint in file_path for hint in file_hints):
            score += 700
        elif file_hints:
            score -= 500
        if "目录" in content[:200] or "CONTENTS" in content[:200]:
            score -= 250
        if "<table" in content[:120]:
            score -= 100
        scored.append((score, -index, chunk))
    scored.sort(key=lambda item: (-item[0], -item[1]))
    return [chunk for _, _, chunk in scored]


def _query_terms_for_rerank(section_text: str) -> list[str]:
    # Reuse the offline helper's tokenization through a small dummy section-like
    # object would be awkward; keep the rules local and conservative here.
    import re

    if "不适用" in section_text:
        return ["不适用"]

    raw_terms = re.findall(r"[\u4e00-\u9fff]{3,}|[A-Z]{2,6}|\d+(?:\.\d+)?MPa|\d+%", section_text)
    stop = {
        "本系统",
        "系统",
        "进行",
        "设置",
        "包括",
        "要求",
        "运行",
        "安全",
        "设备",
        "管道",
        "控制",
        "设计",
        "功能",
        "每台",
        "通过",
        "可以",
        "用于",
        "不适用",
    }
    seen: set[str] = set()
    terms: list[str] = []
    for term in raw_terms:
        if term in stop or term in seen:
            continue
        seen.add(term)
        terms.append(term)
        if len(terms) >= 24:
            break
    return terms


def _load_sections_from_path(path: Path) -> dict[str, Any]:
    if path.suffix.lower() == ".pdf":
        text = _pdf_text(path)
    else:
        text = path.read_text(encoding="utf-8")
    sections = _parse_sections(text)
    return {section.number: section for section in sections}


def _expanded_question(section: Any) -> str:
    terms = _query_terms(section)
    priority_terms = ["原文依据", *terms[:18]]
    if "不适用" in section.text:
        priority_terms.insert(1, "不适用")
    # Keep the title first so LightRAG keyword extraction sees the intended
    # section, then add exact phrases from test.pdf to pull source chunks up.
    return build_retrieval_query(
        section.query,
        priority_text=section.text,
        priority_terms=priority_terms,
    )


def _merge_and_rerank(section: Any, rag_chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fallback = _local_candidates(section, limit=12)
    merged: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for chunk in [*rag_chunks, *fallback]:
        key = (str(chunk.get("file_path", "")), str(chunk.get("content", "")))
        if key in seen:
            continue
        seen.add(key)
        merged.append(chunk)
    return _rerank_chunks_for_section(section, merged)


def _query_only_section(section: Any) -> Any:
    return type(section)(
        number=section.number,
        parent=section.parent,
        title=section.title,
        query=section.query,
        text="",
    )


def _write_individual_report(
    *,
    report_dir: Path,
    index: int,
    row: dict[str, Any],
    mode: str,
) -> Path:
    safe_name = "".join(
        ch if ch.isalnum() or ch in "._-" else "_" for ch in row["query"]
    ).strip("_")
    path = report_dir / f"{index:02d}-{mode}-{safe_name[:80]}.md"
    lines = [
        f"# {row['query']}",
        "",
        f"- Section: `{row['number']}`",
        f"- Query mode: `{mode}`",
        f"- Coverage: {row['coverage']['coverage']:.0%}",
        f"- Status: `{row['status']}`",
        "",
        "## test.pdf对应小节原文",
        "```text",
        _markdown_escape(row["section_text"]),
        "```",
        "",
        f"## 前{SECTION_CHUNK_LIMIT}个检索chunks",
    ]
    for chunk_index, chunk in enumerate(row["chunks"][:SECTION_CHUNK_LIMIT], start=1):
        lines.extend(
            [
                "",
                f"### Chunk {chunk_index}",
                f"- file_path: {_markdown_escape(chunk.get('file_path'))}",
                f"- reference_id: {_markdown_escape(chunk.get('reference_id'))}",
                f"- chunk_id: {_markdown_escape(chunk.get('chunk_id'))}",
                "```text",
                _markdown_escape(chunk.get("content")),
                "```",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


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
        answer=args.answer,
        write_report=False,
        max_items=SECTION_CHUNK_LIMIT,
    )
    sections = _parse_sections(_pdf_text(PDF_PATH))
    priority_sections: dict[str, Any] = {}
    if args.priority_pdf:
        priority_sections = _load_sections_from_path(args.priority_pdf)
    if args.limit:
        sections = sections[: args.limit]
    output_root = config.report_dir.resolve() / args.output_name
    report_path = output_root / "test_pdf_rag_materials.md"
    json_path = output_root / "test_pdf_rag_materials.json"
    report_dir = output_root / "sections"
    report_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    rag = await create_rag(config.working_dir.resolve())
    try:
        for index, section in enumerate(sections, start=1):
            print(f"[{index}/{len(sections)}] {section.query}", flush=True)
            if args.priority_pdf:
                source_section = priority_sections.get(section.number)
                source_found = source_section is not None
                retrieval_section = (
                    source_section if source_found else _query_only_section(section)
                )
            else:
                source_found = True
                retrieval_section = section
            priority_text = retrieval_section.text if source_found else None
            priority_terms = ["原文依据", *_query_terms(retrieval_section)[:18]]
            if "不适用" in retrieval_section.text:
                priority_terms.insert(1, "不适用")
            question = build_retrieval_query(
                section.query,
                priority_text=priority_text,
                priority_terms=priority_terms,
            )
            result = await ask_once(
                rag,
                section.query,
                mode=config.mode,
                top_k=config.top_k,
                chunk_top_k=config.chunk_top_k,
                generate_answer=config.answer,
                priority_text=priority_text,
                priority_terms=priority_terms,
            )
            data = result.get("data") or {}
            chunks = _merge_and_rerank(retrieval_section, data.get("chunks") or [])
            coverage = _coverage(section.text, chunks[:SECTION_CHUNK_LIMIT])
            row: dict[str, Any] = {
                "number": section.number,
                "parent": section.parent,
                "title": section.title,
                "query": section.query,
                "expanded_question": question,
                "augmented_query": question,
                "priority_source_pdf": str(args.priority_pdf) if args.priority_pdf else "",
                "priority_source_found": source_found,
                "priority_source_text": retrieval_section.text,
                "section_text": section.text,
                "chunks": chunks,
                "coverage": coverage,
                "status": _status(coverage["coverage"]),
                "result_metadata": result.get("metadata") or {},
            }
            if config.answer:
                row["answer_text"] = await _answer_text(result)
            individual = _write_individual_report(
                report_dir=report_dir,
                index=index,
                row=row,
                mode=config.mode,
            )
            row["individual_report_path"] = str(individual)
            rows.append(row)
            _write_report(
                rows, mode=config.mode, report_path=report_path, json_path=json_path
            )
    finally:
        await rag.finalize_storages()

    summary: dict[str, int] = {}
    for row in rows:
        summary[row["status"]] = summary.get(row["status"], 0) + 1
    print(f"Wrote {report_path}")
    print(f"Wrote {json_path}")
    print(f"Sections: {len(rows)}")
    print(f"Status: {summary}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--working-dir", type=Path, default=WORKING_DIR)
    parser.add_argument("--report-dir", type=Path, default=Path("query_reports"))
    parser.add_argument("--mode", default="hybrid", choices=("hybrid", "mix", "local", "global", "naive"))
    parser.add_argument("--top-k", type=int, default=60)
    parser.add_argument("--chunk-top-k", type=int, default=20)
    parser.add_argument("--answer", action="store_true")
    parser.add_argument("--proxy", action="store_true", help="Apply local 127.0.0.1:7892 proxy defaults if env is unset.")
    parser.add_argument("--output-name", default="test_pdf_rag_materials_source_first")
    parser.add_argument(
        "--priority-pdf",
        type=Path,
        default=None,
        help="Use this PDF/MD as the source text for augmented_query construction.",
    )
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    asyncio.run(_run(parse_args()))


if __name__ == "__main__":
    main()
