#!/usr/bin/env python3
"""Generate local RAG material checks for sections in test.pdf.

This script is intentionally offline-friendly.  It reuses the local chunk
loading and lexical scoring helpers from ``ask_nuclear_docs.py`` when the
configured embedding endpoint is unavailable.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from lightrag.tools.ask_nuclear_docs import (
    _augment_query,
    _chunk_source_kind,
    _load_text_chunks,
    _lexical_candidates,
    _markdown_escape,
    _score_chunk,
)


ROOT = Path(__file__).resolve().parents[1]
PDF_PATH = ROOT / "test.pdf"
WORKING_DIR = ROOT / "rag_storage" / "nuclear_docs_2026"
REPORT_PATH = ROOT / "query_reports" / "test_pdf_rag_materials.md"
JSON_PATH = ROOT / "query_reports" / "test_pdf_rag_materials.json"
SECTION_CHUNK_LIMIT = 10


@dataclass(frozen=True)
class Section:
    number: str
    parent: str
    title: str
    query: str
    text: str


PARENT_BY_PREFIX = {
    "10.4.5": "循环水系统",
    "10.4.6": "凝结水精处理系统",
    "10.4.7.1": "凝结水抽取系统",
    "10.4.7.2": "给水加热系统",
    "10.4.7.3": "电动主给水泵系统",
    "10.4.7.4": "启动和停堆给水系统",
    "10.4.7.5": "主给水流量控制系统",
    "10.4.7.6": "启动和停堆辅助给水系统",
    "10.4.8": "蒸汽发生器排污系统",
}

SKIP_NUMBERS = {
    "10.4.6",
    "10.4.7",
    "10.4.7.1",
    "10.4.7.2",
    "10.4.7.3",
    "10.4.7.4",
    "10.4.7.5",
    "10.4.7.6",
    "10.4.8",
}

FILES_BY_PARENT = {
    "循环水系统": ("CRF",),
    "凝结水精处理系统": ("ATE", "CSY32105001DCHS44DS"),
    "凝结水抽取系统": ("CEX",),
    "给水加热系统": ("AHP",),
    "电动主给水泵系统": ("APA",),
    "启动和停堆给水系统": ("AAD",),
    "主给水流量控制系统": ("ARE",),
    "启动和停堆辅助给水系统": ("AAS",),
    "蒸汽发生器排污系统": ("ABP", "APG"),
}


def _pdf_text(path: Path) -> str:
    result = subprocess.run(
        ["pdftotext", "-layout", str(path), "-"],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    return result.stdout


def _normalize_text(text: str) -> str:
    text = re.sub(r"中广核浙江三澳核电厂.*?初步安全分析报告\s*A版", "", text)
    text = re.sub(r"\n\s*10\.4-\d+\s*\n", "\n", text)
    text = text.replace("\f", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _title_matches(text: str) -> list[re.Match[str]]:
    pattern = re.compile(
        r"(?m)^\s*(10\.4\.\d+(?:\.\d+)*)\s+([^\n]+?)\s*$"
    )
    matches: list[re.Match[str]] = []
    for match in pattern.finditer(text):
        number = match.group(1)
        title = match.group(2).strip()
        if "节，" in title:
            continue
        if not re.search(r"[\u4e00-\u9fff]", title):
            continue
        matches.append(match)
    return matches


def _parent_for(number: str) -> str | None:
    for prefix in sorted(PARENT_BY_PREFIX, key=len, reverse=True):
        if number == prefix or number.startswith(prefix + "."):
            return PARENT_BY_PREFIX[prefix]
    return None


def _parse_sections(text: str) -> list[Section]:
    matches = _title_matches(text)
    sections: list[Section] = []
    for index, match in enumerate(matches):
        number = match.group(1)
        if number in SKIP_NUMBERS:
            continue
        parent = _parent_for(number)
        if not parent:
            continue
        title = match.group(2).strip()
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = _normalize_text(text[start:end])
        if not body:
            level = number.count(".")
            for next_match in matches[index + 1 :]:
                next_number = next_match.group(1)
                if next_number.count(".") <= level:
                    end = next_match.start()
                    break
            else:
                end = len(text)
            body = _normalize_text(text[start:end])
        if not body:
            continue
        sections.append(
            Section(
                number=number,
                parent=parent,
                title=title,
                query=f"{parent}+{title}",
                text=body,
            )
        )
    return sections


def _chinese_terms(text: str) -> list[str]:
    terms = re.findall(r"[\u4e00-\u9fff]{2,}", text)
    stop = {
        "不适用",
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
    }
    seen: set[str] = set()
    ordered: list[str] = []
    for term in terms:
        if term in stop or len(term) < 3:
            continue
        if term in seen:
            continue
        seen.add(term)
        ordered.append(term)
    return ordered


def _coverage(section_text: str, chunks: list[dict[str, Any]]) -> dict[str, Any]:
    terms = _chinese_terms(section_text)
    if not terms:
        exact = any("不适用" in str(chunk.get("content", "")) for chunk in chunks)
        return {
            "coverage": 1.0 if exact else 0.0,
            "matched_terms": ["不适用"] if exact else [],
            "missing_terms": [] if exact else ["不适用"],
            "term_count": 1,
        }

    combined = "\n".join(str(chunk.get("content", "")) for chunk in chunks)
    matched = [term for term in terms if term in combined]
    missing = [term for term in terms if term not in combined]
    return {
        "coverage": round(len(matched) / len(terms), 4),
        "matched_terms": matched,
        "missing_terms": missing,
        "term_count": len(terms),
    }


def _query_terms(section: Section) -> list[str]:
    terms = [section.query, section.parent, section.title]
    body_terms = _chinese_terms(section.text)
    terms.extend(body_terms[:16])
    terms.extend(re.findall(r"[A-Z]{2,5}", section.text))
    seen: set[str] = set()
    ordered: list[str] = []
    for term in terms:
        if not term or term in seen:
            continue
        seen.add(term)
        ordered.append(term)
    return ordered


def _preferred_file_hit(parent: str, file_path: str) -> bool:
    hints = FILES_BY_PARENT.get(parent, ())
    return any(hint in file_path for hint in hints)


def _local_candidates(section: Section, *, limit: int = 5) -> list[dict[str, Any]]:
    augmented = _augment_query(section.query)
    expanded_query = " ".join([augmented, *_query_terms(section)])
    lexical = _lexical_candidates(WORKING_DIR, expanded_query, limit=limit * 4)
    chunks = _load_text_chunks(WORKING_DIR)
    scored: list[tuple[int, str, dict[str, Any]]] = []
    terms = _query_terms(section)
    for chunk_id, chunk in chunks.items():
        content = str(chunk.get("content", ""))
        file_path = str(chunk.get("file_path", ""))
        haystack = f"{file_path}\n{content}"
        score = _score_chunk(expanded_query, chunk)
        for term in terms:
            if len(term) < 2:
                continue
            score += haystack.count(term) * (80 + min(len(term), 20) * 8)
        if _preferred_file_hit(section.parent, file_path):
            score += 800
        if section.parent in haystack:
            score += 500
        if section.title in haystack:
            score += 400
        if "目录" in content[:200] or "CONTENTS" in content[:200]:
            score -= 600
        if "<table" in content[:80]:
            score -= 200
        if score <= 0:
            continue
        scored.append((score, chunk_id, chunk))

    for chunk in lexical:
        chunk_id = str(chunk.get("chunk_id", ""))
        score = int(chunk.get("score") or 0) + 100
        file_path = str(chunk.get("file_path", ""))
        if _preferred_file_hit(section.parent, file_path):
            score += 500
        scored.append((score, chunk_id, chunk))

    scored.sort(key=lambda item: (-item[0], item[1]))
    results: list[dict[str, Any]] = []
    seen: set[str] = set()
    for score, chunk_id, chunk in scored:
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        candidate = dict(chunk)
        candidate["chunk_id"] = chunk_id
        candidate["score"] = score
        candidate.setdefault("reference_id", f"local:{len(results) + 1}")
        results.append(candidate)
        if len(results) >= limit:
            break
    return results


def _status(coverage: float) -> str:
    if coverage >= 0.8:
        return "PASS"
    if coverage >= 0.5:
        return "REVIEW"
    return "LOW"


def _write_report(rows: list[dict[str, Any]]) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    lines.append("# test.pdf RAG材料批量检索结果")
    lines.append("")
    lines.append(f"- Generated at: {datetime.now().isoformat(timespec='seconds')}")
    lines.append(f"- PDF: `{PDF_PATH.name}`")
    lines.append(f"- Index: `{WORKING_DIR}`")
    lines.append("- Retrieval path: `ask_nuclear_docs.py` local lexical candidates")
    lines.append(
        "- Note: embedding/LLM API calls timed out during probing, so this report uses the script's local chunk scoring fallback."
    )
    lines.append("")
    lines.append("## 覆盖概览")
    lines.append("")
    lines.append("| # | 题目 | 覆盖率 | 状态 | 前5 chunks |")
    lines.append("|---:|---|---:|---|---:|")
    for index, row in enumerate(rows, start=1):
        lines.append(
            "| "
            f"{index} | {_markdown_escape(row['query'])} | "
            f"{row['coverage']['coverage']:.0%} | {row['status']} | "
            f"{len(row['chunks'])} |"
        )
    lines.append("")

    for index, row in enumerate(rows, start=1):
        lines.append(f"## {index}. {_markdown_escape(row['query'])}")
        lines.append("")
        lines.append(f"- Section: `{row['number']}`")
        lines.append(f"- Augmented query: {_markdown_escape(row['augmented_query'])}")
        lines.append(f"- Coverage: {row['coverage']['coverage']:.0%}")
        lines.append(f"- Status: `{row['status']}`")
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
        if not row["chunks"]:
            lines.append("_No chunks found._")
            lines.append("")
            continue
        for chunk_index, chunk in enumerate(row["chunks"][:SECTION_CHUNK_LIMIT], start=1):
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

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    JSON_PATH.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    text = _pdf_text(PDF_PATH)
    sections = _parse_sections(text)
    rows: list[dict[str, Any]] = []
    for section in sections:
        augmented_query = _augment_query(section.query)
        chunks = _local_candidates(section, limit=SECTION_CHUNK_LIMIT)
        coverage = _coverage(section.text, chunks)
        rows.append(
            {
                "number": section.number,
                "parent": section.parent,
                "title": section.title,
                "query": section.query,
                "augmented_query": augmented_query,
                "section_text": section.text,
                "chunks": chunks,
                "coverage": coverage,
                "status": _status(coverage["coverage"]),
            }
        )
    _write_report(rows)
    summary: dict[str, int] = {}
    for row in rows:
        summary[row["status"]] = summary.get(row["status"], 0) + 1
    print(f"Wrote {REPORT_PATH}")
    print(f"Wrote {JSON_PATH}")
    print(f"Sections: {len(rows)}")
    print(f"Status: {summary}")


if __name__ == "__main__":
    main()
