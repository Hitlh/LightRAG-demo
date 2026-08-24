import json
import importlib
from pathlib import Path

import pytest

from lightrag.tools.ask_nuclear_docs import (
    aask_nuclear_docs,
    ask_nuclear_docs,
    build_retrieval_query,
    build_embedding_func,
    load_nuclear_docs_config,
)
from scripts.generate_test_pdf_rag_materials_online import _rerank_chunks_for_section

ask_tool = importlib.import_module("lightrag.tools.ask_nuclear_docs")

pytestmark = pytest.mark.offline


def test_load_nuclear_docs_config_reads_environment(monkeypatch):
    monkeypatch.setenv("NUCLEAR_WORKING_DIR", "/tmp/nuclear-index")
    monkeypatch.setenv("NUCLEAR_REPORT_DIR", "/tmp/nuclear-reports")
    monkeypatch.setenv("NUCLEAR_DEFAULT_MODE", "mix")
    monkeypatch.setenv("NUCLEAR_DEFAULT_TOP_K", "41")
    monkeypatch.setenv("NUCLEAR_DEFAULT_CHUNK_TOP_K", "13")
    monkeypatch.setenv("NUCLEAR_DEFAULT_ANSWER", "true")
    monkeypatch.setenv("NUCLEAR_WRITE_REPORT", "false")
    monkeypatch.setenv("NUCLEAR_MAX_ITEMS", "5")

    config = load_nuclear_docs_config()

    assert config.working_dir == Path("/tmp/nuclear-index")
    assert config.report_dir == Path("/tmp/nuclear-reports")
    assert config.mode == "mix"
    assert config.top_k == 41
    assert config.chunk_top_k == 13
    assert config.answer is True
    assert config.write_report is False
    assert config.max_items == 5


@pytest.mark.asyncio
async def test_aask_nuclear_docs_uses_config_and_finalizes(monkeypatch, tmp_path):
    finalized = False
    calls = {}

    class FakeRAG:
        working_dir = str(tmp_path)

        async def finalize_storages(self):
            nonlocal finalized
            finalized = True

    async def fake_create_rag(working_dir):
        calls["working_dir"] = working_dir
        return FakeRAG()

    async def fake_ask_once(rag, question, *, mode, top_k, chunk_top_k, generate_answer):
        calls["ask"] = {
            "rag": rag,
            "question": question,
            "mode": mode,
            "top_k": top_k,
            "chunk_top_k": chunk_top_k,
            "generate_answer": generate_answer,
        }
        return {"data": {"chunks": []}, "metadata": {"query_mode": mode}}

    async def fake_answer_text(_result):
        return "answer"

    monkeypatch.setattr(ask_tool, "create_rag", fake_create_rag)
    monkeypatch.setattr(ask_tool, "ask_once", fake_ask_once)
    monkeypatch.setattr(ask_tool, "_answer_text", fake_answer_text)

    payload = await aask_nuclear_docs(
        "问题",
        working_dir=tmp_path,
        report_dir=tmp_path / "reports",
        mode="local",
        top_k=7,
        chunk_top_k=3,
        answer=True,
        write_report=False,
    )

    assert calls["working_dir"] == tmp_path.resolve()
    assert calls["ask"]["question"] == "问题"
    assert calls["ask"]["mode"] == "local"
    assert calls["ask"]["top_k"] == 7
    assert calls["ask"]["chunk_top_k"] == 3
    assert calls["ask"]["generate_answer"] is True
    assert payload["answer_text"] == "answer"
    assert "report_path" not in payload
    assert finalized is True


@pytest.mark.asyncio
async def test_ask_once_uses_priority_query(monkeypatch, tmp_path):
    calls = {}

    class FakeRAG:
        working_dir = str(tmp_path)

        async def aquery_data(self, query, param):
            calls["query"] = query
            calls["param"] = param
            return {"data": {"chunks": []}, "metadata": {"query_mode": param.mode}}

    result = await ask_tool.ask_once(
        FakeRAG(),
        "循环水系统+测量仪表的要求",
        mode="hybrid",
        top_k=12,
        chunk_top_k=4,
        priority_text="循环水系统的控制和仪表远传信号集中在主控制室内。",
        priority_terms=["原文依据", "循环水系统", "主控制室"],
    )

    assert "原文优先：" in calls["query"]
    assert "循环水系统的控制和仪表远传信号集中在主控制室内。" in calls["query"]
    assert calls["param"].enable_rerank is False
    assert result["metadata"]["lexical_boost"]["query"] == calls["query"]


def test_ask_nuclear_docs_returns_json(monkeypatch, tmp_path):
    async def fake_aask_nuclear_docs(question, **kwargs):
        return {"question": question, "kwargs": kwargs, "result": {"ok": True}}

    monkeypatch.setattr(ask_tool, "aask_nuclear_docs", fake_aask_nuclear_docs)

    payload = json.loads(
        ask_nuclear_docs(
            "问题",
            working_dir=tmp_path,
            mode="hybrid",
            top_k=9,
            write_report=False,
        )
    )

    assert payload["question"] == "问题"
    assert payload["kwargs"]["mode"] == "hybrid"
    assert payload["kwargs"]["top_k"] == 9
    assert payload["kwargs"]["write_report"] is False


def test_build_embedding_func_respects_send_dimensions(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("EMBEDDING_MODEL", "text-embedding-3-large")
    monkeypatch.setenv("EMBEDDING_DIM", "3072")
    monkeypatch.setenv("EMBEDDING_TOKEN_LIMIT", "8192")

    monkeypatch.setenv("EMBEDDING_SEND_DIM", "false")
    func = build_embedding_func()
    assert func.send_dimensions is False

    monkeypatch.setenv("EMBEDDING_SEND_DIM", "true")
    func = build_embedding_func()
    assert func.send_dimensions is True


def test_build_retrieval_query_prioritizes_source_overlap():
    query = build_retrieval_query(
        "循环水系统+测量仪表的要求",
        priority_text="循环水系统的控制和仪表远传信号集中在主控制室内。",
        priority_terms=["原文依据", "循环水系统", "主控制室"],
    )

    assert query.startswith("循环水系统+测量仪表的要求")
    assert "原文优先：" in query
    assert "循环水系统的控制和仪表远传信号集中在主控制室内。" in query
    assert "请优先返回与原文表述完全一致或高度一致的片段" in query


def test_build_retrieval_query_prioritizes_not_applicable_sections():
    query = build_retrieval_query(
        "启动和停堆给水系统+安全评价",
        priority_text="不适用。",
        priority_terms=["原文依据", "不适用"],
    )

    assert query.startswith("启动和停堆给水系统+安全评价")
    assert "原文优先：" in query
    assert "不适用" in query


def test_rerank_promotes_not_applicable_chunks():
    section = type(
        "Section",
        (),
        {
            "text": "不适用。",
            "parent": "启动和停堆给水系统",
            "title": "安全评价",
        },
    )()
    chunks = [
        {"content": "相关内容", "file_path": "x.pdf"},
        {"content": "不适用", "file_path": "y.pdf"},
    ]

    ranked = _rerank_chunks_for_section(section, chunks)

    assert ranked[0]["content"] == "不适用"


def test_public_payload_exposes_visual_assets(tmp_path):
    input_dir = tmp_path / "inputs" / "nuclear_docs_2026"
    asset_path = (
        input_dir
        / "__parsed__"
        / "sample.pdf.parsed"
        / "sample.blocks.assets"
        / "figure.jpg"
    )
    asset_path.parent.mkdir(parents=True, exist_ok=True)
    asset_path.write_bytes(b"fake-image-bytes")

    config = ask_tool.NuclearDocsConfig(
        working_dir=tmp_path / "rag_storage" / "nuclear_docs_2026",
        input_dir=input_dir,
        report_dir=tmp_path / "reports",
        mode="hybrid",
        top_k=60,
        chunk_top_k=20,
        answer=False,
        write_report=False,
        max_items=8,
    )
    result = {
        "data": {
            "chunks": [
                {
                    "content": (
                        '<drawing id="im-1" format="jpg" '
                        'path="sample.blocks.assets/figure.jpg" src="" />'
                    ),
                    "file_path": "sample.pdf",
                    "_id": "chunk-1",
                    "tokens": 12,
                }
            ],
            "entities": [],
            "relationships": [],
            "references": [],
        },
        "metadata": {},
    }

    payload = ask_tool._public_retrieval_payload(
        question="图片",
        config=config,
        result=result,
        registry={},
    )

    assert payload["chunks"][0]["content"] == ""
    assert payload["chunks"][0]["visuals"][0]["available"] is True
    assert payload["chunks"][0]["visuals"][0]["url"].startswith("/api/assets/")


def test_public_graph_payload_normalizes_nodes_and_edges():
    graph = {
        "nodes": [
            {
                "id": "循环水系统",
                "labels": ["循环水系统"],
                "properties": {
                    "entity_type": "system",
                    "description": "循环水相关系统",
                },
            },
            {
                "id": "主控室",
                "labels": ["主控室"],
                "properties": {"entity_type": "location"},
            },
        ],
        "edges": [
            {
                "id": "循环水系统-主控室",
                "source": "循环水系统",
                "target": "主控室",
                "type": "DIRECTED",
                "properties": {"keywords": "监控"},
            }
        ],
        "is_truncated": True,
    }

    payload = ask_tool._public_graph_payload(
        graph,
        label="循环水系统",
        max_depth=2,
        max_nodes=120,
    )

    assert payload["summary"] == {"nodes": 2, "edges": 1, "is_truncated": True}
    assert payload["nodes"][0]["label"] == "循环水系统"
    assert payload["nodes"][0]["group"] == "system"
    assert payload["nodes"][0]["degree"] == 1
    assert payload["edges"][0]["source"] == "循环水系统"
