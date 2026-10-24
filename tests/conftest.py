"""Shared fixtures.

The settings object is cached for the process, and it reads the project's real
.env — which holds a real OpenAI key. Tests must never depend on that, so every
test runs against values set here. Env vars outrank the .env file in
pydantic-settings, so setting them is enough; the cache just has to be dropped
so the next call rebuilds.
"""

from __future__ import annotations

import json
import re
import uuid

import httpx
import pytest
import respx

from mindvault.config import get_settings

QDRANT_URL = "http://qdrant.test:6333"
OPENAI_URL = "https://openai.test/v1"
COLLECTION = "mindvault"

SEARCH_URL = f"{QDRANT_URL}/collections/{COLLECTION}/points/search"
SEARCH_GROUPS_URL = f"{SEARCH_URL}/groups"
SCROLL_URL = f"{QDRANT_URL}/collections/{COLLECTION}/points/scroll"
EMBED_URL = f"{OPENAI_URL}/embeddings"

# text-embedding-3-small is 1536-wide; the exact values are irrelevant to the
# wiring under test, only the width and that it round-trips untouched.
FAKE_VECTOR = [0.1] * 1536


@pytest.fixture
def anyio_backend() -> str:
    """Run async tests on asyncio only.

    The MCP SDK builds on anyio task groups, and pytest-asyncio drives fixture
    setup and teardown from different tasks — which trips anyio's cancel-scope
    check. anyio's own plugin keeps them in one task.
    """
    return "asyncio"


@pytest.fixture(autouse=True)
def test_settings(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("QDRANT_URL", QDRANT_URL)
    monkeypatch.setenv("QDRANT_API_KEY", "")
    monkeypatch.setenv("QDRANT_COLLECTION", COLLECTION)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_BASE_URL", OPENAI_URL)
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    get_settings.cache_clear()
    yield get_settings()
    get_settings.cache_clear()


def point(
    path: str, titulo: str, texto: str, score: float | None = None, tipo: str = "referencia"
) -> dict:
    """A Qdrant point shaped the way the n8n indexer writes it."""
    p: dict = {
        "id": "abc",
        "payload": {"path": path, "titulo": titulo, "texto": texto, "tipo": tipo},
    }
    if score is not None:
        p["score"] = score
    return p


def grouped(*points: dict) -> dict:
    """A /points/search/groups reply with one group per point, in the order given."""
    return {"result": {"groups": [{"id": p["payload"]["path"], "hits": [p]} for p in points]}}


def chunked(path: str, titulo: str, *sections: str, tipo: str = "referencia") -> list[dict]:
    """One note as the n8n indexer stores it: a point per section, in that order.

    Each chunk's text opens with the note title and its own heading, so a search
    hit reads on its own. The ids are hashes of path and position, like the
    indexer's, which is why id order says nothing about section order.
    """
    points = []
    for i, section in enumerate(sections):
        heading = re.search(r"^##\s+(.+)$", section, re.MULTILINE)
        secao = heading.group(1).strip() if heading else ""
        points.append(
            {
                "id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{path}#{i}")),
                "payload": {
                    "path": path,
                    "titulo": titulo,
                    "secao": secao,
                    "tipo": tipo,
                    "chunk_index": i,
                    "chunk_total": len(sections),
                    "texto": f"# {titulo}{f' — {secao}' if secao else ''}\n\n{section}",
                },
            }
        )
    return points


def scroll_holding(*points: dict) -> respx.Route:
    """Answer /points/scroll from stored points, paging them the way Qdrant does.

    Qdrant walks points in id order, `limit` at a time (10 when unset), and hands
    back the id to resume from. Mirroring that is what lets a test catch a caller
    that reads only the first page; a canned reply would hand over everything.
    """
    ordered = sorted(points, key=lambda p: p["id"])

    def answer(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        must = (body.get("filter") or {}).get("must", [])
        hits = [
            p
            for p in ordered
            if all(p["payload"].get(c["key"]) == c["match"]["value"] for c in must)
        ]
        if body.get("offset") is not None:
            hits = [p for p in hits if p["id"] >= body["offset"]]
        limit = body.get("limit", 10)
        page, rest = hits[:limit], hits[limit:]
        keys = body.get("with_payload", True)
        if isinstance(keys, list):
            page = [
                {**p, "payload": {k: v for k, v in p["payload"].items() if k in keys}} for p in page
            ]
        nxt = rest[0]["id"] if rest else None
        return httpx.Response(200, json={"result": {"points": page, "next_page_offset": nxt}})

    return respx.post(SCROLL_URL).mock(side_effect=answer)
