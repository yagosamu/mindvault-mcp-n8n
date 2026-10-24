"""Unit tests for the vault store.

These assert the HTTP contract itself — URL, headers, request body — because
that contract is the thing that silently breaks when a dependency changes. A
mocked SDK object would only prove we called our own wrapper.
"""

from __future__ import annotations

import json
import re

import httpx
import pytest
import respx

from mindvault import store
from mindvault.config import Settings, get_settings
from tests.conftest import (
    EMBED_URL,
    FAKE_VECTOR,
    SCROLL_URL,
    SEARCH_GROUPS_URL,
    SEARCH_URL,
    chunked,
    grouped,
    point,
    scroll_holding,
)

# anyio's plugin drives every async test in this module.
pytestmark = pytest.mark.anyio


@pytest.fixture
def settings() -> Settings:
    return get_settings()


def qdrant_holding(*points: dict) -> respx.Route:
    """Answer Qdrant's flat and grouped search from the same stored points.

    A canned reply per endpoint would let the two disagree about what is in the
    store. Deriving both from one list keeps a test about *which notes come back*
    honest whichever endpoint the code calls.
    """

    def answer(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        floor = body.get("score_threshold", 0.0)
        hits = sorted((p for p in points if p["score"] >= floor), key=lambda p: -p["score"])
        if not request.url.path.endswith("/groups"):
            return httpx.Response(200, json={"result": hits[: body["limit"]]})

        groups: dict[str, list[dict]] = {}
        for p in hits:
            best = groups.setdefault(p["payload"][body["group_by"]], [])
            if len(best) < body["group_size"]:
                best.append(p)
        ranked = [{"id": key, "hits": best} for key, best in groups.items()]
        return httpx.Response(200, json={"result": {"groups": ranked[: body["limit"]]}})

    return respx.post(url__regex=rf"^{re.escape(SEARCH_URL)}(/groups)?$").mock(side_effect=answer)


@respx.mock
async def test_embed_sends_the_indexers_model(settings: Settings) -> None:
    route = respx.post(EMBED_URL).mock(
        return_value=httpx.Response(200, json={"data": [{"embedding": FAKE_VECTOR}]})
    )
    async with httpx.AsyncClient() as client:
        vector = await store.embed(client, settings, "qual a rotina financeira?")

    assert vector == FAKE_VECTOR
    body = route.calls.last.request
    import json

    sent = json.loads(body.content)
    # Searching with a different model than the indexer used would not error —
    # it would just return quiet nonsense, so pin it.
    assert sent["model"] == "text-embedding-3-small"
    assert sent["input"] == "qual a rotina financeira?"
    assert body.headers["authorization"] == "Bearer sk-test"


@respx.mock
async def test_embed_without_key_fails_loudly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "")
    get_settings.cache_clear()
    async with httpx.AsyncClient() as client:
        with pytest.raises(store.VaultError, match="OPENAI_API_KEY"):
            await store.embed(client, get_settings(), "x")


@respx.mock
async def test_embed_surfaces_upstream_error(settings: Settings) -> None:
    respx.post(EMBED_URL).mock(return_value=httpx.Response(401, text="bad key"))
    async with httpx.AsyncClient() as client:
        with pytest.raises(store.VaultError, match="401"):
            await store.embed(client, settings, "x")


@respx.mock
async def test_search_applies_threshold_and_maps_payload(settings: Settings) -> None:
    route = respx.post(SEARCH_GROUPS_URL).mock(
        return_value=httpx.Response(
            200,
            json=grouped(point("02 - Áreas/fin.md", "Finanças", "conciliação", 0.83)),
        )
    )
    async with httpx.AsyncClient() as client:
        notes = await store.search(client, settings, FAKE_VECTOR, limit=3, min_score=0.4)

    import json

    sent = json.loads(route.calls.last.request.content)
    assert sent["score_threshold"] == 0.4
    assert sent["limit"] == 3

    [note] = notes
    # The indexer writes Portuguese payload keys; the mapping is the seam.
    assert note.path == "02 - Áreas/fin.md"
    assert note.title == "Finanças"
    assert note.text == "conciliação"
    assert note.score == 0.83
    assert note.folder == "02 - Áreas"


@respx.mock
async def test_search_returns_each_note_once_with_its_best_section(settings: Settings) -> None:
    # Measured on the real vault (2026-10-24): three sections of this one note
    # outranked every other note, so limit=3 returned it three times.
    temporal = "03 - Recursos/temporalidade-as-of-em-grafo-e-langfuse.md"
    outra = "01 - Projetos/sightline-langfuse-decisoes.md"
    route = qdrant_holding(
        point(temporal, "Temporalidade", "duas linhas do tempo", 0.754),
        point(temporal, "Temporalidade", "valid time", 0.648),
        point(temporal, "Temporalidade", "transaction time", 0.646),
        point(outra, "Sightline", "decisoes do langfuse", 0.492),
        point("02 - Áreas/fora.md", "Fora", "abaixo do piso", 0.21),
    )
    async with httpx.AsyncClient() as client:
        notes = await store.search(client, settings, FAKE_VECTOR, limit=3, min_score=0.3)

    # The freed slots go to the next note, not to more of the same one; the
    # floor still cuts the weak match instead of padding the list up to `limit`.
    assert [n.path for n in notes] == [temporal, outra]
    # A note stands for its best-scoring section: that is the passage closest to
    # the query, and its score is the one that cleared the floor.
    assert notes[0].text == "duas linhas do tempo"
    assert notes[0].score == 0.754
    sent = json.loads(route.calls.last.request.content)
    assert sent["group_by"] == "path"
    assert sent["group_size"] == 1


@respx.mock
async def test_search_omits_threshold_when_zero(settings: Settings) -> None:
    route = respx.post(SEARCH_GROUPS_URL).mock(return_value=httpx.Response(200, json=grouped()))
    async with httpx.AsyncClient() as client:
        await store.search(client, settings, FAKE_VECTOR, min_score=0.0)

    import json

    # Sending score_threshold=0 is not the same as sending nothing: it is a
    # filter that happens to pass everything, and it still costs a comparison.
    assert "score_threshold" not in json.loads(route.calls.last.request.content)


@respx.mock
async def test_get_by_path_filters_and_returns_none_when_absent(settings: Settings) -> None:
    route = respx.post(SCROLL_URL).mock(
        return_value=httpx.Response(200, json={"result": {"points": []}})
    )
    async with httpx.AsyncClient() as client:
        assert await store.get_by_path(client, settings, "01 - Projetos/x.md") is None

    import json

    sent = json.loads(route.calls.last.request.content)
    assert sent["filter"]["must"][0]["match"]["value"] == "01 - Projetos/x.md"
    assert sent["with_vector"] is False  # the caller wants text, not 1536 floats


@respx.mock
async def test_list_paths_filters_by_folder_and_sorts(settings: Settings) -> None:
    respx.post(SCROLL_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "result": {
                    "points": [
                        point("02 - Áreas/b.md", "B", ""),
                        point("01 - Projetos/a.md", "A", ""),
                        point("02 - Áreas/a.md", "A2", ""),
                    ]
                }
            },
        )
    )
    async with httpx.AsyncClient() as client:
        todas = await store.list_paths(client, settings)
        areas = await store.list_paths(client, settings, folder="02 - Áreas")

    assert [n.path for n in todas] == [
        "01 - Projetos/a.md",
        "02 - Áreas/a.md",
        "02 - Áreas/b.md",
    ]
    assert [n.path for n in areas] == ["02 - Áreas/a.md", "02 - Áreas/b.md"]


TEMPORAL = "03 - Recursos/temporalidade-as-of-em-grafo-e-langfuse.md"
TEMPORAL_SECTIONS = (
    "# Temporalidade\n\nComo responder 'o que era verdade na data X'.",
    "## Duas linhas do tempo\n\nValid time e transaction time.",
    "## Em grafo\n\nArestas com intervalo de validade.\n\nNada se apaga.",
    "## No Langfuse\n\nO trace guarda quando aconteceu.",
    "## Relacionado\n\n[[medido-nao-afirmado]]",
)


@respx.mock
async def test_get_by_path_reassembles_every_chunk_in_order(settings: Settings) -> None:
    # Measured on the real vault (2026-10-24): this 8-chunk note came back as
    # one chunk, 795 of its 8754 characters.
    nota = chunked(TEMPORAL, "Temporalidade", *TEMPORAL_SECTIONS)
    # Precondition: scroll hands points over in id order, which must not already
    # be section order, or this test could not tell sorting from luck.
    by_id = [p["payload"]["chunk_index"] for p in sorted(nota, key=lambda p: p["id"])]
    assert by_id != sorted(by_id)
    scroll_holding(*nota, *chunked("01 - Projetos/outra.md", "Outra", "# Outra", "## B\n\nb"))

    async with httpx.AsyncClient() as client:
        note = await store.get_by_path(client, settings, TEMPORAL)

    # The whole note, as written: every section in place, and none of the
    # '# title — section' lines the indexer prepends so a lone hit reads well.
    assert note.text == "\n\n".join(TEMPORAL_SECTIONS)
    assert note.title == "Temporalidade"
    assert note.path == TEMPORAL


def _vault(notes: int, chunks: int) -> list[dict]:
    """`notes` notes of `chunks` sections each, spread over two PARA folders."""
    pts: list[dict] = []
    for i in range(notes):
        folder = "02 - Áreas" if i % 3 == 0 else "03 - Recursos"
        sections = [f"# Nota {i}"] + [f"## S{j}\n\ntexto {j}" for j in range(1, chunks)]
        tipo = "clip" if i % 2 else "referencia"
        pts += chunked(f"{folder}/n{i:02}.md", f"Nota {i}", *sections, tipo=tipo)
    return pts


@respx.mock
async def test_list_paths_lists_each_note_once(settings: Settings) -> None:
    # Measured on the real vault (2026-10-24): 244 points in 23 notes listed as
    # 100 lines over 22 paths — sections repeated, and one note never reached.
    vault = _vault(notes=30, chunks=10)
    scroll_holding(*vault)

    async with httpx.AsyncClient() as client:
        notes = await store.list_paths(client, settings)

    assert [n.path for n in notes] == sorted({p["payload"]["path"] for p in vault})


@respx.mock
async def test_list_paths_applies_folder_tipo_and_limit_to_notes(settings: Settings) -> None:
    vault = _vault(notes=30, chunks=10)
    scroll_holding(*vault)

    async with httpx.AsyncClient() as client:
        areas = await store.list_paths(client, settings, folder="02 - Áreas", limit=4)
        clips = await store.list_paths(client, settings, tipo="clip")

    # `limit` counts notes, after the folder is applied: cutting the scan first
    # would hand back fewer notes than the folder holds.
    assert [n.path for n in areas] == [f"02 - Áreas/n{i:02}.md" for i in (0, 3, 6, 9)]
    assert len(clips) == 15
    assert {n.tipo for n in clips} == {"clip"}


@respx.mock
async def test_qdrant_api_key_header_only_when_set(monkeypatch: pytest.MonkeyPatch) -> None:
    respx.post(SEARCH_GROUPS_URL).mock(return_value=httpx.Response(200, json=grouped()))
    async with httpx.AsyncClient() as client:
        await store.search(client, get_settings(), FAKE_VECTOR)
    assert "api-key" not in respx.calls.last.request.headers

    monkeypatch.setenv("QDRANT_API_KEY", "secret")
    get_settings.cache_clear()
    async with httpx.AsyncClient() as client:
        await store.search(client, get_settings(), FAKE_VECTOR)
    assert respx.calls.last.request.headers["api-key"] == "secret"


@respx.mock
async def test_search_filters_by_tipo_server_side(settings: Settings) -> None:
    route = respx.post(SEARCH_GROUPS_URL).mock(return_value=httpx.Response(200, json=grouped()))
    async with httpx.AsyncClient() as client:
        await store.search(client, settings, FAKE_VECTOR, tipo="referencia")

    import json

    sent = json.loads(route.calls.last.request.content)
    # Filtering must reach Qdrant, not happen afterwards: dropping rows locally
    # would return fewer than `limit`, since the search already spent its budget.
    assert sent["filter"] == {"must": [{"key": "tipo", "match": {"value": "referencia"}}]}


@respx.mock
async def test_search_omits_filter_when_tipo_is_none(settings: Settings) -> None:
    route = respx.post(SEARCH_GROUPS_URL).mock(return_value=httpx.Response(200, json=grouped()))
    async with httpx.AsyncClient() as client:
        await store.search(client, settings, FAKE_VECTOR)

    import json

    assert "filter" not in json.loads(route.calls.last.request.content)


@respx.mock
async def test_note_carries_tipo_from_payload(settings: Settings) -> None:
    respx.post(SEARCH_GROUPS_URL).mock(
        return_value=httpx.Response(
            200, json=grouped(point("03 - Recursos/x.md", "X", "y", 0.5, tipo="clip"))
        )
    )
    async with httpx.AsyncClient() as client:
        [note] = await store.search(client, settings, FAKE_VECTOR)
    assert note.tipo == "clip"
