"""Reading the vault: embed a question, then search or fetch notes in Qdrant.

Both dependencies are plain HTTP, so this module talks to them with httpx
directly instead of pulling in the openai and qdrant-client SDKs. Two POSTs do
not justify two SDKs, and the tests end up asserting against the real wire
contract rather than against a mocked client object.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import httpx

from mindvault.config import Settings


class VaultError(RuntimeError):
    """Raised when an upstream call fails in a way the caller should surface."""


@dataclass(frozen=True)
class Note:
    """One note from the vault. `score` is only set when it came from a search."""

    path: str
    title: str
    text: str
    tipo: str = ""
    score: float | None = None

    @property
    def folder(self) -> str:
        """The PARA bucket, derived from the path ('02 - Áreas/x.md' -> '02 - Áreas')."""
        return self.path.split("/", 1)[0] if "/" in self.path else ""

    @classmethod
    def from_point(cls, point: dict) -> "Note":
        payload = point.get("payload") or {}
        return cls(
            path=payload.get("path", ""),
            title=payload.get("titulo", ""),  # the indexer writes Portuguese keys
            text=payload.get("texto", ""),
            tipo=payload.get("tipo", ""),
            score=point.get("score"),
        )


async def embed(client: httpx.AsyncClient, settings: Settings, text: str) -> list[float]:
    """Turn a question into a vector using the SAME model the indexer used."""
    if not settings.openai_api_key:
        raise VaultError("OPENAI_API_KEY is not set; queries cannot be embedded.")

    response = await client.post(
        settings.embeddings_url,
        headers={"Authorization": f"Bearer {settings.openai_api_key}"},
        json={"model": settings.openai_embedding_model, "input": text},
    )
    if response.status_code != 200:
        raise VaultError(f"Embedding failed ({response.status_code}): {response.text[:200]}")
    return response.json()["data"][0]["embedding"]


def _qdrant_headers(settings: Settings) -> dict[str, str]:
    # Self-hosted Qdrant runs without auth; only send the header when set, since
    # an empty api-key is not the same as no api-key.
    return {"api-key": settings.qdrant_api_key} if settings.qdrant_api_key else {}


async def search(
    client: httpx.AsyncClient,
    settings: Settings,
    vector: list[float],
    limit: int = 5,
    min_score: float = 0.0,
    tipo: str | None = None,
) -> list[Note]:
    """Nearest notes to `vector`, each note once, dropping anything below `min_score`.

    The threshold is the point of this function. Without it a store always
    returns its `limit` closest rows, however far away they are — so a question
    the vault cannot answer still arrives at the model dressed as evidence.

    The indexer stores one point per `##` section, so the closest points are
    often several sections of one note, which would fill `limit` with it and hide
    every other note. Qdrant's groups API collapses them by `path` and keeps
    searching until it has `limit` distinct notes. Deduplicating here instead
    would mean guessing how many extra points to fetch, and a well-split note can
    outnumber any guess.
    """
    # group_size=1 keeps each note's best-scoring section: the passage closest to
    # the query, and the score that let the note clear the floor at all.
    body: dict = {
        "vector": vector,
        "group_by": "path",
        "group_size": 1,
        "limit": limit,
        "with_payload": True,
    }
    if min_score > 0:
        body["score_threshold"] = min_score
    if tipo:
        # Filtering in Qdrant rather than after the fact: dropping rows here would
        # silently return fewer than `limit`, because the search already spent its
        # budget on the kinds the caller did not want.
        body["filter"] = {"must": [{"key": "tipo", "match": {"value": tipo}}]}

    response = await client.post(
        settings.search_groups_url, headers=_qdrant_headers(settings), json=body
    )
    if response.status_code != 200:
        raise VaultError(f"Qdrant search failed ({response.status_code}): {response.text[:200]}")
    groups = response.json().get("result", {}).get("groups", [])
    return [Note.from_point(g["hits"][0]) for g in groups if g.get("hits")]


# Without a limit Qdrant scrolls 10 points at a time (measured on 1.19.1), so
# every scroll asks for a page and follows next_page_offset to the end.
_SCROLL_PAGE = 256


async def _scroll_all(client: httpx.AsyncClient, settings: Settings, body: dict) -> list[dict]:
    """Every point matching `body`, across as many scroll pages as it takes."""
    points: list[dict] = []
    offset = None
    while True:
        page = {**body, "limit": _SCROLL_PAGE, "with_vector": False}
        if offset is not None:
            page["offset"] = offset
        response = await client.post(
            settings.scroll_url, headers=_qdrant_headers(settings), json=page
        )
        if response.status_code != 200:
            raise VaultError(
                f"Qdrant scroll failed ({response.status_code}): {response.text[:200]}"
            )
        result = response.json().get("result", {})
        points += result.get("points", [])
        offset = result.get("next_page_offset")
        if offset is None:
            return points


def _section_text(point: dict) -> str:
    """A chunk's text without the heading line the indexer put in front of it.

    The indexer opens each chunk with '# title — section' so a search hit reads
    on its own. In a whole note that line would repeat once per section, as a
    heading its author never wrote.
    """
    payload = point.get("payload") or {}
    secao = payload.get("secao", "")
    prefix = f"# {payload.get('titulo', '')}{f' — {secao}' if secao else ''}\n\n"
    return payload.get("texto", "").removeprefix(prefix)


async def get_by_path(client: httpx.AsyncClient, settings: Settings, path: str) -> Note | None:
    """Fetch one note by its exact vault path, whole, or None if it is not indexed.

    A long note is one point per `##` section, so the note is every point under
    its path, put back in `chunk_index` order. Scroll returns points by id, and
    the ids are hashes, so that order says nothing about where a section sits.
    """
    points = await _scroll_all(
        client,
        settings,
        {"filter": {"must": [{"key": "path", "match": {"value": path}}]}, "with_payload": True},
    )
    if not points:
        return None
    points.sort(key=lambda p: (p.get("payload") or {}).get("chunk_index", 0))
    text = "\n\n".join(_section_text(p) for p in points)
    return replace(Note.from_point(points[0]), text=text)


async def list_paths(
    client: httpx.AsyncClient,
    settings: Settings,
    folder: str | None = None,
    limit: int = 100,
    tipo: str | None = None,
) -> list[Note]:
    """Every indexed note once, optionally restricted to one PARA folder.

    A long note is several points, so they are collapsed by `path`. Qdrant has no
    prefix filter, so the folder is applied here, and only after the whole scan:
    a scan cut short at `limit` points would drop notes, not just repeat them.
    The vault is small by nature — a few hundred notes — which keeps that
    honest, and asking for three payload keys keeps it cheap, since the section
    text is most of each point.
    """
    body: dict = {"with_payload": ["path", "titulo", "tipo"]}
    if tipo:
        body["filter"] = {"must": [{"key": "tipo", "match": {"value": tipo}}]}

    notes: dict[str, Note] = {}
    for p in await _scroll_all(client, settings, body):
        note = Note.from_point(p)
        notes.setdefault(note.path, note)
    listed = sorted(notes.values(), key=lambda n: n.path)
    if folder:
        listed = [n for n in listed if n.folder == folder]
    return listed[:limit]
