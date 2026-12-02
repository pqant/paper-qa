"""OpenAlex showcase signals, DOI lists and the read-only intel collection.

Feeds the Domain Review cards with the five raw counts the spec pins (works in
the last three years, per-year growth, review count, and the sum of the two
"remains unexplored"/"little is known" gap-phrase searches) plus ten external
sample titles. Every number comes from a meta.count on a filtered /works
query after the label is matched to an OpenAlex topic id; abstracts are never
downloaded into the main pipeline. Results are cached for 72h under
data/api_state/openalex_intel_cache.json (override with
OPENALEX_INTEL_CACHE_PATH); a failed fetch returns the stale entry with
age_hours instead of raising so cards keep rendering.

Two hard rules from the spec: worthiness never reads OpenAlex text (only the
showcase layer uses this data), and nothing here may write to the corpus
collection paperbridge_glm_v2; external documents land in the separate
openalex_intel collection only.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Awaitable, Callable
from urllib.parse import quote

import httpx

logger = logging.getLogger(__name__)

_OPENALEX_BASE = "https://api.openalex.org"
_INTEL_COLLECTION = "openalex_intel"
_CACHE_TTL_HOURS = 72.0
_RETRY_ATTEMPTS = 5
_RETRY_BACKOFF_S = 2.0
_SEARCH_PHRASES = ("remains unexplored", "little is known")

HttpGet = Callable[..., Awaitable[dict]]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _slug(label: str) -> str:
    """Cache key for a label. The bare slug alone would let two labels that
    sanitize the same way (e.g. "a b" vs "a-b") share one cache entry, so the
    key also carries a digest of the normalized label (F8)."""
    normalized = label.strip().lower()
    cleaned = "".join(c if c.isalnum() else "-" for c in normalized)
    while "--" in cleaned:
        cleaned = cleaned.replace("--", "-")
    base = cleaned.strip("-") or "domain"
    digest = hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:8]
    return f"{base}-{digest}"


def _cache_path() -> Path:
    env = os.getenv("OPENALEX_INTEL_CACHE_PATH")
    if env:
        return Path(env)
    connector_root = Path(__file__).resolve().parents[4]
    return connector_root / "data" / "api_state" / "openalex_intel_cache.json"


def _load_cache() -> dict:
    path = _cache_path()
    if not path.exists():
        return {"entries": {}}
    try:
        data = json.loads(path.read_text())
    except Exception:
        return {"entries": {}}
    if not isinstance(data, dict) or not isinstance(data.get("entries"), dict):
        return {"entries": {}}
    return data


def _entry_age_hours(entry: dict) -> float | None:
    try:
        fetched = datetime.fromisoformat(str(entry.get("fetched_at", "")))
    except ValueError:
        return None
    delta = datetime.now(timezone.utc) - fetched
    return delta.total_seconds() / 3600.0


def _with_age(entry: dict) -> dict:
    data = dict(entry.get("data") or {})
    age = _entry_age_hours(entry)
    data["age_hours"] = float(round(age, 2)) if age is not None else -1.0
    return data


async def _default_http_get(url: str, params: dict | None = None) -> dict:
    """Polite-pool GET: adds api_key and mailto when configured.

    httpx REPLACES (not merges) the URL query when a params dict is passed,
    so the query callers embed in the URL must be folded into the params dict
    here. Measured 2026-12-01: without this every call arrived as a bare
    api_key request and OpenAlex silently served unfiltered global data (one
    topic for every search label, the global 297M count for every filter).
    """
    parsed = httpx.URL(url)
    merged = dict(parsed.params)
    merged.update(params or {})
    key = os.getenv("OPENALEX_API_KEY", "")
    mailto = os.getenv("OPENALEX_MAILTO", "")
    if key:
        merged["api_key"] = key
    if mailto:
        merged["mailto"] = mailto
    base = str(parsed.copy_with(query=None))
    # Anonymous-pool bursts draw 429s (measured 2026-12-01: a 59-label force
    # refresh dropped 37 labels to n/a). Exponential backoff keeps the worker
    # alive; persistent failure still raises so the card stores None.
    async with httpx.AsyncClient(timeout=60.0) as client:
        delay = _RETRY_BACKOFF_S
        for attempt in range(_RETRY_ATTEMPTS):
            resp = await client.get(base, params=merged)
            if resp.status_code in (429, 502, 503, 504) and attempt < _RETRY_ATTEMPTS - 1:
                await asyncio.sleep(delay)
                delay *= 2
                continue
            resp.raise_for_status()
            return resp.json()
        raise RuntimeError("unreachable")


async def _collect_signals(label: str, get: HttpGet) -> dict:
    cur_year = datetime.now(timezone.utc).year
    from_date = f"{cur_year - 2}-01-01"

    topics = await get(f"{_OPENALEX_BASE}/topics?search={quote(label)}&per-page=1")
    results = topics.get("results") or []
    if not results:
        raise LookupError(f"no OpenAlex topic match for label {label!r}")
    topic_id = str(results[0].get("id", "")).rstrip("/").split("/")[-1]

    topic_filter = quote(f"topics.id:{topic_id}")
    years = await get(
        f"{_OPENALEX_BASE}/works?filter={quote(f'topics.id:{topic_id},from_publication_date:{from_date}')}"
        "&group_by=publication_year"
    )
    counts: dict[int, int] = {}
    # The current OpenAlex API returns group rows under a top-level
    # "group_by" key; "results" is kept for the historical shape.
    for row in (years.get("results") or years.get("group_by") or []):
        try:
            counts[int(row["key"])] = int(row.get("count", 0))
        except (KeyError, TypeError, ValueError):
            continue
    # Future-dated preprint buckets (year > now) would poison the growth
    # window with near-zero counts, so the window stays inside known years.
    counts = {y: c for y, c in counts.items() if y <= cur_year}
    external_3y = sum(counts.values())
    if len(counts) >= 2:
        y1 = counts[min(counts)]
        y3 = counts[max(counts)]
        growth = (y3 / y1 - 1.0) / 2.0 * 100.0 if y1 > 0 else 0.0
    else:
        growth = 0.0

    reviews = await get(
        f"{_OPENALEX_BASE}/works?filter={quote(f'topics.id:{topic_id},type:review')}&per-page=1"
    )
    survey_count = int((reviews.get("meta") or {}).get("count", 0))

    gap_phrase_count = 0
    for phrase in _SEARCH_PHRASES:
        resp = await get(
            f"{_OPENALEX_BASE}/works?filter={topic_filter}&search={quote(phrase)}&per-page=1"
        )
        gap_phrase_count += int((resp.get("meta") or {}).get("count", 0))

    titles = await get(
        f"{_OPENALEX_BASE}/works?filter={topic_filter}&sort=cited_by_count%3Adesc&per-page=10"
    )
    sample_titles = [
        str(r.get("display_name", "")) for r in (titles.get("results") or [])[:10]
    ]

    return {
        "topic_id": topic_id,
        "external_3y": int(external_3y),
        "growth_pct_per_year": float(growth),
        "survey_count": survey_count,
        "gap_phrase_count": int(gap_phrase_count),
        "sample_titles": sample_titles,
    }


_POISON_SURVEY_THRESHOLD = 1_000_000  # measured global poisoning was 297,357,678


def _is_poisoned(data: dict) -> bool:
    """A topic cannot hold a million surveys; that shape means the request
    lost its filter and got the whole-of-OpenAlex counts back."""
    survey = data.get("survey_count")
    return isinstance(survey, (int, float)) and survey >= _POISON_SURVEY_THRESHOLD


async def fetch_signals(
    label: str, *, http_get: HttpGet | None = None, force: bool = False
) -> dict:
    """Five showcase counts + 10 sample titles for a domain label.

    72h cache; on a cache hit or a failed network fetch the stored data is
    returned with age_hours added instead of raising. Raises only when there
    is neither a cached entry nor a successful fetch. force=True skips the
    cache read so a signals refresh after an upstream fix never reuses a
    poisoned entry, while still storing the fresh result on success.
    """
    get = http_get or _default_http_get
    cache = _load_cache()
    slug = _slug(label)
    entry = cache["entries"].get(slug)

    if entry and not force:
        age = _entry_age_hours(entry)
        if age is not None and age < _CACHE_TTL_HOURS:
            return _with_age(entry)

    try:
        data = await _collect_signals(label, get)
    except Exception as exc:
        if entry and not force:
            logger.warning("openalex signals stale for %r: %s", label, exc)
            return _with_age(entry)
        # A force refresh never revives a poisoned stale entry: that would
        # re-hide exactly the bug a refresh is meant to fix. A SANE entry
        # (fetched by fixed code earlier) is genuine data though, and the
        # 429-throttled retry pass must not wipe it to n/a (measured
        # 2026-12-01: the retry destroyed the 20 cards the first pass had
        # already filled).
        if entry and not _is_poisoned(entry.get("data") or {}):
            logger.warning("openalex force refresh failed for %r, keeping sane cache entry: %s", label, exc)
            return _with_age(entry)
        raise

    cache["entries"][slug] = {"data": data, "fetched_at": _now_iso()}
    path = _cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, ensure_ascii=False))
    return data


async def fetch_doi_list(
    topic_id: str,
    n: int = 60,
    *,
    from_year: int | None = None,
    http_get: HttpGet | None = None,
) -> list[dict]:
    """Top-n works for a topic as {doi, title, year, cited_by_count} rows.

    from_year, when set, keeps only works published on or after Jan 1 of that
    year (OpenAlex from_publication_date filter); sorting stays by citations.
    """
    get = http_get or _default_http_get
    flt = f"topics.id:{topic_id}"
    if from_year:
        flt += f",from_publication_date:{int(from_year)}-01-01"
    url = (
        f"{_OPENALEX_BASE}/works?filter={quote(flt)}"
        f"&sort=cited_by_count%3Adesc&per-page={int(n)}"
    )
    resp = await get(url)
    rows: list[dict] = []
    for r in resp.get("results") or []:
        doi = str(r.get("doi") or "")
        for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
            if doi.startswith(prefix):
                doi = doi[len(prefix):]
                break
        rows.append(
            {
                "doi": doi,
                "title": str(r.get("display_name") or ""),
                "year": r.get("publication_year"),
                "cited_by_count": int(r.get("cited_by_count") or 0),
            }
        )
    return rows


async def _embed_batch(texts: list[str]) -> list[list[float]]:
    """Embed via the same OpenAI-compatible endpoint the S1 filter uses."""
    try:
        from api.activity import touch_embedding as _touch_embedding

        _touch_embedding()
    except Exception:
        pass
    api_base = os.getenv("EMBEDDING_API_BASE", "http://10.0.1.17:8082/v1")
    model = os.getenv("EMBEDDING_MODEL", "hf.co/Qwen/Qwen3-Embedding-8B-GGUF:F16")
    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(
            f"{api_base}/embeddings",
            json={"input": texts, "model": model},
        )
        resp.raise_for_status()
        data = resp.json()
        items = sorted(data["data"], key=lambda x: x["index"])
        return [item["embedding"] for item in items]


def _qdrant_client():
    from qdrant_client import AsyncQdrantClient

    return AsyncQdrantClient(url=os.getenv("QDRANT_URL", "http://10.0.1.17:6333"))


def _corpus_collection() -> str:
    return os.getenv("QDRANT_COLLECTION", "paperbridge_glm_v2")


def _domain_filter_cls():
    from paperqa.stores.domain_filter import EmbeddingDomainFilter

    return EmbeddingDomainFilter


async def store_intel_docs(topic_id: str, docs: list[dict]) -> int:
    """Upsert external docs into the openalex_intel collection (read-only
    showcase store). The corpus collection is never a write target here."""
    if not docs:
        return 0
    vectors = await _embed_batch(
        [f"{d.get('title', '')}. {d.get('abstract', '')}".strip() for d in docs]
    )
    from qdrant_client import models

    client = _qdrant_client()
    try:
        await client.get_collection(_INTEL_COLLECTION)
    except Exception:
        await client.create_collection(
            _INTEL_COLLECTION,
            vectors_config=models.VectorParams(
                size=len(vectors[0]), distance=models.Distance.COSINE
            ),
        )
    fetched_at = _now_iso()
    points = [
        models.PointStruct(
            # Seeds are title-only; without a doi fallback every point would
            # share one id and overwrite the others in the collection.
            id=str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"{topic_id}|{d.get('doi') or d.get('title', '')}",
                )
            ),
            payload={
                "topic_id": topic_id,
                "doi": d.get("doi", ""),
                "title": d.get("title", ""),
                "abstract": d.get("abstract", ""),
                "source": "openalex_seed",
                "fetched_at": fetched_at,
            },
            vector=vec,
        )
        for d, vec in zip(docs, vectors)
    ]
    await client.upsert(collection_name=_INTEL_COLLECTION, points=points)
    return len(points)


async def count_corpus_papers(anchors: list[str], core_threshold: float = 0.55) -> int:
    """Unique corpus papers with a chunk clearing the S1 bar for these anchors.

    Scores with the very same EmbeddingDomainFilter the run pipeline uses, so
    the card number and the run gate agree; the BERTopic membership count is
    deliberately not used.
    """
    if not anchors:
        return 0
    anchor_vecs = await _embed_batch(list(anchors))
    filter_cls = _domain_filter_cls()
    gate = filter_cls(core_threshold=core_threshold)
    gate.initialize_from_vectors(anchor_vecs)

    client = _qdrant_client()
    papers: set[str] = set()
    offset = None
    while True:
        points, offset = await client.scroll(
            collection_name=_corpus_collection(),
            with_payload=["pdf_hash", "pdf_name"],
            with_vectors=True,
            limit=256,
            offset=offset,
        )
        vectors = [p.vector for p in points]
        if vectors:
            scores = gate.score_embeddings_batch(vectors)
            for p, score in zip(points, scores):
                if score >= core_threshold:
                    payload = p.payload or {}
                    paper = payload.get("pdf_hash") or payload.get("pdf_name")
                    if paper:
                        papers.add(str(paper))
        if offset is None:
            break
    return len(papers)
