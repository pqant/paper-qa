"""OpenAlex comparison — compare corpus coverage against global taxonomy.

Queries OpenAlex API for topics related to bin packing / container loading.
Compares with BERTopic topics to find coverage gaps.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

import httpx

from paperqa.stores.gap_analysis import OpenAlexResult, TopicResult

logger = logging.getLogger(__name__)

import os

_OPENALEX_API_KEY = os.getenv("OPENALEX_API_KEY", "")

_DEFAULT_SEARCH_TERMS = [
    "bin packing",
    "container loading",
    "cutting stock",
    "3D loading",
    "packing problem",
    "loading problem",
    "container loading problem",
    "three-dimensional bin packing",
    "orthogonal packing",
    "stock cutting",
    "knapsack problem",
    "loading optimization",
]


def get_domain_search_terms() -> list[str]:
    """Return OpenAlex search terms from env or defaults.

    Set OPENALEX_SEARCH_TERMS as pipe-separated to override:
    OPENALEX_SEARCH_TERMS="deep learning|transformer|attention mechanism"
    """
    env = os.getenv("OPENALEX_SEARCH_TERMS")
    if env:
        return [t.strip() for t in env.split("|") if t.strip()]
    return _DEFAULT_SEARCH_TERMS


_OPENALEX_BUDGET_EXHAUSTED = False  # Global flag — once budget is gone, stop trying

# Cache: persist OpenAlex results to avoid re-fetching every run
_OPENALEX_CACHE_DIR = Path(__file__).resolve().parents[4] / "data" / "openalex_cache"
_OPENALEX_CACHE_FILE = _OPENALEX_CACHE_DIR / "topics.json"
_OPENALEX_CACHE_TTL_HOURS = 72  # Expire after 3 days


def _load_openalex_cache() -> list[dict] | None:
    """Load cached OpenAlex topics if within TTL."""
    import time
    cache_meta = _OPENALEX_CACHE_DIR / "meta.json"

    if not _OPENALEX_CACHE_FILE.exists() or not cache_meta.exists():
        return None

    try:
        with open(cache_meta) as f:
            meta = json.load(f)
        age_seconds = time.time() - meta.get("fetched_at", 0)
        max_age = _OPENALEX_CACHE_TTL_HOURS * 3600

        if age_seconds > max_age:
            logger.info(
                "OpenAlex cache expired (%.1fh old, TTL %dh) — will refetch",
                age_seconds / 3600,
                _OPENALEX_CACHE_TTL_HOURS,
            )
            return None

        with open(_OPENALEX_CACHE_FILE) as f:
            topics = json.load(f)
        logger.info(
            "OpenAlex cache hit: %d topics (%.1fh old)",
            len(topics),
            age_seconds / 3600,
        )
        return topics
    except Exception as e:
        logger.warning("OpenAlex cache read failed: %s — will refetch", e)
        return None


def _save_openalex_cache(topics: list[dict]) -> None:
    """Persist OpenAlex topics to cache."""
    import time
    _OPENALEX_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    with open(_OPENALEX_CACHE_FILE, "w") as f:
        json.dump(topics, f, indent=2)

    with open(_OPENALEX_CACHE_DIR / "meta.json", "w") as f:
        json.dump({"fetched_at": time.time(), "count": len(topics)}, f, indent=2)

    logger.info("OpenAlex cache saved: %d topics (TTL %dh)", len(topics), _OPENALEX_CACHE_TTL_HOURS)


async def _openalex_get(client: httpx.AsyncClient, url: str, params: dict, label: str) -> dict | None:
    """Make an OpenAlex request with proper rate limiting.

    OpenAlex free tier is slow + behind Cloudflare → lots of 504s.
    Strategy: increasing backoff (15s, 30s, 45s, 60s, 90s, 120s, 150s, 180s) with up to 8 attempts.
    On 429: check if budget exhausted → if so, stop ALL OpenAlex calls.
    On 503/504: exponential backoff.
    """
    global _OPENALEX_BUDGET_EXHAUSTED

    if _OPENALEX_BUDGET_EXHAUSTED:
        return None

    # Add API key if configured
    if _OPENALEX_API_KEY:
        params = {**params, "api_key": _OPENALEX_API_KEY}

    # Wait times: 15, 30, 45, 60, 90, 120, 150, 180
    _WAIT = [15, 30, 45, 60, 90, 120, 150, 180]
    for attempt in range(len(_WAIT)):
        try:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPStatusError as e:
            status = e.response.status_code

            if status == 429:
                try:
                    body = e.response.json()
                except Exception:
                    body = {}

                if body.get("error") == "Rate limit exceeded" or body.get("dailyRemainingUsd", 0) == 0:
                    _OPENALEX_BUDGET_EXHAUSTED = True
                    logger.warning(
                        "OpenAlex daily budget exhausted for '%s' — skipping all remaining "
                        "OpenAlex requests today. Resets at midnight UTC."
                    )
                    return None

                wait = 10 * (attempt + 1)
                logger.warning("OpenAlex 429 on '%s' (attempt %d/%d), waiting %ds", label, attempt + 1, len(_WAIT), wait)
                await asyncio.sleep(wait)
                continue

            elif status in (503, 504):
                wait = _WAIT[attempt]
                logger.warning("OpenAlex %d on '%s' (attempt %d/%d), waiting %ds", status, label, attempt + 1, len(_WAIT), wait)
                await asyncio.sleep(wait)
                continue
            else:
                logger.warning("OpenAlex '%s' failed: HTTP %d", label, status)
                return None
        except (httpx.ReadTimeout, httpx.ConnectTimeout, httpx.ReadError) as e:
            if attempt < 4:
                wait = _WAIT[attempt]
                logger.warning("OpenAlex timeout on '%s' (%s, attempt %d/%d), waiting %ds", label, type(e).__name__, attempt + 1, len(_WAIT), wait)
                await asyncio.sleep(wait)
                continue
    logger.warning("OpenAlex '%s' failed after %d attempts, giving up", label, len(_WAIT))
    return None


async def fetch_openalex_topics() -> list[dict]:
    """Query OpenAlex API for topics related to our domain.

    Uses /works to find related topics, then /topics/{id} for works_count.
    Returns list of {id, display_name, works_count}.
    Rate-limited: 5s between requests (OpenAlex: ~16 req/min).

    Caches results for 72 hours to avoid re-fetching every run.
    """
    import httpx

    # Check cache first
    cached = _load_openalex_cache()
    if cached is not None:
        print(f"[OpenAlex] Using cached topics: {len(cached)} topics", flush=True)
        return cached

    print(f"[OpenAlex] Cache miss/expired. Starting fresh fetch for {len(get_domain_search_terms())} search terms", flush=True)

    # Step 1: Collect unique topic IDs from work searches
    topic_info: dict[str, dict] = {}  # id → {display_name, ...}
    search_terms = get_domain_search_terms()

    logger.info("OpenAlex: starting fetch for %d search terms", len(search_terms))
    async with httpx.AsyncClient(timeout=120.0) as client:
        for idx, term in enumerate(search_terms):
            print(f"[OpenAlex] Searching term {idx+1}/{len(search_terms)}: '{term}'", flush=True)
            logger.info("OpenAlex: searching term %d/%d '%s'", idx + 1, len(search_terms), term)
            url = "https://api.openalex.org/works"
            base_params = {
                "search": term,
                "sort": "cited_by_count:desc",
                "select": "id,primary_topic",
            }

            data = None
            # Tier 1: per_page=100 (8 attempts), Tier 2: 50 (8 attempts), Tier 3: 25 (8 attempts)
            for pp in [100, 50, 25]:
                print(f"[OpenAlex] '{term}' trying per_page={pp}...", flush=True)
                params = {**base_params, "per_page": pp}
                data = await _openalex_get(client, url, params, term)
                if data is not None:
                    break
                logger.warning("OpenAlex '%s' failed with per_page=%d, trying smaller...", term, pp)

            if data:
                for work in data.get("results", []):
                    primary_topic = work.get("primary_topic")
                    if primary_topic:
                        tid = primary_topic["id"]
                        if tid not in topic_info:
                            topic_info[tid] = {
                                "id": tid,
                                "display_name": primary_topic["display_name"],
                                "mention_count": 0,
                            }
                        topic_info[tid]["mention_count"] += 1

                print(f"[OpenAlex] '{term}': {len(data.get('results', []))} works, {len(topic_info)} unique topics", flush=True)
                logger.info("OpenAlex '%s': %d works, %d unique topics so far",
                            term, len(data.get("results", [])), len(topic_info))
            else:
                print(f"[OpenAlex] '{term}': FAILED (no data)", flush=True)

            # Rate limit: 30s between requests to avoid Cloudflare 504
            if idx < len(search_terms) - 1:
                await asyncio.sleep(30)

        # Step 2: Convert topic_info to topics_list with mention_count
        # No API calls needed — mention_count is free (tracked in Step 1)
        # mention_count = how many search results had this topic as primary_topic
        # Higher mention_count → topic is more central to our domain
        print(f"[OpenAlex] Converting {len(topic_info)} topics with mention_count", flush=True)
        logger.info("OpenAlex: Step 2 — converting %d topics (no API calls)", len(topic_info))

        topics_list = [{**info, "works_count": info["mention_count"]} for info in topic_info.values()]
        print(f"[OpenAlex] Step 2 complete: {len(topics_list)} topics", flush=True)

    print(f"[OpenAlex] Done! Fetched {len(topics_list)} topics", flush=True)
    logger.info("Fetched %d OpenAlex topics with works_count", len(topics_list))

    # Save to cache
    _save_openalex_cache(topics_list)

    return topics_list


async def compute_coverage_embedding(
    openalex_topics: list[dict],
    topic_result: TopicResult,
    embedding_api_base: str | None = None,
    embedding_model: str | None = None,
    similarity_threshold: float = 0.55,
) -> tuple[list[dict], list[dict]]:
    """Match BERTopic topics to OpenAlex topics via embedding cosine similarity.

    For each OpenAlex topic, find the best-matching BERTopic topic by
    embedding similarity. If no BERTopic topic matches above the threshold,
    the OpenAlex topic is considered "missing" from our corpus.

    Returns (our_coverage, missing_topics).
    """
    import httpx
    import numpy as np

    api_base = embedding_api_base or os.getenv("EMBEDDING_API_BASE", "http://10.0.1.17:8082/v1")
    model = embedding_model or os.getenv("EMBEDDING_MODEL", "hf.co/Qwen/Qwen3-Embedding-8B-GGUF:F16")

    # Build BERTopic topic labels: "keyword1 keyword2 keyword3 ..."
    bertopic_labels: list[str] = []
    bertopic_ids: list[int] = []
    for tid, words in topic_result.topics.items():
        bertopic_labels.append(" ".join(words[:8]))
        bertopic_ids.append(tid)

    if not bertopic_labels or not openalex_topics:
        logger.warning("Empty topics: BERTopic=%d, OpenAlex=%d", len(bertopic_labels), len(openalex_topics))
        return [], []

    openalex_names = [t["display_name"] for t in openalex_topics]

    # Embed both sets
    async def embed_batch(texts: list[str]) -> np.ndarray:
        async with httpx.AsyncClient(timeout=120.0) as client:
            all_vecs = []
            batch_size = 16
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                retries = 3
                for attempt in range(retries):
                    try:
                        resp = await client.post(
                            f"{api_base}/embeddings",
                            json={"input": batch, "model": model},
                        )
                        resp.raise_for_status()
                        break
                    except httpx.HTTPStatusError as e:
                        if attempt == retries - 1:
                            raise
                        wait = 2 ** attempt
                        logger.warning(
                            "Embedding batch failed (attempt %d/%d), retrying in %ds: %s",
                            attempt + 1, retries, wait, e.response.text[:100],
                        )
                        await asyncio.sleep(wait)
                data = resp.json()["data"]
                vecs = [item["embedding"] for item in sorted(data, key=lambda x: x["index"])]
                all_vecs.extend(vecs)
            return np.array(all_vecs, dtype=np.float32)

    logger.info("Embedding %d BERTopic labels + %d OpenAlex topics for coverage...",
                len(bertopic_labels), len(openalex_names))

    bert_vecs = await embed_batch(bertopic_labels)
    oa_vecs = await embed_batch(openalex_names)

    # Normalize for cosine similarity
    bert_norms = bert_vecs / (np.linalg.norm(bert_vecs, axis=1, keepdims=True) + 1e-10)
    oa_norms = oa_vecs / (np.linalg.norm(oa_vecs, axis=1, keepdims=True) + 1e-10)

    # similarity matrix: (num_openalex, num_bertopic)
    sim_matrix = oa_norms @ bert_norms.T

    # Build topic→chunk count
    topic_counts: dict[int, int] = {}
    for t in topic_result.chunk_to_topic:
        if t != -1:
            topic_counts[t] = topic_counts.get(t, 0) + 1

    our_coverage: list[dict] = []
    missing_topics: list[dict] = []

    for i, topic in enumerate(openalex_topics):
        best_idx = int(np.argmax(sim_matrix[i]))
        best_sim = float(sim_matrix[i, best_idx])
        best_bertopic_id = bertopic_ids[best_idx]

        our_count = topic_counts.get(best_bertopic_id, 0) if best_sim >= similarity_threshold else 0
        mention_count = topic.get("mention_count", 1)
        global_count = mention_count  # Backward compat: global_count = mention_count
        # coverage_ratio: how many chunks per mention in OpenAlex
        # Higher = better coverage. 0 = missing gap.
        ratio = our_count / max(mention_count, 1)

        has_coverage = our_count > 0

        entry = {
            "topic_name": topic["display_name"],
            "our_count": our_count,
            "global_count": global_count,  # = mention_count (0-2400 range)
            "mention_count": mention_count,
            "ratio": round(ratio, 4),  # coverage_ratio (chunks per mention)
            "has_coverage": has_coverage,
            "best_match_similarity": round(best_sim, 4),
            "best_match_topic": " ".join(topic_result.topics.get(best_bertopic_id, [])[:5]),
        }
        our_coverage.append(entry)

        if best_sim < similarity_threshold:
            missing_topics.append({
                "topic_name": topic["display_name"],
                "our_count": 0,
                "global_count": global_count,
                "mention_count": mention_count,
                "ratio": 0.0,
                "has_coverage": False,
                "best_match_similarity": round(best_sim, 4),
            })

    # Sort by mention_count (domain relevance) — high mention + no coverage = important gap
    missing_topics.sort(key=lambda x: (-x.get("mention_count", 0), -x.get("best_match_similarity", 0)))
    our_coverage.sort(key=lambda x: x["best_match_similarity"])

    logger.info("Embedding coverage: %d/%d OpenAlex topics are missing (threshold=%.2f)",
                len(missing_topics), len(openalex_topics), similarity_threshold)
    return our_coverage, missing_topics


async def run_openalex(
    topic_result: TopicResult,
    output_dir: str = "./data/gap_analysis/openalex",
    embedding_api_base: str | None = None,
    embedding_model: str | None = None,
) -> OpenAlexResult:
    """Run OpenAlex comparison: fetch topics → embedding coverage → save."""
    print("[OpenAlex] run_openalex() called, starting fetch_openalex_topics...", flush=True)
    global_topics = await fetch_openalex_topics()
    print(f"[OpenAlex] fetch complete, got {len(global_topics)} topics. Computing coverage...", flush=True)

    our_coverage, missing_topics = await compute_coverage_embedding(
        global_topics,
        topic_result,
        embedding_api_base=embedding_api_base,
        embedding_model=embedding_model,
    )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    with open(output_path / "global_topics.json", "w") as f:
        json.dump(global_topics, f, indent=2)

    with open(output_path / "coverage.json", "w") as f:
        json.dump(our_coverage, f, indent=2)

    with open(output_path / "missing_topics.json", "w") as f:
        json.dump(missing_topics, f, indent=2)

    logger.info("Saved OpenAlex artifacts to %s", output_path)

    return OpenAlexResult(
        global_topics=global_topics,
        our_coverage=our_coverage,
        missing_topics=missing_topics,
    )
