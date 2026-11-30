"""LLM-based topic humanization.

Converts BERTopic raw labels (e.g. "962_boxes_pallet_superboxes_trios")
into meaningful, actionable research gap descriptions.

Each topic is sent to the LLM with its keywords and sample chunk excerpts
so the LLM can infer what the cluster actually represents.

Uses asyncio.gather + Semaphore for parallel LLM calls; when a router is
provided the router governs concurrency (the gap pipeline passes the router
and sizes concurrency from DGX_PARALLEL_REQUESTS).
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any

import httpx

logger = logging.getLogger(__name__)

def _get_domain_name() -> str:
    import os
    return os.environ.get("DOMAIN_NAME", "3D bin packing and container loading optimization")


_HUMANIZE_PROMPT = """You are a research domain expert in {domain_name}.

A topic clustering algorithm (BERTopic) found a topic cluster with these characteristics:

- Raw label: {topic_name}
- Top keywords: {keywords}
- Number of documents in cluster: {chunk_count}
- Sample text excerpts from papers in this cluster:
{sample_text}

Based ONLY on the keywords and sample excerpts above, generate:

1. **title**: A clear, specific research topic title (8-15 words). Must be specific enough that a researcher understands exactly what subfield this covers. Do NOT use generic phrases like "optimization methods" or "novel approaches".

2. **description**: One paragraph (2-4 sentences) explaining:
   - What this research area covers (based on the evidence above)
   - Why the small cluster size ({chunk_count} documents) might indicate a research gap
   - What aspect seems understudied based on the samples

Rules:
- Base your response ONLY on the provided keywords and sample excerpts
- Do NOT invent information not present in the input
- If the topic clearly does NOT relate to {domain_name}, set is_relevant to false
- Title should be in academic English

Return ONLY valid JSON (no markdown, no explanation):
{{"title": "...", "description": "...", "is_relevant": true/false}}"""


async def humanize_topic(
    topic_id: int,
    topic_words: list[str],
    topic_name: str,
    chunk_count: int,
    sample_chunks: list[str],
    llm_api_base: str = "http://10.0.1.20:8005/v1",
    llm_model: str = "Qwen/Qwen3.6-35B-A3B",
    max_retries: int = 3,
    router: Any = None,
) -> dict[str, Any]:
    """Generate human-readable title and description for a BERTopic topic.

    Args:
        topic_id: BERTopic topic number.
        topic_words: Top representative words from BERTopic.
        topic_name: Raw BERTopic label (e.g. "962_boxes_pallet_superboxes_trios").
        chunk_count: Number of documents in this cluster.
        sample_chunks: 3-5 text excerpts from chunks in this cluster.
        llm_api_base: LLM server URL (used only when router is None).
        llm_model: Model identifier (used only when router is None).
        max_retries: Number of retry attempts on transient failures (used only when router is None).
        router: Optional LLMRouter instance. When provided, uses router.chat_completion()
            for server-aware request routing with active connection tracking.

    Returns:
        {"title": "...", "description": "...", "is_relevant": bool}
    """
    sample_text = "\n".join(
        f"  [{i+1}] {chunk[:250].strip()}" for i, chunk in enumerate(sample_chunks[:5])
    )
    if not sample_text.strip():
        sample_text = "  (no sample excerpts available)"

    prompt = _HUMANIZE_PROMPT.format(
        domain_name=_get_domain_name(),
        topic_name=topic_name,
        keywords=", ".join(topic_words[:12]),
        chunk_count=chunk_count,
        sample_text=sample_text,
    )

    # ── Fast path: use router (with retry loop) ──
    if router is not None:
        last_error = None
        for attempt in range(max_retries + 1):
            try:
                data = await router.chat_completion(
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=4096,
                    temperature=0.1,
                    timeout=120.0,
                )
                msg = data["choices"][0]["message"]
                content = msg.get("content", "") or ""
                reasoning = msg.get("reasoning_content", "") or ""
                result = _extract_json(content) or _extract_json(reasoning)
                if result and "title" in result:
                    return {
                        "title": result["title"],
                        "description": result.get("description", ""),
                        "is_relevant": result.get("is_relevant", True),
                    }
                # Couldn't extract JSON — retry silently
                last_error = "couldn't extract JSON from LLM response"
            except Exception as e:
                last_error = e
                if attempt < max_retries:
                    wait = 2 ** (attempt + 1)  # 2s, 4s, 8s
                    await asyncio.sleep(wait)
    else:
        # ── Slow path: direct httpx call (no router tracking) ──
        last_error = None
        for attempt in range(max_retries + 1):
            try:
                async with httpx.AsyncClient(timeout=120.0) as client:
                    response = await client.post(
                        f"{llm_api_base}/chat/completions",
                        json={
                            "model": llm_model,
                            "messages": [{"role": "user", "content": prompt}],
                            "max_tokens": 4096,
                            "temperature": 0.1,
                        },
                    )
                    response.raise_for_status()

                    msg = response.json()["choices"][0]["message"]
                    content = msg.get("content", "") or ""
                    reasoning = msg.get("reasoning_content", "") or ""

                    result = _extract_json(content) or _extract_json(reasoning)
                    if result and "title" in result:
                        return {
                            "title": result["title"],
                            "description": result.get("description", ""),
                            "is_relevant": result.get("is_relevant", True),
                        }

                # Response OK but couldn't extract JSON — retry silently
                last_error = "couldn't extract JSON from LLM response"

            except Exception as e:
                error_str = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
                last_error = error_str
                if attempt < max_retries:
                    wait = 2 ** (attempt + 1)  # 2s, 4s, 8s
                    await asyncio.sleep(wait)

    # All attempts failed — silent fallback
    clean_reason = _sanitize_error(last_error)
    logger.debug(
        "Topic %d (%s) using fallback (%s)",
        topic_id, topic_name[:40], clean_reason,
    )

    return _fallback_humanize(topic_words, topic_name, chunk_count)


def _sanitize_error(exc_or_str) -> str:
    """Convert raw exception to a clean, user-facing reason string."""
    if not exc_or_str:
        return "LLM unavailable"
    if isinstance(exc_or_str, Exception):
        name = type(exc_or_str).__name__
        msg = str(exc_or_str)
    else:
        name = ""
        msg = str(exc_or_str)
    combined = (name + " " + msg).lower()
    if "connect" in combined:
        return "server unreachable"
    if "timeout" in combined:
        return "server timed out"
    if "json" in combined or "extract" in combined:
        return "model output invalid — keyword label used"
    # Fallback: return a safe, clean message
    if exc_or_str:
        return str(exc_or_str)
    return "unknown error"


def _extract_json(text: str) -> dict | None:
    """Robustly extract JSON from LLM response that may contain markdown fences or thinking."""
    import re
    if not text or not text.strip():
        return None

    cleaned = text.strip()

    # Strip ALL thinking/reasoning tags (models use <thinking>, <antThinking>, etc.)
    cleaned = re.sub(r'<[aA]nt?Thinking[^>]*>.*?</[aA]nt?Thinking>', '', cleaned, flags=re.DOTALL)

    # Try extracting JSON from ```json ... ``` code blocks first
    code_matches = re.findall(r'```(?:json)?\s*\n?(.*?)\n?```', cleaned, re.DOTALL)
    for match in code_matches:
        try:
            parsed = json.loads(match.strip())
            if isinstance(parsed, dict) and "title" in parsed:
                return parsed
        except json.JSONDecodeError:
            continue

    # Strip ``` fences from entire text
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()

    # Find {"title"...} pattern — always look for title key
    start = cleaned.rfind('{"title"')
    if start == -1:
        start = cleaned.rfind('{"title"')  # duplicate, kept for compat
    if start == -1:
        # Try "title" with any key order (e.g. "description" before "title")
        lower = cleaned.lower()
        idx = lower.rfind('"title"')
        if idx != -1:
            brace = cleaned.rfind("{", 0, idx + 1)
            if brace != -1:
                start = brace
    # No "title" found — not our expected JSON
    if start == -1:
        return None

    end = cleaned.rfind("}")
    if end == -1 or end <= start:
        return None

    # Try direct parse
    try:
        result = json.loads(cleaned[start:end + 1])
        if isinstance(result, dict) and "title" in result:
            return result
        return None
    except json.JSONDecodeError:
        pass

    # Try shrinking from the end
    for i in range(end, start, -1):
        try:
            result = json.loads(cleaned[start:i + 1])
            if isinstance(result, dict) and "title" in result:
                return result
        except json.JSONDecodeError:
            continue
    return None


def _fallback_humanize(
    topic_words: list[str],
    topic_name: str,
    chunk_count: int,
) -> dict[str, Any]:
    """Deterministic fallback when LLM is unavailable.

    Cleans BERTopic label into a readable format without LLM.
    """
    # Remove numeric prefix (e.g. "962_" from "962_boxes_pallet_superboxes_trios")
    parts = topic_name.split("_", 1)
    if len(parts) > 1 and parts[0].isdigit():
        core = parts[1]
    else:
        core = topic_name

    # Filter meaningful words
    clean_words = [
        w.strip() for w in core.split("_")
        if len(w.strip()) >= 3 and w.strip().isalpha()
    ]

    if not clean_words:
        clean_words = [w for w in topic_words if len(w) >= 3 and w.isalpha()][:6]

    title = " ".join(w.capitalize() for w in clean_words[:6])
    if not title:
        title = f"Topic Cluster {topic_name}"

    return {
        "title": title,
        "description": (
            f"Topic cluster with {chunk_count} documents. "
            f"Keywords: {', '.join(topic_words[:8])}. "
            f"LLM humanization unavailable — showing keyword-based label."
        ),
        "is_relevant": True,
    }


async def humanize_topics_batch(
    topics_data: list[dict[str, Any]],
    llm_api_base: str = "http://10.0.1.20:8005/v1",
    llm_model: str = "Qwen/Qwen3.6-35B-A3B",
    max_concurrent: int = 1,  # direct (non-router) mode stays serial; router mode ignores this
    timeout: float = 60.0,
    router: Any = None,
    on_done: Any = None,
) -> dict[str, dict[str, Any]]:
    """Humanize multiple topics in parallel using asyncio.gather + Semaphore.

    Args:
        topics_data: List of dicts, each with:
            - key (str) — unique identifier for result mapping
            - topic_id (int) — BERTopic topic id (for logging)
            - words (list[str])
            - name (str) — raw BERTopic label
            - chunk_count (int)
            - sample_chunks (list[str]) — text excerpts
        llm_api_base: LLM server URL.
        llm_model: Model identifier.
        max_concurrent: Maximum simultaneous LLM calls in direct (non-router) mode.
            Ignored when router is provided (router manages concurrency).
        timeout: Timeout per LLM call in seconds (default 60).
        router: Optional LLMRouter instance. When provided, requests go through the router
            for server-aware load balancing and active connection tracking.

    Returns:
        {key: {"title": ..., "description": ..., "is_relevant": ...}}
    """
    import time as _time

    results: dict[str, dict[str, Any]] = {}
    completed: int = 0
    success_count = 0
    fallback_count = 0

    # Only use local semaphore when NOT using a router (router has its own concurrency control)
    use_router = router is not None
    semaphore = asyncio.Semaphore(max_concurrent) if not use_router else None

    effective_max = max_concurrent if not use_router else "∞ (router)"
    logger.info(
        "Starting topic humanization: %d topics (max_concurrent=%s, router=%s) — ETA: ~%d min",
        len(topics_data), effective_max, use_router,
        max(1, len(topics_data) * 30 // 60),  # ~30s per topic
    )

    async def _humanize_one(i: int, topic: dict[str, Any]):
        nonlocal completed, success_count, fallback_count
        key = topic.get("key", str(topic.get("topic_id", i)))
        tid = topic.get("topic_id", i)
        t0 = _time.time()

        if use_router:
            result = await humanize_topic(
                topic_id=tid,
                topic_words=topic["words"],
                topic_name=topic["name"],
                chunk_count=topic["chunk_count"],
                sample_chunks=topic.get("sample_chunks", []),
                router=router,
            )
        else:
            async with semaphore:
                result = await humanize_topic(
                    topic_id=tid,
                    topic_words=topic["words"],
                    topic_name=topic["name"],
                    chunk_count=topic["chunk_count"],
                    sample_chunks=topic.get("sample_chunks", []),
                    llm_api_base=llm_api_base,
                    llm_model=llm_model,
                )

        elapsed = _time.time() - t0
        completed += 1
        if result.get("description", "").startswith("LLM humanization unavailable"):
            fallback_count += 1
            logger.info(
                "[%d/%d] Topic %d — fallback (%.1fs)", completed, len(topics_data), tid, elapsed,
            )
        else:
            success_count += 1
            logger.info(
                "[%d/%d] Topic %d — success (%.1fs)", completed, len(topics_data), tid, elapsed,
            )
        if on_done:
            try:
                await on_done(completed, len(topics_data))
            except Exception:
                pass
        return key, result

    tasks = [
        _humanize_one(i, topic)
        for i, topic in enumerate(topics_data)
    ]
    batch_results = await asyncio.gather(*tasks, return_exceptions=True)

    for i, item in enumerate(batch_results):
        if isinstance(item, Exception):
            fallback_count += 1
            err_msg = str(item)
            if "connect" in err_msg.lower() or "ConnectError" in err_msg:
                err_msg = "server unreachable"
            elif "timeout" in err_msg.lower():
                err_msg = "timed out"
            logger.debug(
                "[%d/%d] Topic %d — using fallback (%s)",
                i + 1, len(topics_data), topics_data[i].get("topic_id", "?"), err_msg,
            )
            key = topics_data[i].get("key", str(topics_data[i].get("topic_id", i)))
            results[key] = _fallback_humanize(
                topics_data[i]["words"],
                topics_data[i]["name"],
                topics_data[i]["chunk_count"],
            )
        else:
            key, result = item
            results[key] = result

    logger.info(
        "Topic humanization complete: %d success, %d fallback (total=%d)",
        success_count, fallback_count, len(results),
    )
    return results
