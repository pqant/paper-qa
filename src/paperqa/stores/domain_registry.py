"""Domain registry: background full-corpus clustering + LLM domain profiles.

The registry feeds the Domain Review page: each profile describes a candidate
research domain with LLM-generated vocabulary (label, S1 anchors, gate
keywords, calibration examples, venues) plus corpus and OpenAlex counts. It
is stored as JSON under data/api_state/domain_registry.json (override with
DOMAIN_REGISTRY_PATH) and is separate from the per-run BERTopic artifacts.

Refresh runs as a background job: BERTopic fit over the FULL corpus (no S1
prefilter, unlike the run pipeline which clusters the relevant slice), then
per-cluster LLM profiling. Single-flight: while one worker runs, start_refresh
returns False instead of launching a second one. External data lands in this
registry only; the main corpus collection stays read-only (Task 11 guard).
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import json
import logging
import os
import re
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# A domain is only runnable when at least this many unique corpus papers match
# its anchors (same floor the "needs_material" list threshold uses).
MIN_MATERIAL_PAPERS = 15

# Top N clusters that get LLM profiling per refresh.
MAX_PROFILES = 60

# A "running" refresh whose updated_at is older than this is assumed to come
# from a crashed worker; start_refresh takes over instead of blocking forever
# (F9). Comfortably above the minutes-long BERTopic fit + LLM profiling.
_REFRESH_STALE_SECONDS = int(os.getenv("DOMAIN_REGISTRY_REFRESH_STALE_SECONDS", "3600"))

_MODEL_PREFIXES = ("openai/", "azure/", "claude/", "gemini/")


@dataclass
class DomainProfile:
    """One candidate research domain with generated vocabulary and counts."""

    key: str
    label: str
    anchors: list[str] = field(default_factory=list)
    gate_keywords: list[str] = field(default_factory=list)
    examples: list[dict] = field(default_factory=list)
    venues: str = ""
    corpus_paper_count: int = 0
    openalex: dict | None = None
    status: str = "needs_material"  # run_ok | needs_material | stale

    @classmethod
    def from_dict(cls, data: dict) -> "DomainProfile":
        """Rebuild a profile from its stored dict, ignoring unknown keys so
        future registry fields never break older code paths."""
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})

    def to_gate(self):
        """Build the per-run DomainGate (Task 6 type) from this profile.

        The route calls this instead of inlining the construction (F8). Blank
        entries are dropped so a profile of empty strings falls back to the
        DomainGate defaults rather than feeding them to the keyword matcher."""
        from paperqa.stores.gap_assessment import DomainGate

        defaults = DomainGate()
        keywords = [str(k).strip() for k in self.gate_keywords if str(k).strip()]
        venues = str(self.venues or "").strip()
        return DomainGate(
            keywords=keywords or list(defaults.keywords),
            examples=list(self.examples) or None,
            venues=venues or defaults.venues,
        )


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _registry_path() -> Path:
    env = os.getenv("DOMAIN_REGISTRY_PATH")
    if env:
        return Path(env)
    # paper-qa is checked out under the connector root:
    # .../connector/paper-qa/src/paperqa/stores/domain_registry.py -> connector/data/api_state
    connector_root = Path(__file__).resolve().parents[4]
    return connector_root / "data" / "api_state" / "domain_registry.json"


def _empty_registry() -> dict:
    return {
        "domains": [],
        "selected_key": None,
        "refresh": {"state": "idle", "pct": 0, "error": None, "updated_at": None},
    }


def load_registry() -> dict:
    """Read the registry; a missing or corrupt file yields an empty registry."""
    path = _registry_path()
    if not path.exists():
        return _empty_registry()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("domain registry unreadable (%s); starting empty", exc)
        return _empty_registry()
    reg = _empty_registry()
    reg["domains"] = data.get("domains", [])
    reg["selected_key"] = data.get("selected_key")
    refresh = data.get("refresh") or {}
    reg["refresh"].update({k: v for k, v in refresh.items() if k in reg["refresh"]})
    return reg


def save_registry(reg: dict) -> None:
    path = _registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitize_label(raw: Any) -> str:
    """Strip control characters, collapse whitespace, cap at 120 chars."""
    # Deleted outright (not replaced with a space) so a control character in
    # the middle of a word does not split it.
    text = _CONTROL_CHARS.sub("", str(raw if raw is not None else ""))
    text = re.sub(r"\s+", " ", text).strip()
    return text[:120]


def _slug(label: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")
    return slug[:60] or "domain"


_refresh_task: asyncio.Task | None = None


@contextlib.contextmanager
def _registry_lock():
    """Serialize refresh-state read-modify-write across processes (F9).

    flock is released by the OS if a holder dies, so the lock itself cannot
    strand the registry in a locked state."""
    path = _registry_path().with_suffix(".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "a")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fh, fcntl.LOCK_UN)
        finally:
            fh.close()


def _refresh_is_stale(refresh: dict) -> bool:
    """True when a running refresh stopped heartbeating (crashed worker)."""
    if refresh.get("state") != "running":
        return False
    try:
        dt = datetime.fromisoformat(str(refresh.get("updated_at")))
    except (TypeError, ValueError):
        return True
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - dt).total_seconds() > _REFRESH_STALE_SECONDS


def recover_interrupted_refresh() -> bool:
    """Clear a running flag left behind by a dead process (boot-time only).

    Called before any worker can exist in this process, so any running state
    in the file is a lie from the previous lifetime; mark it interrupted so
    the UI button unlocks and the next click starts a clean worker."""
    with _registry_lock():
        reg = load_registry()
        if reg["refresh"]["state"] != "running":
            return False
        reg["refresh"] = {
            "state": "idle",
            "pct": 0,
            "error": "interrupted by server restart",
            "updated_at": _now_iso(),
        }
        save_registry(reg)
        return True


def start_refresh(**worker_kwargs) -> bool:
    """Launch the background refresh if none is running (single-flight).

    Must be called from a running event loop. Returns False when a worker is
    already in flight; True when this call launched the task. A running state
    that has gone stale is assumed crashed and is taken over (F9).
    """
    global _refresh_task
    with _registry_lock():
        reg = load_registry()
        if reg["refresh"]["state"] == "running" and not _refresh_is_stale(reg["refresh"]):
            return False
        reg["refresh"] = {"state": "running", "pct": 0, "error": None, "updated_at": _now_iso()}
        save_registry(reg)
    _refresh_task = asyncio.create_task(refresh_worker(**worker_kwargs))
    return True


_signals_task: asyncio.Task | None = None


def start_refresh_signals() -> bool:
    """Launch the OpenAlex-only signals refresh if none is running (F9).

    Re-fetches showcase signals for the stored labels without re-clustering
    or LLM profiling. Must be called from a running event loop."""
    global _signals_task
    with _registry_lock():
        reg = load_registry()
        if reg["refresh"]["state"] == "running" and not _refresh_is_stale(reg["refresh"]):
            return False
        reg["refresh"] = {"state": "running", "pct": 0, "error": None, "updated_at": _now_iso()}
        save_registry(reg)
    _signals_task = asyncio.create_task(refresh_signals_worker())
    return True


def _set_refresh(**changes) -> None:
    with _registry_lock():
        reg = load_registry()
        reg["refresh"].update(changes)
        reg["refresh"]["updated_at"] = _now_iso()
        save_registry(reg)


async def refresh_worker(llm_api_base: str | None = None, llm_model: str | None = None) -> None:
    """Rebuild the registry: cluster the full corpus, then profile each cluster."""
    try:
        clusters = await _collect_clusters()
        top = clusters[:MAX_PROFILES]
        _set_refresh(pct=10)

        profiles: list[dict] = []
        for i, cluster in enumerate(top):
            profile = await _profile_cluster(cluster, llm_api_base=llm_api_base, llm_model=llm_model)
            if profile is None:
                continue
            profile.openalex = await _fetch_openalex(profile.label, force=True)
            await _store_intel_seeds(profile)
            profile.corpus_paper_count = await _count_corpus(profile.anchors)
            profile.status = (
                "run_ok" if profile.corpus_paper_count >= MIN_MATERIAL_PAPERS else "needs_material"
            )
            profiles.append(asdict(profile))
            _set_refresh(pct=10 + int(90 * (i + 1) / max(len(top), 1)))

        reg = load_registry()
        reg["domains"] = profiles
        reg["refresh"] = {"state": "idle", "pct": 100, "error": None, "updated_at": _now_iso()}
        save_registry(reg)
        logger.info("domain registry refresh complete: %d profiles", len(profiles))
    except Exception as exc:
        logger.exception("domain registry refresh failed")
        _set_refresh(state="error", error=str(exc)[:200])


async def refresh_signals_worker() -> None:
    """OpenAlex-only pass over the stored labels (no BERTopic, no LLM).

    Per-domain signals are collected first, then written back in one locked
    read-modify-write so listing never renders half-updated cards. A failed
    fetch for a label stores None (the card then renders n/a fields instead
    of repeating stale global numbers)."""
    try:
        reg = load_registry()
        domains = [p for p in reg["domains"] if p.get("label")]
        updates: dict[str, dict | None] = {}
        for i, profile in enumerate(domains):
            key = str(profile.get("key"))
            updates[key] = await _fetch_openalex(str(profile["label"]), force=True)
            _set_refresh(pct=int(100 * (i + 1) / max(len(domains), 1)))
        with _registry_lock():
            fresh = load_registry()
            for stored in fresh["domains"]:
                key = str(stored.get("key"))
                if key in updates:
                    stored["openalex"] = updates[key]
            fresh["refresh"] = {"state": "idle", "pct": 100, "error": None, "updated_at": _now_iso()}
            save_registry(fresh)
        logger.info("domain registry signals refresh complete: %d labels", len(updates))
    except Exception as exc:
        logger.exception("domain registry signals refresh failed")
        _set_refresh(state="error", error=str(exc)[:200])


async def _collect_clusters() -> list[dict]:
    """Return [{"topic_id": int, "sample_text": str}] largest-first.

    Dry-run mode (DOMAIN_REGISTRY_DRYRUN=1) reads a stub clusters JSON so the
    whole pipeline is testable without Qdrant/BERTopic/LLM.
    """
    if os.getenv("DOMAIN_REGISTRY_DRYRUN") == "1":
        stub_path = Path(
            os.getenv("DOMAIN_REGISTRY_STUB_PATH", "test_fixtures/domain_stub_clusters.json")
        )
        raw = json.loads(stub_path.read_text(encoding="utf-8"))
        clusters = []
        for i, entry in enumerate(raw):
            text = entry.get("sample_text") or " ".join(entry.get("chunks", []))
            clusters.append({"topic_id": int(entry.get("topic_id", i)), "sample_text": text})
        return clusters

    from paperqa.stores.bertopic_pipeline import extract_filtered_chunks, fit_bertopic
    from paperqa.stores.domain_filter import EmbeddingDomainFilter

    qdrant_url = os.getenv("QDRANT_URL", "http://10.0.1.17:6333")
    collection = os.getenv("QDRANT_COLLECTION", "paperbridge_glm_v2")
    filt = EmbeddingDomainFilter(
        embedding_api_base=os.getenv("EMBEDDING_API_BASE", "http://10.0.1.17:8082/v1")
    )
    await filt.initialize()

    # Full corpus, no S1 prefilter: the run-time slice is bin-packing biased and
    # would lock the domain list back to bin packing.
    texts, embeddings, years, _scores, _pdfs, _stats = await extract_filtered_chunks(
        domain_filter=filt,
        collection_name=collection,
        qdrant_url=qdrant_url,
        keep_all=True,
    )
    output_dir = _registry_path().parent / "domain_registry_bertopic"
    topic_result = fit_bertopic(texts, embeddings, years, output_dir=str(output_dir))

    buckets: dict[int, list[str]] = {}
    for text, tid in zip(texts, topic_result.chunk_to_topic):
        if tid == -1:
            continue
        buckets.setdefault(int(tid), []).append(text)

    clusters = []
    for tid, bucket in sorted(buckets.items(), key=lambda kv: len(kv[1]), reverse=True):
        sample = " \n ".join(t[:400] for t in bucket[:3])
        clusters.append({"topic_id": tid, "sample_text": sample[:2000]})
    return clusters


_PROFILE_PROMPT = """You are building a research-domain registry for an academic corpus. Below are sample chunks from one topic cluster. Decide which research DOMAIN the cluster represents.

SAMPLE CHUNKS:
{sample}

Return ONLY a valid JSON object, no preamble, no markdown:
{{"label": "domain label, at most 6 words",
  "anchors": ["10 natural-language sentences describing the domain, used for embedding retrieval"],
  "gate_keywords": ["12 lowercase keywords that identify in-domain text"],
  "examples": [
    {{"topic": "example gap title", "stats": "N papers, years, note", "verdict": "worthy, confidence=0.9, reasoning=\\"short reason\\""}},
    {{"topic": "example gap title", "stats": "N papers, years, note", "verdict": "not_worthy, confidence=0.8, reasoning=\\"short reason\\""}},
    {{"topic": "example gap title", "stats": "N papers, years, note", "verdict": "insufficient_evidence, confidence=0.6, reasoning=\\"short reason\\""}},
    {{"topic": "example gap title", "stats": "N papers, years, note", "verdict": "not_worthy, confidence=0.95, reasoning=\\"wrong domain example\\""}}
  ],
  "venues": "TOP, VENUE, NAMES"}}"""


async def _llm_json(
    prompt: str,
    llm_api_base: str | None = None,
    llm_model: str | None = None,
) -> dict | None:
    """One LLM call returning a parsed JSON object or None.

    Callers pass the router-resolved server; env stays only as the fallback
    for manual use (an unreachable default would otherwise produce an empty
    registry with zero profiles)."""
    from paperqa.stores.gap_assessment import _call_llm, _extract_json

    api_base = llm_api_base or os.getenv("LLM_URL", "http://10.0.1.20:8005/v1")
    model = llm_model or os.getenv("LLM_MODEL", "Qwen/Qwen3.6-35B-A3B")
    if not any(model.startswith(p) for p in _MODEL_PREFIXES):
        model = f"openai/{model}"
    texts = await _call_llm(
        prompt=prompt,
        llm_api_base=api_base,
        llm_model=model,
        temperature=0.2,
        max_tokens=1500,
        n=1,
    )
    if not texts:
        return None
    obj = _extract_json(texts[0])
    if obj is None:
        obj = _extract_profile_json(texts[0])
    return obj if isinstance(obj, dict) else None


def _extract_profile_json(text: str) -> dict | None:
    """Lenient extractor for the profile prompt: any balanced JSON object.

    The gate's _extract_json only honors paper_worthy dicts; the profile JSON
    carries no such key and the thinking model emits it as bare prose (measured:
    full JSON after a thinking preamble, no code fences), so brace-scan instead.
    Prefer the dict that looks like a DomainProfile (has "label")."""
    import json as _json

    starts = [i for i, ch in enumerate(text) if ch == "{"]
    best: dict | None = None
    for start in starts:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(text)):
            ch = text[i]
            if esc:
                esc = False
                continue
            if ch == "\\" and in_str:
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = _json.loads(text[start : i + 1])
                    except ValueError:
                        break
                    if isinstance(obj, dict):
                        if "label" in obj:
                            return obj
                        if best is None:
                            best = obj
                    break
    return best


async def _profile_cluster(
    cluster: dict,
    llm_api_base: str | None = None,
    llm_model: str | None = None,
) -> DomainProfile | None:
    """Ask the LLM for a DomainProfile vocabulary for one cluster; None if unusable."""
    prompt = _PROFILE_PROMPT.format(sample=str(cluster.get("sample_text", ""))[:4000])
    try:
        obj = await _llm_json(prompt, llm_api_base=llm_api_base, llm_model=llm_model)
    except Exception as exc:
        logger.warning("profile LLM call failed for topic %s: %s", cluster.get("topic_id"), exc)
        return None
    if not isinstance(obj, dict):
        return None

    label = sanitize_label(obj.get("label"))
    if not label:
        return None
    anchors = [str(a).strip() for a in obj.get("anchors", []) if str(a).strip()][:10]
    gate_keywords = [str(k).strip().lower() for k in obj.get("gate_keywords", []) if str(k).strip()][:12]
    examples = [e for e in obj.get("examples", []) if isinstance(e, dict)][:4]
    venues = sanitize_label(obj.get("venues"))

    key = f"{_slug(label)}-{cluster.get('topic_id', 0)}"
    return DomainProfile(
        key=key,
        label=label,
        anchors=anchors,
        gate_keywords=gate_keywords,
        examples=examples,
        venues=venues,
    )


async def _fetch_openalex(label: str, force: bool = False) -> dict | None:
    """OpenAlex showcase signals via Task 8 module; None on any failure.

    force=True bypasses the 72h OpenAlex cache: both refresh paths must see
    the live API, otherwise a poisoned cache entry survives the fix."""
    try:
        from paperqa.stores.openalex_intel import fetch_signals

        return await fetch_signals(label, force=force)
    except Exception as exc:
        logger.warning("openalex signals unavailable for '%s': %s", label, exc)
        return None


async def _store_intel_seeds(profile: DomainProfile) -> None:
    """Best-effort: land the card's external sample titles into the separate
    openalex_intel collection (spec section 8). The corpus is never a write
    target; a seed-store failure only logs, it never fails the refresh."""
    oa = profile.openalex or {}
    topic_id = oa.get("topic_id")
    titles = [str(t) for t in (oa.get("sample_titles") or []) if str(t).strip()]
    if not topic_id or not titles:
        return
    try:
        from paperqa.stores.openalex_intel import store_intel_docs

        await store_intel_docs(
            str(topic_id),
            [{"title": t, "abstract": "", "doi": ""} for t in titles],
        )
    except Exception as exc:
        logger.warning("openalex_intel seed store failed for '%s': %s", profile.label, str(exc)[:200])


async def _count_corpus(anchors: list[str]) -> int:
    """Unique corpus papers whose chunks clear the S1 bar for these anchors (Task 8)."""
    try:
        from paperqa.stores.openalex_intel import count_corpus_papers

        return int(await count_corpus_papers(anchors))
    except Exception as exc:
        logger.warning("corpus paper count unavailable: %s", exc)
        return 0
