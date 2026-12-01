"""Persistent translations for the Domain Review showcase layer.

Card labels and sample titles are English (registry labels + OpenAlex titles);
when the UI language is TR the strings are translated through the same
bounded direct-httpx LLM path the gap runs use (gap_assessment._call_llm),
and every success is stored under data/api_state/domain_translations.json
(override with TRANSLATIONS_CACHE_PATH) keyed by (lang, sha256(text)). The
cache outlives server restarts and registry refreshes, so already-translated
strings never re-bill the GPU. A failed batch maps to None and the UI keeps
the original text; failures never enter the cache.

This is showcase-only: translation output never feeds worthiness or any run
decision (spec anti-goal 2/3 boundary).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Awaitable, Callable

logger = logging.getLogger(__name__)

_MAX_TEXTS = 400
_BATCH_SIZE = 30
_TRANSLATABLE_LANGS = ("tr",)

LlmCall = Callable[..., Awaitable[list[str]]]


def _cache_path() -> Path:
    env = os.getenv("TRANSLATIONS_CACHE_PATH")
    if env:
        return Path(env)
    connector_root = Path(__file__).resolve().parents[4]
    return connector_root / "data" / "api_state" / "domain_translations.json"


def _key(lang: str, text: str) -> str:
    return f"{lang}|{hashlib.sha256(text.encode('utf-8')).hexdigest()}"


def _load_cache() -> dict:
    path = _cache_path()
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def _store_cache(cache: dict) -> None:
    path = _cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


async def _default_llm(prompt: str, llm_api_base: str, llm_model: str,
                       temperature: float, max_tokens: int, n: int = 1) -> list[str]:
    from paperqa.stores.gap_assessment import _call_llm

    return await _call_llm(
        prompt=prompt, llm_api_base=llm_api_base, llm_model=llm_model,
        temperature=temperature, max_tokens=max_tokens, n=n,
    )


def _build_prompt(texts: list[str], target_lang: str) -> str:
    payload = json.dumps(texts, ensure_ascii=False)
    language = {"tr": "Turkish"}.get(target_lang, target_lang)
    register = ""
    if target_lang == "tr":
        # Owner audit 2026-12-01: showcase Turkish must read like a published
        # Turkish paper, not a literal gloss; invented one-off labels are banned.
        register = (
            " Write in plain natural academic Turkish the way published Turkish "
            'research papers write: use terminology established in the literature '
            '(for example translate "research gap" as "araştırma boşluğu"), never '
            "invent words no Turkish academic actually uses, and render idioms by "
            "their meaning rather than translating them word for word. "
        )
    return (
        f"Translate each academic string below into {language}.{register}Keep technical terms "
        "(model names, algorithm names, dataset names, acronyms) in their original "
        "English form. Output ONLY a JSON array of exactly the same length as the "
        "input array, each element the translated string, no markdown, no preamble.\n"
        f"INPUT JSON: {payload}"
    )


def _parse_array(raw: str, expected_len: int) -> list[str] | None:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = text.strip("`").strip()
        if text.lower().startswith("json"):
            text = text[4:].strip()
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(data, list) or len(data) != expected_len:
        return None
    if not all(isinstance(item, str) for item in data):
        return None
    return data


async def translate_texts(
    texts: list[str],
    target_lang: str,
    *,
    llm_api_base: str,
    llm_model: str,
    llm_call: LlmCall | None = None,
) -> dict[str, str | None]:
    """original text -> translated text (None when unavailable).

    target_lang outside the translatable set ("tr") is identity: the English
    cards already show the originals and the GPU must not be probed for it.
    """
    unique: list[str] = []
    seen: set[str] = set()
    for raw in texts[:_MAX_TEXTS]:
        text = str(raw or "").strip()
        if text and text not in seen:
            seen.add(text)
            unique.append(text)

    if target_lang not in _TRANSLATABLE_LANGS:
        return {t: t for t in unique}

    cache = _load_cache()
    out: dict[str, str | None] = {}
    missing: list[str] = []
    for text in unique:
        hit = cache.get(_key(target_lang, text))
        if isinstance(hit, str) and hit:
            out[text] = hit
        else:
            missing.append(text)

    call = llm_call or _default_llm
    changed = False
    for start in range(0, len(missing), _BATCH_SIZE):
        batch = missing[start:start + _BATCH_SIZE]
        parsed: list[str] | None = None
        try:
            raws = await call(
                prompt=_build_prompt(batch, target_lang),
                llm_api_base=llm_api_base, llm_model=llm_model,
                temperature=0.1, max_tokens=2000,
            )
            if raws:
                parsed = _parse_array(raws[0], len(batch))
        except Exception as exc:  # noqa: BLE001 - one bad batch must not lose the others
            logger.warning("translation batch failed (%s): %s", target_lang, str(exc)[:160])
        if parsed is None:
            for text in batch:
                out[text] = None
            continue
        for text, translated in zip(batch, parsed):
            clean = translated.strip()
            out[text] = clean or None
            if clean:
                cache[_key(target_lang, text)] = clean
                changed = True
    if changed:
        _store_cache(cache)
    return out
