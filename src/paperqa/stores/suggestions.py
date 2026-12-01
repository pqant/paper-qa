"""Live research-topic suggestions for the Domain Review showcase layer.

One click asks the LLM for the three most promising NEXT topics for the
group. The recommendation is grounded ONLY in the measured evidence handed
over with the prompt (registry labels + per-card OpenAlex signals), so the
advisor talks to the data of this exact moment: there is deliberately no
cache, every click sees the current registry state.

This is showcase-only: suggestion output never feeds worthiness or any run
decision (spec anti-goal 2/3 boundary). A failed or malformed answer raises
SuggestionsUnavailable; the route answers 502 and the UI keeps its original
state.
"""

from __future__ import annotations

import json
import logging
from typing import Awaitable, Callable

logger = logging.getLogger(__name__)

LlmCall = Callable[..., Awaitable[list[str]]]

_EXPECTED_COUNT = 3
_LANG_NAMES = {"en": "English", "tr": "Turkish"}

# The one job instruction is fixed English (stable behaviour across models);
# only the OUTPUT language follows the UI locale, and technical terms stay in
# their original English form per the project language rule.
_PROMPT_TEMPLATE = (
    "You are a research strategy advisor for a group that publishes on container "
    "loading, packing and combinatorial optimization. Recommend the three most "
    "promising NEXT research topics for this group.\n"
    "Rules:\n"
    "1. Base every recommendation ONLY on the measured evidence given below. Never "
    "invent numbers or cite sources that are not in the evidence.\n"
    "2. Return exactly {count} topics. Each must be a NEW topic that is not the "
    "same as, and not a near-duplicate of, ANY label in existing_labels. A near "
    "duplicate (same problem, cosmetic wording change) is an invalid answer.\n"
    "3. Each rationale is 2-3 sentences written in {language} and must cite at "
    "least one measured signal value from the evidence (corpus_papers, outside_3y, "
    "growth_pct_per_year, survey_count or gap_phrase_count).\n"
    "4. Keep technical terms (algorithm names, model names, dataset names, "
    "acronyms) in their original English form.\n"
    "5. Output ONLY a JSON array of exactly {count} objects with keys 'title' and "
    "'rationale'. No markdown fences, no prose outside the JSON.\n"
    "EVIDENCE JSON: {evidence}"
)


class SuggestionsUnavailable(Exception):
    """The LLM answer could not be turned into exactly 3 usable topics."""


async def _default_llm(prompt: str, llm_api_base: str, llm_model: str,
                       temperature: float, max_tokens: int, n: int = 1,
                       chat_template_kwargs: dict | None = None) -> list[str]:
    from paperqa.stores.gap_assessment import _call_llm

    return await _call_llm(
        prompt=prompt, llm_api_base=llm_api_base, llm_model=llm_model,
        temperature=temperature, max_tokens=max_tokens, n=n,
        chat_template_kwargs=chat_template_kwargs,
    )


def _build_prompt(lang: str, evidence: dict) -> str:
    language = _LANG_NAMES.get(lang, _LANG_NAMES["en"])
    return _PROMPT_TEMPLATE.format(
        count=_EXPECTED_COUNT,
        language=language,
        evidence=json.dumps(evidence, ensure_ascii=False),
    )


def _parse_topics(raw: str) -> list[dict]:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = text.strip("`").strip()
        if text.lower().startswith("json"):
            text = text[4:].strip()
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        raise SuggestionsUnavailable("suggestion output is not JSON")
    if not isinstance(data, list) or len(data) != _EXPECTED_COUNT:
        raise SuggestionsUnavailable(
            f"expected {_EXPECTED_COUNT} suggestions, got {len(data) if isinstance(data, list) else type(data).__name__}"
        )
    topics: list[dict] = []
    for item in data:
        if not isinstance(item, dict):
            raise SuggestionsUnavailable("suggestion item is not an object")
        title = str(item.get("title") or "").strip()
        rationale = str(item.get("rationale") or "").strip()
        if not title or not rationale:
            raise SuggestionsUnavailable("suggestion item missing title or rationale")
        topics.append({"title": title, "rationale": rationale})
    return topics


async def generate_suggestions(
    lang: str,
    evidence: dict,
    *,
    llm_api_base: str,
    llm_model: str,
    llm_call: LlmCall | None = None,
) -> list[dict]:
    """Three {title, rationale} topics for the UI locale, generated live."""
    call = llm_call or _default_llm
    prompt = _build_prompt(lang, evidence)
    try:
        # thinking off: the measured-evidence prompt makes the model's internal
        # reasoning so long it exhausts the whole token budget and never
        # starts the answer (measured cp-319: finish_reason=length, 4000
        # reasoning tokens, empty content). The 8000 budget keeps headroom
        # for servers that ignore the thinking switch.
        raws = await call(
            prompt=prompt, llm_api_base=llm_api_base, llm_model=llm_model,
            temperature=0.4, max_tokens=8000,
            chat_template_kwargs={"enable_thinking": False},
        )
    except SuggestionsUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001 - any transport failure maps to 502
        logger.warning("suggestions llm call failed: %s", str(exc)[:200])
        raise SuggestionsUnavailable(str(exc)[:200])
    if not raws:
        raise SuggestionsUnavailable("empty llm answer")
    return _parse_topics(raws[0])
