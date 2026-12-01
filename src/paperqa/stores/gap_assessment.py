"""
Gap Paper Worthiness Assessment

Uses LLM to assess whether a gap candidate has potential for paper publication.
CRITICAL: LLM provides RECOMMENDATION only, NOT final decisions.
All assessments are verified against concrete evidence.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from statistics import median
from typing import Any

logger = logging.getLogger(__name__)

# Accepted "paper_worthy" labels; samples with anything else are not voted on.
_VALID_PAPER_WORTHY = ("worthy", "not_worthy", "insufficient_evidence")


def _majority_verdict(verdicts: list[str], confidences: list[float]) -> tuple[str, float]:
    """Strict-majority label over sampled verdicts; no strict majority falls back to
    "insufficient_evidence". Confidence is the median over all sample confidences."""
    if not verdicts:
        return "insufficient_evidence", 0.0

    counts = Counter(verdicts)
    top = max(counts.values())
    winners = [v for v, c in counts.items() if c == top]
    med = float(median(confidences)) if confidences else 0.0

    if len(winners) == 1:
        return winners[0], med
    return "insufficient_evidence", med


# Deterministic keyword gate used when no per-run DomainGate is supplied;
# identical to the pre-per-run-domain hardcoded list.
_DEFAULT_GATE_KEYWORDS: list[str] = [
    "bin", "pack", "packing", "container", "load", "loading",
    "pallet", "palletizing", "knapsack", "cutting", "stock",
    "3d", "three-dimensional", "warehouse", "stowage",
]

_DEFAULT_GATE_VENUES = "GECCO, ALIOR, PACK"


@dataclass
class DomainGate:
    """Per-run domain gate vocabulary for the assessment prompt and checks.

    Defaults reproduce the historical bin-packing constants exactly, so a run
    without a gate behaves byte-identically to the pre-per-run-domain engine.
    examples=None keeps the built-in calibration block; a list of 4 dicts with
    keys topic/stats/verdict replaces it for custom domains.
    """

    keywords: list[str] = field(default_factory=lambda: list(_DEFAULT_GATE_KEYWORDS))
    examples: list[dict] | None = None
    venues: str = _DEFAULT_GATE_VENUES


@dataclass
class PaperWorthinessAssessment:
    """LLM's assessment of a gap's paper potential."""

    # Assessment result
    paper_worthy: str  # "worthy", "not_worthy", "insufficient_evidence"

    # Confidence in the assessment (0.0-1.0)
    confidence: float = 0.0

    # Recommended paper type
    recommended_paper_type: str | None = None  # "survey", "algorithm", "application", "theory"

    # LLM's reasoning (must cite specific evidence)
    reasoning: str = ""

    # Potential concerns
    concerns: list[str] = None

    # Suggested focus for the paper
    suggested_focus: str | None = None

    # Gap explanation — what's actually missing in the literature
    gap_explanation: str | None = None

    # Verification status
    evidence_verified: bool = False
    verification_notes: str | None = None

    # True when the LLM never returned parseable JSON (visibility only)
    llm_failed: bool = False

    # B4: per-sample "paper_worthy" labels behind the majority verdict
    sample_verdicts: list[str] = None

    def __post_init__(self):
        if self.concerns is None:
            self.concerns = []
        if self.sample_verdicts is None:
            self.sample_verdicts = []


async def assess_gap_worthiness(
    gap: "GapCandidate",  # Type hint as string to avoid circular import
    evidence: "DetailedEvidence",
    llm_api_base: str,
    llm_model: str = "",
    domain: str | None = None,
    gate: "DomainGate | None" = None,
) -> PaperWorthinessAssessment:
    """
    Assess whether a gap candidate has potential for paper publication.

    CRITICAL DESIGN DECISIONS:
    1. LLM provides RECOMMENDATION only, NOT final decisions
    2. Assessment is based ONLY on provided evidence
    3. LLM must CITE specific evidence in reasoning
    4. Assessment is verified against evidence constraints

    Args:
        gap: The gap candidate to assess
        evidence: Detailed evidence collected for this gap
        llm_api_base: LLM server endpoint
        llm_model: Model to use for assessment

    Returns:
        PaperWorthinessAssessment with LLM's recommendation
    """
    if not llm_model:
        import os
        llm_model = os.getenv("LLM_MODEL", "Qwen/Qwen3.6-35B-A3B")
    # litellm requires a provider prefix for local OpenAI-compatible servers.
    # If the model name doesn't start with a known provider, prepend "openai/".
    if not any(llm_model.startswith(p) for p in ("openai/", "azure/", "claude/", "gemini/")):
        llm_model = f"openai/{llm_model}"

    domain_name = get_domain_name(domain)
    prompt = _build_assessment_prompt(gap, evidence, domain_name=domain_name, gate=gate)

    # Retry up to 3 times if LLM fails to produce valid JSON
    max_retries = 3
    last_error: Exception | None = None

    for attempt in range(max_retries):
        try:
            t0 = time.monotonic()
            samples = await _call_llm(
                prompt=prompt,
                llm_api_base=llm_api_base,
                llm_model=llm_model,
                temperature=0.25,  # B4: n=3 sampling at 0.25 damps single-shot verdict noise
                max_tokens=2000,
                n=3,
            )
            elapsed = time.monotonic() - t0

            # Parse each sample - LLM may wrap JSON in markdown fences or preamble
            parsed: list[dict] = []
            for text in samples:
                obj = _extract_json(text)
                if obj and obj.get("paper_worthy") in _VALID_PAPER_WORTHY:
                    parsed.append(obj)
            if not parsed:
                raise ValueError(f"No parseable verdict JSON in {len(samples)} LLM samples")

            verdicts = [str(o["paper_worthy"]) for o in parsed]
            confidences = [float(o.get("confidence", 0.0) or 0.0) for o in parsed]
            paper_worthy, confidence = _majority_verdict(verdicts, confidences)

            # Detail fields (reasoning etc.) come from the first sample matching the
            # majority label; on a tie fallback the first parsed sample is used.
            chosen = next(
                (o for o in parsed if str(o["paper_worthy"]) == paper_worthy), parsed[0]
            )

            assessment = PaperWorthinessAssessment(
                paper_worthy=paper_worthy,
                confidence=confidence,
                recommended_paper_type=chosen.get("recommended_paper_type"),
                reasoning=chosen.get("reasoning", ""),
                concerns=chosen.get("concerns", []),
                suggested_focus=chosen.get("suggested_focus"),
                gap_explanation=chosen.get("gap_explanation"),
                sample_verdicts=verdicts,
            )
            logger.info("S7 assessment samples %s in %.1fs", verdicts, elapsed)

            # Verify assessment against evidence (passes gap for domain check)
            _verify_assessment_against_evidence(assessment, evidence, gap, gate=gate, domain_name=domain_name)

            return assessment

        except Exception as e:
            last_error = e
            if attempt < max_retries - 1:
                wait = 2 ** (attempt + 1)  # 2s, 4s
                await asyncio.sleep(wait)

    # All retries exhausted: visible fallback, warning + flag on the record
    logger.warning("LLM assessment fallback for '%s' after %d retries: %s", gap.title, max_retries, last_error)
    return PaperWorthinessAssessment(
        paper_worthy="insufficient_evidence",
        confidence=0.0,
        reasoning="Assessment unavailable — will be reviewed manually.",
        evidence_verified=False,
        verification_notes="LLM call failed — manual review required",
        llm_failed=True,
    )


def _build_assessment_prompt(
    gap: "GapCandidate",
    evidence: "DetailedEvidence",
    domain_name: str | None = None,
    gate: "DomainGate | None" = None,
) -> str:
    """Build the LLM assessment prompt.

    domain_name/gate default to the historical constants; with both at their
    defaults the output is byte-identical to the pre-per-run-domain prompt
    (pinned by test_domain_resolve against the reference fixture).
    """
    if domain_name is None:
        domain_name = get_domain_name()
    if gate is None:
        gate = DomainGate()

    # Format evidence summary — show ALL supporting chunks (up to 15) for real differentiation
    evidence_summary = f"""
EVIDENCE SUMMARY:
- Gap Type: {gap.gap_type}
- Supporting Chunks: {evidence.total_chunks}
- Unique Papers: {evidence.unique_papers}
- Coverage Ratio: {evidence.coverage_ratio:.4f}
- Year Span: {min(evidence.unique_years) if evidence.unique_years else 'N/A'}-{max(evidence.unique_years) if evidence.unique_years else 'N/A'}
- Yearly Distribution: {evidence.yearly_distribution}

TOP RELEVANT PAPERS (by highest chunk score):
"""

    for i, paper in enumerate(evidence.top_relevant_papers[:10], 1):
        evidence_summary += f"\n{i}. [{paper.get('pdf_hash', '?')[:12]}...] score={paper.get('relevance_score', 0):.3f}"

    evidence_summary += "\n\nSAMPLE EVIDENCE CHUNKS (top 15 by relevance):\n"

    for i, chunk in enumerate(evidence.supporting_chunks[:15], 1):
        evidence_summary += f"\n[{i}] score={chunk.relevance_score:.3f} | {chunk.pdf_name[:30]} p.{chunk.page_num}\n    {chunk.text[:300]}...\n"

    if not evidence.supporting_chunks:
        evidence_summary += "\nNo supporting chunks found in corpus.\n"

    # Build domain relevance check
    domain_terms = domain_name.lower()
    core_terms_str = " ".join(gap.core_terms).lower()

    # Build the full prompt with explicit scoring rubric and calibration examples
    prompt = f"""You are a senior academic reviewer at a top-tier conference ({gate.venues}) specializing in {domain_name}.

CRITICAL: Your assessment MUST be about {domain_name}. If the gap is about a different field (electricity, drones, biology, etc), mark it "not_worthy" with confidence 0.9.

Evaluate this research gap for paper publication potential.

GAP INFORMATION:
Type: {gap.gap_type}
Title: {gap.title}
Description: {gap.description}
Core Terms: {gap.core_terms}

{evidence_summary}

---

CALIBRATION EXAMPLES (use these to calibrate your scoring):

Example A: "3D EBP with item rotation and multi-orientation" — 32 papers, 2015-2025, all chunks discuss rotation constraints
→ worthy, confidence=0.92, reasoning="Large corpus, specific problem, active research"

Example B: "Genetic algorithms for VRP" — 12 papers, 2010-2018, chunks mention VRP but not loading constraints
→ not_worthy, confidence=0.80, reasoning="Already well-studied area, no clear gap, stale"

Example C: "Quantum computing for logistics" — 4 papers, 2022-2024, chunks are too theoretical
→ insufficient_evidence, confidence=0.60, reasoning="Only 4 papers, too speculative"

Example D: "UAV energy optimization" — 25 papers, 2018-2024, excellent evidence but WRONG DOMAIN
→ not_worthy, confidence=0.95, reasoning="Excellent topic but not bin packing/container loading"

---

SCORING RUBRIC — calibrate using these tiers:

| Confidence | Meaning | When to use |
|------------|---------|-------------|
| 0.90-1.00  | Excellent | >=20 papers, 5+ year span, VERY specific problem (e.g., "3D EBP with rotation + stacking") |
| 0.80-0.89  | Very good | >=15 papers, specific problem, recent activity |
| 0.70-0.79  | Good | >=10 papers, specific problem, in-domain. This is the MOST COMMON tier for worthy gaps. |
| 0.55-0.69  | Marginal | 5-9 papers, OR problem too broad, OR already partially addressed |
| 0.40-0.54  | Weak | <5 papers, too vague |
| 0.00-0.39  | Not viable | Off-domain, no evidence, already solved |

PAPER_WORTHY DECISION:
- "worthy" -> confidence >= 0.70 AND >= 10 unique papers AND directly about {domain_name}
- "not_worthy" -> wrong domain (confidence=0.95), already well-studied with no gap, or problem too narrow/solved
- "insufficient_evidence" -> < 10 papers, OR no supporting chunks, OR cannot verify from evidence

CRITICAL CALIBRATION: A gap with exactly 10 papers, specific to our domain, and recent activity should get confidence=0.72-0.75. Don't default everything to 0.82.

CRITERIA (score each 1-5):
1. DOMAIN_RELEVANCE: Is this ACTUALLY about {domain_name}? If NO → not_worthy, confidence=0.9
2. SPECIFICITY: Concrete problem? ("3D EBP with rotation" > "optimization approaches")
3. EVIDENCE: >=10 unique papers in a real research area?
4. ACTIONABILITY: Could a PhD student start tomorrow?
5. TIMELINESS: Recent activity within last 3 years?

IMPORTANT:
- Score domain relevance FIRST. If gap is not about {domain_name}, return not_worthy immediately.
- Use the FULL confidence range. DO NOT cluster everything at 0.75-0.78.
- Cite specific chunk numbers [1],[2] in reasoning.

Return ONLY a valid JSON object, no preamble, no explanation, no markdown:
{{
    "paper_worthy": "worthy" or "not_worthy" or "insufficient_evidence",
    "confidence": 0.0-1.0,
    "recommended_paper_type": "survey" or "algorithm" or "application" or "theory" or null,
    "reasoning": "Step 1: Is this about {domain_name}? Step 2: Which rubric tier? Step 3: Cite chunks [1],[2].",
    "concerns": ["Wrong domain? Too few papers? Stale? Too broad? Already solved?"],
    "suggested_focus": "If worthy: exact title/angle. Be specific.",
    "gap_explanation": "Literatürde tam olarak NE eksik? Hangi spesifik problem çözülmüş değil? 2-3 cümlede açıkla."
}}
"""
    if gate.examples:
        # Custom calibration block for per-run domains; the default path keeps
        # the block above untouched so the reference fixture stays byte-valid.
        lines = []
        for letter, ex in zip("ABCD", gate.examples):
            lines.append(f'Example {letter}: "{ex["topic"]}" - {ex["stats"]}\n→ {ex["verdict"]}')
        block = "CALIBRATION EXAMPLES (use these to calibrate your scoring):\n\n" + "\n\n".join(lines)
        start = prompt.index("CALIBRATION EXAMPLES")
        end = prompt.index("\n\n---", start)
        prompt = prompt[:start] + block + prompt[end:]
    return prompt


def _verify_assessment_against_evidence(
    assessment: PaperWorthinessAssessment,
    evidence: "DetailedEvidence",
    gap: "GapCandidate | None" = None,
    gate: "DomainGate | None" = None,
    domain_name: str | None = None,
) -> None:
    """
    Verify LLM assessment against evidence constraints.

    This prevents LLM from making claims that contradict the evidence.
    Also enforces domain relevance — non-domain gaps cannot be "worthy".
    """
    notes = []

    # Rule 0: Domain relevance check — worthy gaps MUST be about our domain
    if assessment.paper_worthy == "worthy" and gap is not None:
        domain_ok = _check_domain_relevance(gap, assessment, gate)
        if not domain_ok:
            assessment.paper_worthy = "not_worthy"
            assessment.confidence = min(assessment.confidence, 0.5)
            notes.append(
                "Assessment changed to 'not_worthy': gap appears to be outside "
                f"target domain ({domain_name or get_domain_name()})."
            )

    # Rule 1: If < 10 papers, cannot be "worthy" with high confidence
    if evidence.unique_papers < 10 and assessment.paper_worthy == "worthy":
        notes.append(
            f"Assessment marked 'worthy' but only {evidence.unique_papers} papers found. "
            "Consider lowering confidence or changing to 'insufficient_evidence'."
        )
        assessment.confidence = min(assessment.confidence, 0.5)

    # Rule 2: If no supporting chunks, must be "insufficient_evidence"
    if evidence.total_chunks == 0 and assessment.paper_worthy == "worthy":
        assessment.paper_worthy = "insufficient_evidence"
        notes.append(
            "Assessment changed to 'insufficient_evidence' due to no supporting chunks."
        )

    # Rule 3: Very low coverage ratio suggests limited foundation
    if evidence.coverage_ratio < 0.001 and assessment.confidence > 0.7:
        notes.append(
            f"Very low coverage ratio ({evidence.coverage_ratio:.4f}) but high confidence "
            f"({assessment.confidence:.2f}). Consider recalibrating."
        )

    # Rule 4: Check reasoning cites evidence
    if assessment.reasoning:
        has_evidence_reference = (
            "chunk" in assessment.reasoning.lower() or
            "paper" in assessment.reasoning.lower() or
            "evidence" in assessment.reasoning.lower() or
            "study" in assessment.reasoning.lower()
        )
        if not has_evidence_reference:
            notes.append(
                "Reasoning does not explicitly cite evidence. Consider adding specific references."
            )

    assessment.evidence_verified = len(notes) == 0
    assessment.verification_notes = "; ".join(notes) if notes else None


def _check_domain_relevance(
    gap: "GapCandidate",
    assessment: PaperWorthinessAssessment,
    gate: "DomainGate | None" = None,
) -> bool:
    """Deterministic domain check. Returns True if gap appears to be about our domain."""
    # Key domain terms come from the per-run gate; the default list is the
    # historical bin-packing keyword set.
    domain_keywords = list(gate.keywords) if gate is not None else list(_DEFAULT_GATE_KEYWORDS)

    # Check gap title, description, core terms, and reasoning
    text_to_check = (
        gap.title.lower() + " " +
        gap.description.lower() + " " +
        " ".join(t.lower() for t in gap.core_terms) + " " +
        assessment.reasoning.lower()
    )

    # Count how many domain keywords appear (whole words only)
    matches = sum(
        1 for kw in domain_keywords if re.search(r"\b" + re.escape(kw) + r"\b", text_to_check, re.I)
    )

    # If 0 matches, it's almost certainly off-domain
    return matches >= 1


async def _call_llm(
    prompt: str,
    llm_api_base: str,
    llm_model: str,
    temperature: float,
    max_tokens: int,
    n: int = 1,
    chat_template_kwargs: dict | None = None,
) -> list[str]:
    """Call the OpenAI-compatible server directly; one text per choice (n).

    litellm's client stack (openai/httpx/h11 on Python 3.14) never completed a
    response inside the long-lived API process while curl and raw httpx POSTs
    to the same server finished in seconds, so this path is direct httpx:
    bounded timeout, one retry, Connection close (no pool reuse).
    """
    import httpx

    try:
        from api.activity import touch_llm as _touch_llm

        _touch_llm()
    except Exception:
        pass

    # OpenAI-compatible local servers (LM Studio, vLLM) require a non-empty api_key
    # for the HTTP client even when the server ignores it.
    api_key = (
        os.getenv("OPENAI_API_KEY")
        or os.getenv("LITELLM_OPENAI_API_KEY")
        or "sk-local-not-used"
    )
    url = llm_api_base.rstrip("/") + "/chat/completions"
    model = llm_model.split("/", 1)[1] if "/" in llm_model and llm_model.startswith("openai/") else llm_model
    # 4000 floor covers the thinking preamble on reasoning models; honoring a
    # smaller caller param would truncate the JSON answer (measured cp-319).
    # Callers that need more headroom (long measured-evidence prompts) ask.
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        # No json_schema: LM Studio ignores it, model outputs reasoning + JSON.
        "max_tokens": max(4000, int(max_tokens)),
        "n": n,
    }
    if chat_template_kwargs:
        # vLLM accepts per-request chat-template switches; suggestions use it
        # to disable thinking so the answer fits inside the token budget.
        payload["chat_template_kwargs"] = chat_template_kwargs
    timeout = float(os.getenv("LLM_REQUEST_TIMEOUT", "300"))

    response: dict | None = None
    last_error: Exception | None = None
    for _attempt in range(2):
        try:
            async with httpx.AsyncClient(
                timeout=timeout,
                headers={"Authorization": f"Bearer {api_key}", "Connection": "close"},
            ) as client:
                resp = await client.post(url, json=payload)
                resp.raise_for_status()
                response = resp.json()
                break
        except Exception as exc:
            last_error = exc
    if response is None:
        raise last_error if last_error else RuntimeError("llm call failed")

    texts: list[str] = []
    for i in range(len(response.get("choices", []))):
        msg = response["choices"][i]["message"]
        content = msg.get("content", "") or ""
        # vLLM's reasoning parser emits the thinking under "reasoning";
        # other servers (LM Studio) use "reasoning_content".
        reasoning = msg.get("reasoning_content", "") or msg.get("reasoning", "") or ""

        # Try content first (normal case: JSON in content)
        if content and _extract_json(content):
            texts.append(content)
            continue

        # Try reasoning (JSON in reasoning_content)
        if reasoning and _extract_json(reasoning):
            texts.append(reasoning)
            continue

        # Fallback: combined (reasoning has thinking, content has JSON)
        combined = f"{reasoning}\n\n{content}" if reasoning and content else (content or reasoning)
        texts.append(combined)

    return texts


def _extract_json(text: str) -> dict | None:
    """Extract a JSON object from LLM output that may contain thinking tags, code fences, or preamble."""
    import re

    if not text or not text.strip():
        return None

    # Strip ALL thinking/reasoning tags
    cleaned = re.sub(r'<[aA]nt?Thinking[^>]*>.*?</[aA]nt?Thinking>', '', text, flags=re.DOTALL)
    cleaned = re.sub(r'<reasoning[^>]*>.*?</reasoning>', '', cleaned, flags=re.DOTALL)

    # Try extracting JSON from ```json ... ``` code blocks first
    code_matches = re.findall(r'```(?:json)?\s*\n?(.*?)\n?```', cleaned, re.DOTALL)
    best_code_match = None
    for match in code_matches:
        try:
            obj = json.loads(match.strip())
            if isinstance(obj, dict) and "paper_worthy" in obj:
                return obj
            # Remember last valid dict from code fence as fallback
            if isinstance(obj, dict):
                best_code_match = obj
        except json.JSONDecodeError:
            continue

    # Strip markdown code fences
    stripped = re.sub(r"```(?:json)?\s*", "", cleaned)
    stripped = stripped.replace("```", "").strip()

    # Strategy 1: Find the last occurrence of "paper_worthy" and extract JSON
    last_pw = stripped.rfind('"paper_worthy"')
    if last_pw != -1:
        brace_before = stripped.rfind("{", 0, last_pw + 1)
        if brace_before != -1:
            obj, _ = _find_json_object_from_brace(stripped, brace_before)
            if obj and "paper_worthy" in obj:
                return obj

    # Strategy 2: Try all opening braces — keep searching until we find a valid dict with paper_worthy
    brace_start = stripped.find('{')
    while brace_start != -1:
        obj, next_pos = _find_json_object_from_brace(stripped, brace_start)
        if obj and "paper_worthy" in obj:
            return obj
        # If we found a valid JSON but without paper_worthy, remember it
        brace_start = stripped.find('{', max(brace_start + 1, next_pos))

    # Strategy 3: Fallback — return any valid dict from code fence (even without paper_worthy)
    if best_code_match is not None:
        return best_code_match

    return None


def _find_json_object_from_brace(text: str, brace_pos: int) -> tuple[dict | None, int]:
    """Find a valid JSON object starting at brace_pos.
    Returns (parsed_dict_or_None, next_search_position).
    """
    depth = 0
    in_string = False
    escape_next = False
    end_pos = 0

    for i in range(brace_pos, len(text)):
        ch = text[i]
        if escape_next:
            escape_next = False
            continue
        if ch == '\\' and in_string:
            escape_next = True
            continue
        if ch == '"' and not escape_next:
            in_string = not in_string
        if not in_string:
            if ch == '{' or ch == '[':
                depth += 1
            elif ch == '}' or ch == ']':
                depth -= 1
                if depth == 0:
                    end_pos = i + 1
                    break

    if end_pos == 0:
        return None, i + 1

    try:
        obj = json.loads(text[brace_pos:end_pos])
        return obj, end_pos
    except (json.JSONDecodeError, ValueError):
        return None, end_pos


# Code default for the target research domain. Kept in sync with
# api/domain_resolve.DEFAULT_DOMAIN (pinned by test_domain_resolve).
DEFAULT_DOMAIN_NAME = "3D bin packing and container loading optimization"


def get_domain_name(domain: str | None = None) -> str:
    """Get the domain name for the assessment context.

    Precedence: explicit per-run domain > DOMAIN_NAME env var
    (e.g. "deep learning for medical imaging") > code default.
    """
    if domain and domain.strip():
        return domain.strip()
    return os.environ.get("DOMAIN_NAME", DEFAULT_DOMAIN_NAME)
