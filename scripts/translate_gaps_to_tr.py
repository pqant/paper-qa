#!/usr/bin/env python3
"""
One-time script: Translate worthy gaps to Turkish and save to report.json.

Reads report.json, sends worthy gap content to LLM for Turkish translation,
writes tr_* fields back to the same report.json.

Idempotent: skips gaps that already have tr_title set.
"""

import json
import sys
from pathlib import Path
from openai import OpenAI

LLM_URL = "http://10.0.1.17:8005/v1"
LLM_MODEL = "qwen3.6-35b-a3b"

REPORT_PATH = Path(__file__).resolve().parent.parent / "data" / "gap_analysis_integration_run" / "report" / "report.json"


def translate_gap(gap):
    """Send a single gap to LLM for Turkish translation, return translated dict."""
    la = gap.get("llm_assessment") or {}
    concerns_list = la.get("concerns", []) or []
    verification_notes = la.get("verification_notes", "") or ""

    payload = {
        "title": gap.get("title", ""),
        "description": gap.get("description", ""),
        "gap_explanation": la.get("gap_explanation") or "",
        "reasoning": la.get("reasoning") or "",
        "suggested_focus": la.get("suggested_focus") or "",
        "concerns": "\n".join(f"- {c}" for c in concerns_list[:5]) if concerns_list else "",
        "verification_notes": verification_notes[:500] if verification_notes else "",
    }

    client = OpenAI(base_url=LLM_URL, api_key="not-needed")
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert translator from English to Turkish. "
                    "You will receive a JSON object. Translate ALL string values to Turkish "
                    "while keeping the JSON structure EXACTLY the same. "
                    "For 'concerns', preserve the bullet list format with '- ' prefixes. "
                    "Output ONLY valid JSON, no markdown, no explanation."
                ),
            },
            {"role": "user", "content": json.dumps(payload)},
        ],
        max_tokens=8000,
        temperature=0,
    )
    content = getattr(resp.choices[0].message, "content", None) or ""
    # Strip markdown code fences
    content = content.replace("```json", "").replace("```", "").strip()
    return json.loads(content)


def main():
    if not REPORT_PATH.exists():
        print(f"ERROR: {REPORT_PATH} not found", file=sys.stderr)
        sys.exit(1)

    with open(REPORT_PATH, encoding="utf-8") as f:
        data = json.load(f)

    gaps = data.get("gaps", [])
    worthy = [g for g in gaps if (g.get("llm_assessment") or {}).get("paper_worthy") == "worthy"]
    print(f"Found {len(worthy)} worthy gaps out of {len(gaps)} total")

    # Skip gaps that have ALL tr_ fields
    to_translate = [
        g for g in worthy
        if not g.get("tr_title") or not (g.get("llm_assessment") or {}).get("tr_concerns")
    ]
    print(f"Need to translate: {len(to_translate)} (skipping {len(worthy) - len(to_translate)} already done)")

    if not to_translate:
        print("All worthy gaps already translated. Nothing to do.")
        return

    for i, gap in enumerate(to_translate):
        gap_id = gap.get("id", "unknown")
        print(f"[{i + 1}/{len(to_translate)}] Translating {gap_id}...", flush=True)
        try:
            tr = translate_gap(gap)
            gap["tr_title"] = tr.get("title") or gap.get("title", "")
            gap["tr_description"] = tr.get("description") or gap.get("description", "")
            if gap.get("llm_assessment"):
                gap["llm_assessment"]["tr_gap_explanation"] = tr.get("gap_explanation") or gap["llm_assessment"].get("gap_explanation")
                gap["llm_assessment"]["tr_reasoning"] = tr.get("reasoning") or gap["llm_assessment"].get("reasoning")
                gap["llm_assessment"]["tr_suggested_focus"] = tr.get("suggested_focus") or gap["llm_assessment"].get("suggested_focus")
                # Parse translated concerns back into array
                tr_concerns_text = tr.get("concerns", "") or ""
                if tr_concerns_text.strip():
                    gap["llm_assessment"]["tr_concerns"] = [
                        c.strip().lstrip("- ").strip()
                        for c in tr_concerns_text.split("\n")
                        if c.strip()
                    ]
                gap["llm_assessment"]["tr_verification_notes"] = tr.get("verification_notes") or gap["llm_assessment"].get("verification_notes")
            print(f"  OK", flush=True)
        except Exception as e:
            print(f"  FAILED: {e}", flush=True)

    # Save back
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"\nSaved translations to {REPORT_PATH}")


if __name__ == "__main__":
    main()
