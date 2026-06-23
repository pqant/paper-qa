#!/usr/bin/env python3
"""Translate gap fields to Turkish via LLM.

One gap per API call, 5 parallel workers.
Writes tr_* fields back to checkpoint files and rebuilds report.json.
"""

import json
import os
import glob
import shutil
import sys
import time
import urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

LLM_URL = os.environ.get("LLM_URL", "http://10.0.1.17:8005/v1/chat/completions")
LLM_MODEL = "unsloth/qwen3.5-9b"
CHECKPOINT_DIR = Path(__file__).parent / "data/gap_analysis_integration_run/checkpoints"
REPORT_DIR = Path(__file__).parent / "data/gap_analysis/report"
MAX_RETRIES = 3
WORKERS = 2

SYS_PROMPT = "Expert English to Turkish translator. Return ONLY JSON: {tr_title, tr_description, tr_gap_explanation, tr_reasoning, tr_suggested_focus, tr_concerns (array)}. No markdown."


def load_gaps():
    gaps = []
    for fp in sorted(glob.glob(str(CHECKPOINT_DIR / "main/gap_*.json"))):
        with open(fp) as f:
            d = json.load(f)
        gap = d.get("gap", d)
        if gap.get("tr_title"):
            continue
        gaps.append((fp, gap))
    print(f"Loaded {len(gaps)} gaps to translate", flush=True)
    return gaps


def translate_gap(gap):
    la = gap.get("llm_assessment", {})
    payload_obj = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": json.dumps({
                "title": gap.get("title", ""),
                "description": gap.get("description", ""),
                "gap_explanation": la.get("gap_explanation", ""),
                "reasoning": la.get("reasoning", ""),
                "suggested_focus": la.get("suggested_focus", ""),
                "concerns": la.get("concerns", []),
            }, ensure_ascii=False)},
        ],
        "temperature": 0.1,
        "max_tokens": 2048,
    }

    for attempt in range(MAX_RETRIES):
        try:
            payload = json.dumps(payload_obj).encode()
            req = urllib.request.Request(LLM_URL, data=payload, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=150) as resp:
                result = json.load(resp)
            content = result["choices"][0]["message"]["content"].strip()

            # Clean markdown code blocks
            if content.startswith("```"):
                lines = content.split("\n")
                lines = [l for l in lines if not l.strip().startswith("```")]
                content = "\n".join(lines).strip()

            return json.loads(content)
        except Exception as e:
            print(f"  Retry {attempt+1}/{MAX_RETRIES} for gap {gap.get('id','?')}: {e}", flush=True)
            time.sleep(5 * (attempt + 1))
    return None


def process_gap(arg):
    filepath, gap = arg
    gap_id = gap.get("id", Path(filepath).name)

    try:
        translation = translate_gap(gap)
        if translation is None:
            return {"status": "failed", "id": gap_id}

        # Apply translations
        gap["tr_title"] = translation.get("tr_title", "")
        gap["tr_description"] = translation.get("tr_description", "")
        la = gap.setdefault("llm_assessment", {})
        la["tr_gap_explanation"] = translation.get("tr_gap_explanation", "")
        la["tr_reasoning"] = translation.get("tr_reasoning", "")
        la["tr_suggested_focus"] = translation.get("tr_suggested_focus", "")
        la["tr_concerns"] = translation.get("tr_concerns", [])

        # Save back to file
        with open(filepath) as f:
            original = json.load(f)
        if "gap" in original:
            original["gap"] = gap
        else:
            original = gap
        with open(filepath, "w") as f:
            json.dump(original, f, ensure_ascii=False, indent=2)

        return {
            "status": "ok",
            "id": gap_id,
            "tr_title": gap["tr_title"][:60] + "...",
        }
    except Exception as e:
        return {"status": "failed", "id": gap_id}


def rebuild_report():
    """Rebuild report.json from all checkpoint files."""
    all_gaps = []
    for fp in sorted(glob.glob(str(CHECKPOINT_DIR / "main/gap_*.json"))):
        with open(fp) as f:
            d = json.load(f)
        all_gaps.append(d.get("gap", d))

    worthy = sum(1 for g in all_gaps if g.get("llm_assessment", {}).get("paper_worthy") == "worthy")
    not_worthy = sum(1 for g in all_gaps if g.get("llm_assessment", {}).get("paper_worthy") == "not_worthy")
    insufficient = sum(1 for g in all_gaps if g.get("llm_assessment", {}).get("paper_worthy") == "insufficient_evidence")

    report = {
        "corpus_stats": {
            "total_chunks": 175207,
            "total_topics": 818,
            "sparse_topics": len(all_gaps),
        },
        "gaps": all_gaps,
        "metadata": {
            "total_gaps": len(all_gaps),
            "worthy": worthy,
            "not_worthy": not_worthy,
            "insufficient_evidence": insufficient,
            "translated_to_turkish": True,
            "translation_model": LLM_MODEL,
            "translated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / "report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"Rebuilt report.json: {len(all_gaps)} gaps (worthy:{worthy}, not_worthy:{not_worthy}, insufficient:{insufficient})", flush=True)

    # Copy to gap_analysis/report/ if different
    target = Path(__file__).parent / "data/gap_analysis/report/report.json"
    if target.exists() and str(target.parent.resolve()) != str(REPORT_DIR.resolve()):
        shutil.copy(report_path, target)
        print(f"Copied to {target}", flush=True)


def main():
    gaps = load_gaps()
    if not gaps:
        print("All gaps already translated. Rebuilding report.json...", flush=True)
        rebuild_report()
        return

    total = len(gaps)
    success = 0
    failed = 0

    print(f"Starting translation with {WORKERS} parallel workers...", flush=True)

    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        futures = {executor.submit(process_gap, arg): i for i, arg in enumerate(gaps)}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                result = fut.result()
                if result["status"] == "ok":
                    success += 1
                    print(f"[{i}/{total}] OK: {result['id']} -> {result.get('tr_title', '')}", flush=True)
                else:
                    failed += 1
                    print(f"[{i}/{total}] FAILED: {result['id']}", flush=True)
            except Exception as e:
                failed += 1
                print(f"[{i}/{total}] ERROR: {e}", flush=True)

    print(f"\nTranslation complete: {success} ok, {failed} failed out of {total}", flush=True)
    print("Rebuilding report.json...", flush=True)
    rebuild_report()
    print("Done!", flush=True)


if __name__ == "__main__":
    main()
