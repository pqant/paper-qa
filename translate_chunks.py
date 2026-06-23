#!/usr/bin/env python3
"""Clean and translate supporting chunks via LLM.
Writes clean_text (English) and tr_text (Turkish) to each chunk.
"""

import json, os, glob, time, urllib.request
from pathlib import Path

LLM_URL = os.environ.get("LLM_URL", "http://10.0.1.17:8005/v1/chat/completions")
LLM_MODEL = "unsloth/qwen3.5-9b"
CHECKPOINT_DIR = Path(__file__).parent / "data/gap_analysis_integration_run/checkpoints"
REPORT_DIR = Path(__file__).parent / "data/gap_analysis/report"
MAX_RETRIES = 1

SYS_PROMPT = "For each chunk, clean all noise (HTML/JSON/tables) and return clean English text plus Turkish translation. Return ONLY JSON: {chunks: {chunk_id: {clean_text: English, tr_text: Turkish}}}. No markdown."

def load_gaps_with_chunks():
    gaps = []
    for fp in sorted(glob.glob(str(CHECKPOINT_DIR / "main/gap_*.json"))):
        with open(fp) as f:
            d = json.load(f)
        gap = d.get("gap", d)
        chunks = gap.get("supporting_chunks", [])
        needs = [c for c in chunks if not (c.get("clean_text") and c.get("tr_text"))]
        if needs:
            gaps.append((fp, gap))
    print(f"Loaded {len(gaps)} gaps with chunks to process", flush=True)
    return gaps

def call_llm(chunks_batch):
    """Call LLM with a batch of chunks. Returns parsed chunk dict or empty."""
    payload = json.dumps({
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": json.dumps({"chunks": chunks_batch}, ensure_ascii=False)},
        ],
        "temperature": 0.1,
        "max_tokens": 4096,
    }).encode()

    for attempt in range(MAX_RETRIES):
        try:
            req = urllib.request.Request(LLM_URL, data=payload, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=60) as resp:
                result = json.load(resp)
            content = result["choices"][0]["message"]["content"].strip()
            if content.startswith("```"):
                lines = [l for l in content.split("\n") if not l.strip().startswith("```")]
                content = "\n".join(lines).strip()
            # Fix smart quotes
            content = content.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
            return json.loads(content).get("chunks", {})
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                continue
            return {}

def clean_chunks_llm(gap):
    chunks = gap.get("supporting_chunks", [])
    to_process = []
    for i, c in enumerate(chunks):
        if c.get("clean_text") and c.get("tr_text"):
            continue
        cid = c.get("id") or f"chunk_{i}"
        to_process.append({
            "id": cid,
            "text": c.get("text", "")[:600],
        })
    if not to_process:
        return {}

    BATCH_SIZE = 3
    all_results = {}
    total_batches = (len(to_process) - 1) // BATCH_SIZE + 1

    for batch_start in range(0, len(to_process), BATCH_SIZE):
        batch = to_process[batch_start : batch_start + BATCH_SIZE]
        print(f"    batch {batch_start//BATCH_SIZE + 1}/{total_batches} ({len(batch)} chunks)", flush=True)

        result = call_llm(batch)

        # If batch fails, try each chunk individually
        if not result and len(batch) > 1:
            for item in batch:
                single_result = call_llm([item])
                if single_result:
                    result.update(single_result)

        all_results.update(result)

    return all_results

def process_gap(arg):
    filepath, gap = arg
    gap_id = gap.get("id", str(filepath))
    chunks = gap.get("supporting_chunks", [])

    if not chunks:
        return {"status": "skip", "id": gap_id}
    if all(c.get("clean_text") and c.get("tr_text") for c in chunks):
        return {"status": "skip", "id": gap_id}

    try:
        chunk_map = clean_chunks_llm(gap)
        if not chunk_map:
            return {"status": "failed", "id": gap_id}

        updated = 0
        for c in chunks:
            cid = c.get("id") or f"chunk_{chunks.index(c)}"
            if cid in chunk_map:
                c["clean_text"] = chunk_map[cid].get("clean_text", c.get("clean_text", ""))
                c["tr_text"] = chunk_map[cid].get("tr_text", c.get("tr_text", ""))
                updated += 1

        with open(filepath) as f:
            original = json.load(f)
        if "gap" in original:
            original["gap"] = gap
        else:
            original = gap
        with open(filepath, "w") as f:
            json.dump(original, f, ensure_ascii=False, indent=2)

        return {"status": "ok", "id": gap_id, "n": updated}
    except Exception as e:
        print(f"  Error {gap_id}: {e}", flush=True)
        return {"status": "failed", "id": gap_id}

def rebuild_report():
    all_gaps = []
    for fp in sorted(glob.glob(str(CHECKPOINT_DIR / "main/gap_*.json"))):
        with open(fp) as f:
            d = json.load(f)
        all_gaps.append(d.get("gap", d))

    report = {
        "corpus_stats": {"total_chunks": 175207, "total_topics": 818, "sparse_topics": len(all_gaps)},
        "gaps": all_gaps,
        "metadata": {
            "total_gaps": len(all_gaps),
            "chunks_cleaned_and_translated": True,
            "translation_model": LLM_MODEL,
            "translated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORT_DIR / "report.json", "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Rebuilt report.json with {len(all_gaps)} gaps", flush=True)

    target = Path(__file__).parent / "data/gap_analysis/report/report.json"
    if str(target.parent.resolve()) != str(REPORT_DIR.resolve()):
        import shutil
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPORT_DIR / "report.json", target)

def main():
    gaps = load_gaps_with_chunks()
    if not gaps:
        print("All chunks processed. Rebuilding report.json...", flush=True)
        rebuild_report()
        return

    total = len(gaps)
    ok = 0
    fail = 0

    print("Processing gaps sequentially (1 worker)...", flush=True)
    for i, arg in enumerate(gaps, 1):
        result = process_gap(arg)
        if result["status"] == "ok":
            ok += 1
            print(f"[{i}/{total}] OK: {result['id']} ({result['n']} chunks)", flush=True)
        elif result["status"] == "skip":
            print(f"[{i}/{total}] SKIP: {result['id']}", flush=True)
        else:
            fail += 1
            print(f"[{i}/{total}] FAIL: {result['id']}", flush=True)

    print(f"\nDone: {ok} ok, {fail} fail out of {total}", flush=True)
    rebuild_report()
    print("Done!", flush=True)

if __name__ == "__main__":
    main()
