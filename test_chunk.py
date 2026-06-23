#!/usr/bin/env python3
import json, urllib.request

# Test with a single chunk
chunks = [
    {"id": "c1", "text": "<table><tr><td>A</td><td>B</td></tr></table> This is test data with HTML tags"},
]

payload = json.dumps({
    "model": "unsloth/qwen3.5-9b",
    "messages": [
        {
            "role": "system",
            "content": (
                "Expert translator. For each chunk, return clean English text and Turkish translation.\n"
                "Return JSON: {'chunks': {'chunk_id': {'clean_text': '...', 'tr_text': '...'}}}.\n"
                "No markdown, no code blocks."
            ),
        },
        {
            "role": "user",
            "content": json.dumps({"chunks": chunks}),
        },
    ],
    "temperature": 0.1,
    "max_tokens": 512,
})

req = urllib.request.Request(
    "http://10.0.1.17:8005/v1/chat/completions",
    data=payload.encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=60) as resp:
    r = json.load(resp)
    content = r["choices"][0]["message"]["content"]
    # Remove markdown
    if content.startswith("```"):
        lines = [l for l in content.split("\n") if not l.strip().startswith("```")]
        content = "\n".join(lines).strip()
    print("RAW:", content[:400])
    try:
        d = json.loads(content)
        for cid, cd in d.get("chunks", {}).items():
            print(f"\n--- {cid} ---")
            print(f"clean: {cd.get('clean_text', '')[:200]}")
            print(f"tr: {cd.get('tr_text', '')[:200]}")
    except:
        print("JSON parse failed")
