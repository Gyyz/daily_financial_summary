"""Quick test of Ollama API to diagnose empty response issue."""
import httpx
import json
import sys

BASE = "http://localhost:11434"

# Test with 9b model first (faster)
for model in ["qwen3.5:9b"]:
    for think_val in [None, False]:
        label = f"think={think_val}" if think_val is not None else "no think param"
        print(f"Test: {model} ({label})...", flush=True)
        payload = {
            "model": model,
            "prompt": "Say hello in Chinese. Just one sentence.",
            "stream": False,
        }
        if think_val is not None:
            payload["think"] = think_val
        try:
            r = httpx.post(f"{BASE}/api/generate", json=payload, timeout=60)
            data = r.json()
            resp = data.get("response", "")
            thinking = data.get("thinking", "")
            print(f"  Response: [{len(resp)} chars] {resp[:200]}", flush=True)
            if thinking:
                print(f"  Thinking: [{len(thinking)} chars]", flush=True)
            print(f"  Done: {data.get('done')}", flush=True)
        except Exception as e:
            print(f"  Error: {e}", flush=True)
        print(flush=True)

# Now test 27b
print("Test: qwen3.5:27b (think=False)...", flush=True)
payload = {
    "model": "qwen3.5:27b",
    "prompt": "Say hello in Chinese. Just one sentence.",
    "stream": False,
    "think": False,
}
try:
    r = httpx.post(f"{BASE}/api/generate", json=payload, timeout=120)
    data = r.json()
    resp = data.get("response", "")
    thinking = data.get("thinking", "")
    print(f"  Response: [{len(resp)} chars] {resp[:200]}", flush=True)
    if thinking:
        print(f"  Thinking: [{len(thinking)} chars]", flush=True)
    print(f"  Done: {data.get('done')}", flush=True)
except Exception as e:
    print(f"  Error: {e}", flush=True)
