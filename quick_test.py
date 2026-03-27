"""Quick test: Ollama chat API with qwen3.5:9b thinking model."""
import httpx
print("Test: /api/chat with think=True, qwen3.5:9b, num_predict=200...", flush=True)
payload = {
    "model": "qwen3.5:9b",
    "messages": [{"role": "user", "content": "Say hi in Chinese. One sentence only."}],
    "stream": False,
    "think": True,
    "options": {"num_predict": 200},
}
try:
    r = httpx.post("http://localhost:11434/api/chat", json=payload, timeout=120)
    d = r.json()
    msg = d.get("message", {})
    content = msg.get("content", "")
    thinking = msg.get("thinking", "")
    print(f"  content: [{len(content)} chars] {repr(content[:100])}", flush=True)
    print(f"  thinking: [{len(thinking)} chars]", flush=True)
    print(f"  done: {d.get('done')}", flush=True)
    print("OK!" if content else "EMPTY - STILL BROKEN", flush=True)
except Exception as e:
    print(f"  Error: {e}", flush=True)
