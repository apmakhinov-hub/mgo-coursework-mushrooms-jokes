import json, urllib.request, re, time, os

OUT = r"C:\work\llm_out"
MODELS = ["gemma3:1b", "qwen3:1.7b", "deepseek-r1:1.5b"]
PROMPTS = [
    ("llm_1", "Объясни простыми словами, что такое большая языковая модель и как она обучается. Приведи пример."),
    ("llm_2", "Чем отличается инференс языковой модели от её обучения? Почему инференс требует меньше ресурсов?"),
    ("sci_1", "Почему небо голубое? Объясни с точки зрения физики, кратко и по-русски."),
    ("sci_2", "Как работает фотосинтез у растений? Объясни кратко, но точно, по-русски."),
]

def ask(model, prompt):
    n = 1200 if model.startswith("deepseek") else 900
    payload = {"model": model, "prompt": prompt, "stream": False,
               "options": {"temperature": 0.7, "num_predict": n}}
    if model.startswith(("qwen3", "gemma3")):
        payload["think"] = False
    req = urllib.request.Request("http://127.0.0.1:11434/api/generate",
                                 data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        data = json.load(r)
    dt = time.time() - t0
    raw = data.get("response", "")
    thinking = data.get("thinking", "")
    clean = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    return clean, thinking, dt, data.get("eval_count", 0)

rows = []
for model in MODELS:
    for pid, prompt in PROMPTS:
        try:
            text, thinking, dt, ntok = ask(model, prompt)
            print(f"{model} | {pid} | {dt:.1f}s | {len(text)} chars | {text[:120]}", flush=True)
            rows.append({"model": model, "prompt_id": pid, "prompt": prompt, "answer": text,
                         "thinking": thinking, "seconds": round(dt, 2), "eval_count": ntok})
        except Exception as e:
            print(f"{model} | {pid} | ERROR {e!r}", flush=True)
            rows.append({"model": model, "prompt_id": pid, "prompt": prompt, "answer": "", "error": repr(e)})

with open(os.path.join(OUT, "results_long.json"), "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=2)
print("DONE", len(rows), flush=True)
