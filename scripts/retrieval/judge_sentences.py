# Судья по предложениям: один вопрос да или нет на предложение. Runpod, GPU.
# Запуск: после run_response.py, в той же папке (cases.json, responses.json, responses.py).
import json, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from responses import ask_json, build_sentence_judge_prompt, split_sentences

MODEL = "Qwen/Qwen3.5-4B"
data = json.load(open("cases.json")); by_id = {a["id"]: a for a in data["articles"]}
rows = json.load(open("responses.json"))["rows"]
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, device_map="auto").eval()
out, t0, n = [], time.time(), 0
for r in rows:
    a = r["answer"]
    if not a or a.get("refuse") or a.get("article_id") not in by_id:
        continue
    for s in split_sentences(a.get("reply", "")):
        try:
            v = ask_json(model, tokenizer, build_sentence_judge_prompt(by_id[a["article_id"]]["steps"], s),
                         "You are a careful reviewer. Output JSON only.", max_new_tokens=20).get("unsupported")
        except Exception as e:
            v = "error"
        out.append({"id": r["id"], "sentence": s, "unsupported": v})
        n += 1
        if n % 50 == 0:
            print(n, f"{time.time() - t0:.0f}s", flush=True)
json.dump({"meta": {"model": MODEL, "where": "Runpod, " + torch.cuda.get_device_name(0), "seconds": round(time.time() - t0)}, "rows": out},
          open("judge_sentences.json", "w"), indent=1, ensure_ascii=False)
print("done", len(out), flush=True)
