# Черновики ответов и проверка судьёй. Запускается на Runpod, GPU.
# Запуск: рядом лежат cases.json из data/notebook_assets/retrieval/03_response
# и responses.py, копия src/components/responses.py.
import json, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from responses import ask_json, build_judge_prompt, build_response_prompt, check_format

MODEL = "Qwen/Qwen3.5-4B"
torch.manual_seed(42)
data = json.load(open("cases.json"))
by_id = {a["id"]: a for a in data["articles"]}
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, device_map="auto").eval()
print("model loaded", torch.cuda.get_device_name(0), flush=True)

out, t0 = [], time.time()
for i, c in enumerate(data["cases"]):
    arts = [by_id[x] for x in c["found"]]
    row = {"id": c["id"], "kind": c["kind"], "found": c["found"], "gold": c["gold"], "best_sim": c["best_sim"]}
    try:
        ans = ask_json(model, tokenizer, build_response_prompt(c["query"], arts),
                       "You are a telecom support assistant. Output JSON only.")
        row["answer"] = ans
        row["format_problems"] = check_format(ans, arts)
    except Exception as e:
        row["answer"], row["format_problems"] = None, ["bad json: " + str(e)[:80]]
    ans = row["answer"]
    if ans and not ans.get("refuse") and ans.get("article_id") in by_id:
        try:
            row["judge"] = ask_json(model, tokenizer, build_judge_prompt(by_id[ans["article_id"]]["steps"], ans.get("reply", "")),
                                    "You are a strict reviewer. Output JSON only.")
        except Exception as e:
            row["judge"] = {"error": str(e)[:80]}
    out.append(row)
    if (i + 1) % 10 == 0:
        print(f"{i + 1}/{len(data['cases'])} {time.time() - t0:.0f}s", flush=True)
        json.dump(out, open("responses_partial.json", "w"), indent=1, ensure_ascii=False)
meta = {"model": MODEL, "where": "Runpod, " + torch.cuda.get_device_name(0), "do_sample": False, "seconds": round(time.time() - t0)}
json.dump({"meta": meta, "rows": out}, open("responses.json", "w"), indent=1, ensure_ascii=False)
print("done", len(out), flush=True)
