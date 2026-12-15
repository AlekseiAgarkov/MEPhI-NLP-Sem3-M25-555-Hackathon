# Генерация статей базы знаний. Запускается на Runpod, GPU.
# Запуск: рядом лежит topics.json из data/notebook_assets/retrieval/01_knowledge_base.
# Аргумент со списком id через запятую пишет только эти статьи в knowledge_base_fix.json.
import json, re, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3.5-4B"
SEED = 42
torch.manual_seed(SEED)

topics = json.load(open("topics.json"))
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, device_map="auto").eval()
print("model loaded", torch.cuda.get_device_name(0), flush=True)


def build_prompt(t):
    actions = "\n".join(f"- {a} ({n})" for a, n in t["actions"])
    cats = ", ".join(c for c, _ in t["categories"])
    return f"""You write a short knowledge base article for a telecom support agent who is on a call with a customer.

Topic: {t["name"]}
Typical request categories: {cats}
Actions that agents took in resolved conversations on this topic, with counts:
{actions}

Write the article as JSON only. No text outside JSON.

JSON schema:
{{
  "title": "<string, up to 8 words>",
  "when_to_use": "<one sentence: what the customer says or asks>",
  "steps": ["<string>", ...],
  "escalate_when": "<one sentence>"
}}

Rules:
- 3 to 5 steps. Each step is one short sentence the agent can read during a call.
- Use only the actions listed above. Prefer actions with higher counts. Do not invent other procedures.
- A step is something the agent does in the operator systems or asks the customer to do on their own device.
- The agent never repairs or opens a device and never connects to a customer device remotely.
- No hardware repair instructions. If the device needs repair, the step is to book a repair appointment or a technician visit.
- Do not promise refunds, credits or discounts as guaranteed. Say to check eligibility first.
- Do not mention account numbers, PIN codes, prices or the operator name.

JSON:"""


def generate(prompt):
    messages = [
        {"role": "system", "content": "You are a telecom support knowledge base editor. Output JSON only."},
        {"role": "user", "content": prompt},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=400, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)


if len(sys.argv) > 1:
    only = sys.argv[1].split(",")
    topics = [t for t in topics if t["id"] in only]
articles, bad = [], []
t0 = time.time()
for i, t in enumerate(topics):
    raw = generate(build_prompt(t))
    clean = re.sub(r"```json|```", "", raw).strip()
    try:
        art = json.loads(clean[clean.index("{"): clean.rindex("}") + 1])
        assert isinstance(art["steps"], list) and art["title"]
    except Exception as e:
        bad.append({"id": t["id"], "raw": raw, "error": str(e)})
        print(f"{i + 1}/{len(topics)} {t['id']} BAD {e}", flush=True)
        continue
    articles.append({"id": t["id"], "topic": t["name"], "categories": [c for c, _ in t["categories"]],
                     "n_dialogs": t["n_dialogs"], **art})
    print(f"{i + 1}/{len(topics)} {t['id']} ok, steps {len(art['steps'])}, {time.time() - t0:.0f}s", flush=True)

meta = {"model": MODEL, "where": "Runpod, " + torch.cuda.get_device_name(0), "seed": SEED, "do_sample": False,
        "seconds": round(time.time() - t0)}
json.dump({"meta": meta, "articles": articles}, open("knowledge_base_fix.json" if len(sys.argv) > 1 else "knowledge_base.json", "w"), indent=1, ensure_ascii=False)
json.dump(bad, open("bad.json", "w"), indent=1, ensure_ascii=False)
print("done", len(articles), "articles,", len(bad), "bad", flush=True)
