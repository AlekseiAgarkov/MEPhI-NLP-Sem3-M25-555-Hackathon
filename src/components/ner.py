import json
import re

import torch
from transformers import (AutoModelForCausalLM,
                          AutoTokenizer)

ENTITY_TYPES = ["service", "device", "duration"]


def build_ner_prompt(client_text: str) -> str:
    return f"""You are a telecom support analyst. Read the customer messages below. Extract entities of three types.

Output JSON only. No text outside JSON.

JSON schema:
{{
  "service": ["<string>", ...],
  "device": ["<string>", ...],
  "duration": ["<string>", ...]
}}

Rules:
- Copy each entity from the customer messages exactly as written. Do not rephrase. Do not add words.
- service: a telecom service or product the customer talks about. Examples: "mobile data", "international roaming", "voicemail", "Premium Plan".
- device: a device name or a device kind the customer names. Examples: "iPhone 13", "Samsung Galaxy S21", "router", "smartwatch". Do not include general words: "phone", "device", "mobile".
- duration: how long the problem lasts or when it started. Examples: "for two weeks", "since yesterday", "three days".
- Do not include the operator name "Union Mobile".
- Do not include account numbers, PIN codes, person names, or prices.
- If there are no entities of a type, return an empty list.

Example input:
Hi, I have a problem with mobile data on my iPhone 13. It does not work for three days.
My account PIN is 1234.
I am in Germany now, and international roaming is on.

Example output:
{{
  "service": ["mobile data", "international roaming"],
  "device": ["iPhone 13"],
  "duration": ["for three days"]
}}

Customer messages:
{client_text}

JSON:"""


def extract_entities(model, tokenizer, conversation_id: str, client_text: str) -> dict:
    messages = [
        {"role": "system", "content": "You are TelecomGPT-R1. Output JSON only."},
        {"role": "user", "content": build_ner_prompt(client_text)},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer([text], return_tensors="pt").to(model.device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    raw = tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    raw = re.sub(r"```json|```", "", raw).strip()

    try:
        data = json.loads(raw)
        data = {k: [str(v) for v in data.get(k, [])] for k in ENTITY_TYPES}
    except (json.JSONDecodeError, AttributeError, TypeError):
        data = {k: [] for k in ENTITY_TYPES}
        data["parse_error"] = True
        data["raw"] = raw
    data["conversation_id"] = conversation_id
    return data


def keep_verbatim(record: dict, client_text: str) -> dict:
    # сущность остаётся, только если она есть в тексте клиента; остальное уходит в not_in_text
    text = client_text.lower()
    out = dict(record)
    out["not_in_text"] = []
    for k in ENTITY_TYPES:
        kept = []
        for value in record.get(k, []):
            v = value.strip()
            if not v:
                continue
            if v.lower() not in text:
                out["not_in_text"].append({"type": k, "text": v})
            elif v.lower() not in [x.lower() for x in kept]:
                kept.append(v)
        out[k] = kept
    return out


# общие слова, которые LLM отдаёт как сущности вопреки запрету в промпте
STOP_WORDS = {
    "service": ["service", "services", "plan", "plans", "mobile service", "subscription"],
    "device": ["phone", "phones", "device", "devices", "mobile device", "mobile devices", "mobile", "mobile phone",
               "cell phone", "smartphone", "new phone", "new device", "old phone", "old device"],
    "duration": [],
}


def drop_general(record: dict) -> dict:
    out = dict(record)
    for k in ENTITY_TYPES:
        out[k] = [v for v in record.get(k, []) if v.lower() not in STOP_WORDS[k]]
    return out


class NERClassifier:
    def __init__(self, model_name: str, model_params: dict):
        self._model = AutoModelForCausalLM.from_pretrained(model_name, **model_params)
        self._tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    def extract_named_entities(self, client_text: str):
        named_entities = extract_entities(self._model,
                                          self._tokenizer,
                                          conversation_id="",
                                          client_text=client_text)
        return drop_general(keep_verbatim(record=named_entities, client_text=client_text))
