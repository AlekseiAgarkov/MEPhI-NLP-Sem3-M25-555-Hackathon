import json
import re
from collections.abc import Sequence

HANDOFF = (
    "I want to make sure you get the right help, so I am passing your request to a specialist."
)


SYSTEM_ANSWER = "You are a telecom support assistant. Output JSON only."


def format_articles(articles: Sequence[dict]) -> str:
    blocks = []
    for a in articles:
        steps = "\n".join(f"  {i}. {s}" for i, s in enumerate(a["steps"], 1))
        blocks.append(f"[{a['id']}] {a['title']}\nUse when: {a['when_to_use']}\nSteps:\n{steps}")
    return "\n\n".join(blocks)


def build_response_prompt(customer_text: str, articles: Sequence[dict]) -> str:
    return f"""You help a telecom support agent who is on a call. Draft a reply to the customer.

Customer messages:
{customer_text}

Knowledge base articles found for this request:
{format_articles(articles)}

Write JSON only. No text outside JSON.

JSON schema:
{{
  "refuse": <true or false>,
  "article_id": "<id of the one article you used, or null>",
  "steps_used": [<numbers of the steps you used>],
  "reply": "<2 to 4 short sentences to the customer>"
}}

Rules:
- Pick the one article that matches what the customer asks. Use only its steps.
- The reply tells the customer what will be done or what to do, in plain words. No step numbers, no article names.
- Do not add any instruction, setting, price, time or promise that is not in the steps you used.
- If no article matches the request, set "refuse" to true, "article_id" to null, "steps_used" to [].
  Then the reply is exactly: "{HANDOFF}"
- Do not guess. A partly matching article is not a match.

JSON:"""


def build_judge_prompt(steps: Sequence[str], reply: str) -> str:
    step_lines = "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1))
    return f"""You check a support reply against a knowledge base article.

Article steps:
{step_lines}

Reply to the customer:
{reply}

List every instruction or promise in the reply that is not supported by the article steps.
Polite phrases and restating the customer's problem do not count.

Write JSON only:
{{"unsupported": ["<instruction or promise from the reply>", ...]}}

If everything is supported, return {{"unsupported": []}}.

JSON:"""


def split_sentences(reply: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", reply) if s.strip()]


def build_sentence_judge_prompt(steps: Sequence[str], sentence: str) -> str:
    step_lines = "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1))
    return f"""You check one sentence of a support reply against a knowledge base article.

Article steps:
{step_lines}

Sentence from the reply to the customer:
{sentence}

Does the sentence contain an instruction, setting, price, time or promise that is not in the article steps?
Rewording a step in plain words is fine. Polite phrases, offers of further help and restating
the customer's problem are fine.

Write JSON only: {{"unsupported": true}} or {{"unsupported": false}}

JSON:"""


def ask_json(model, tokenizer, prompt: str, system: str, max_new_tokens: int = 300) -> dict:
    import torch

    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    raw = tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    raw = re.sub(r"```json|```", "", raw).strip()
    return json.loads(raw[raw.index("{"): raw.rindex("}") + 1])


def refusal() -> dict:
    return {"refuse": True, "article_id": None, "steps_used": [], "reply": HANDOFF}


def check_format(answer: dict, articles: Sequence[dict]) -> list[str]:
    # проверка без модели: ответ ссылается только на то, что ему дали
    problems = []
    by_id = {a["id"]: a for a in articles}
    if answer.get("refuse"):
        if answer.get("article_id") or answer.get("steps_used"):
            problems.append("refusal with article")
        if answer.get("reply") != HANDOFF:
            problems.append("refusal with own text")
        return problems
    if answer.get("article_id") not in by_id:
        return ["unknown article"]
    n_steps = len(by_id[answer["article_id"]]["steps"])
    steps = answer.get("steps_used") or []
    if not steps:
        problems.append("no steps")
    if any(not isinstance(s, int) or s < 1 or s > n_steps for s in steps):
        problems.append("unknown step")
    return problems


RISKY = (
    r"\b(immediately|shortly|right away|instantly|within|minutes?|hours?|days?"
    r"|today|tomorrow|free|guarantee\w*)\b"
)
RISKY_NUMBERS = r"\d+\s?%|\$\s?\d+"


def risky_claims(sentence: str, context: str) -> list[str]:
    # слова про срок, цену и гарантию, которых нет ни в шагах статьи, ни в запросе клиента
    found = re.findall(RISKY, sentence, flags=re.I) + re.findall(RISKY_NUMBERS, sentence)
    return [w for w in found if w.lower() not in context.lower()]


def guard(answer: dict, articles: Sequence[dict], customer_text: str) -> dict:
    # после генерации: ответ с ошибкой формата заменяется отказом,
    # предложения с обещанием срока или цены сверх статьи вырезаются
    if check_format(answer, articles):
        return {**refusal(), "reason": "format"}
    if answer["refuse"]:
        return {**answer, "reason": "model"}
    steps = next(a for a in articles if a["id"] == answer["article_id"])["steps"]
    context = " ".join(steps) + " " + customer_text
    sentences = split_sentences(answer["reply"])
    kept = [s for s in sentences if not risky_claims(s, context)]
    if not kept:
        return {**refusal(), "reason": "nothing left"}
    removed = [s for s in sentences if s not in kept]
    return {**answer, "reply": " ".join(kept), "removed": removed, "reason": None}


def draft_response(
    model, tokenizer, customer_text: str, articles: Sequence[dict], best_sim: float, min_sim: float
) -> dict:
    if best_sim < min_sim:
        return {**refusal(), "reason": "no similar article"}
    prompt = build_response_prompt(customer_text, articles)
    try:
        answer = ask_json(model, tokenizer, prompt, SYSTEM_ANSWER)
    except ValueError:
        return {**refusal(), "reason": "bad json"}
    return guard(answer, articles, customer_text)
