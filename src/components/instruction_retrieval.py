import json
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import DATA_DIR

KB_DIR = DATA_DIR / "notebook_assets" / "retrieval" / "01_knowledge_base"

# действия, которые есть почти в каждом диалоге и тему не различают
GENERIC_ACTIONS = [
    "verif", "identity", "pin", "checked account", "checked the account", "check account", "located account",
    "account information", "account details", "account status", "informed", "asked", "requested", "transfer",
    "escalat", "apolog", "thank", "greet", "confirmed", "explained", "offered assistance", "offered further",
]


def clean_action(action: str) -> str:
    action = re.sub(r"\b(the|a|an|customer|customer's|their|to)\b", " ", action.lower().strip())
    return re.sub(r"\s+", " ", action).strip()


def keep_specific(actions: Sequence[str]) -> list[str]:
    cleaned = [clean_action(a) for a in actions]
    return [a for a in cleaned if a and not any(g in a for g in GENERIC_ACTIONS)]


def fit_groups(action_texts: Sequence[str], n_groups: int, seed: int) -> tuple[TfidfVectorizer, KMeans]:
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, stop_words="english")
    km = KMeans(n_clusters=n_groups, n_init=10, random_state=seed).fit(vec.fit_transform(action_texts))
    return vec, km


def build_kb_prompt(topic: str, categories: Sequence[str], actions: Sequence[tuple[str, int]]) -> str:
    action_lines = "\n".join(f"- {a} ({n})" for a, n in actions)
    return f"""You write a short knowledge base article for a telecom support agent who is on a call with a customer.

Topic: {topic}
Typical request categories: {", ".join(categories)}
Actions that agents took in resolved conversations on this topic, with counts:
{action_lines}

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


def generate_article(model, tokenizer, prompt: str) -> dict:
    import torch

    messages = [
        {"role": "system", "content": "You are a telecom support knowledge base editor. Output JSON only."},
        {"role": "user", "content": prompt},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=400, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    raw = tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    raw = re.sub(r"```json|```", "", raw).strip()
    return json.loads(raw[raw.index("{"): raw.rindex("}") + 1])


def article_text(article: dict) -> str:
    return " ".join([article["title"], article["when_to_use"], *article["steps"]])


def client_query(turns: Sequence[str], k: int = 3) -> str:
    return "\n".join(turns[:k])


class DictRetriever:
    def __init__(self, train_categories: Sequence[Sequence[str]], train_topics: Sequence[str]):
        self.table: dict[str, Counter] = defaultdict(Counter)
        for categories, topic in zip(train_categories, train_topics):
            for category in categories:
                self.table[category][topic] += 1

    def search(self, categories: Sequence[str], k: int = 5) -> list[str]:
        score: Counter = Counter()
        for category in categories:
            total = sum(self.table[category].values())
            for topic, n in self.table[category].items():
                score[topic] += n / total
        return [topic for topic, _ in score.most_common(k)]


class TfidfRetriever:
    def __init__(self, articles: Sequence[dict], examples: dict[str, list[str]] | None = None):
        self.ids = [a["id"] for a in articles]
        docs = [article_text(a) for a in articles]
        if examples:
            docs = [d + "\n" + "\n".join(examples.get(i, [])) for d, i in zip(docs, self.ids)]
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.matrix = self.vec.fit_transform(docs)

    def scores(self, query: str) -> np.ndarray:
        return (self.vec.transform([query]) @ self.matrix.T).toarray()[0]

    def search(self, query: str, k: int = 5) -> list[str]:
        return [self.ids[i] for i in np.argsort(-self.scores(query))[:k]]


def fuse(rankings: Sequence[Sequence[str]], k: int = 5, shift: int = 10) -> list[str]:
    # складываю обратные ранги: статья высоко в обоих списках выходит наверх
    score: dict[str, float] = {}
    for ranking in rankings:
        for rank, topic in enumerate(ranking):
            score[topic] = score.get(topic, 0) + 1 / (shift + rank)
    return sorted(score, key=score.get, reverse=True)[:k]


class ArticleFinder:
    def __init__(self, kb_dir: Path = KB_DIR, k: int = 3):
        with open(kb_dir / "knowledge_base.json", encoding="utf-8") as f:
            articles = json.load(f)["articles"]
        self._by_id = {a["id"]: a for a in articles}
        self._by_text = TfidfRetriever(articles)
        dialogs = pd.read_json(kb_dir / "dialogs.json").set_index("conversation_id")
        train_topics = pd.read_csv(kb_dir / "train_topics.csv")
        categories = train_topics.conversation_id.map(dialogs.cats)
        categories = [[c for c in cats if c != "Other"] for cats in categories]
        self._by_dict = DictRetriever(categories, train_topics.topic)
        self._k = k

    def find(self, text: str, intents: Sequence[str]) -> tuple[list[dict], float]:
        # три статьи по intent и по тексту, и лучшая близость запроса к базе для порога отказа
        n = len(self._by_id)
        best_sim = float(self._by_text.scores(text).max())
        found = fuse([self._by_dict.search(intents, n), self._by_text.search(text, n)], k=self._k)
        return [self._by_id[i] for i in found], best_sim
