from typing import Tuple, List

import torch
from datasets import Dataset, DatasetDict
from huggingface_hub import hf_hub_download
from peft import PeftModel
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer,
                          BitsAndBytesConfig,
                          TokenizersBackend,
                          SentencePieceBackend)

from src.components.ner import NERClassifier
from src.components.sentiment import SentimentClassifier
from src.components.urgency import UrgencyClassifier


def build_datasets(dataset_dict, k_values=(3, 5, 7)):
    versions = {}
    for k in k_values:
        versions[k] = DatasetDict({
            split: _build_split(dataset_dict[split], k)
            for split in ("train", "test")
        })
    return versions


def _build_split(ds, k):
    groups = {}
    for row in ds:
        groups.setdefault(row["conversation_id"], []).append(row)

    cids, dates, texts, labs = [], [], [], []
    for cid in sorted(groups):
        rows = sorted(groups[cid], key=lambda r: r["date_time"])
        rows = rows[:k]
        if len(rows) < k:
            continue
        phrases = [r["text"] for r in rows]
        cids.append(cid)
        dates.append(rows[-1]["date_time"])
        texts.append("\n".join(phrases))
        labs.append(rows[0]["labels"])
    return Dataset.from_dict({
        "conversation_id": cids,
        "date_time": dates,
        "text": texts,
        "labels": labs,
    })


def load_intent_inference_model() -> Tuple[PeftModel, TokenizersBackend | SentencePieceBackend, List[str]]:
    repo = "prinstonsam/talkmap-intent-classifier-k3"
    labels = ["Account & Login", "Apps & Software", "Billing & Payments", "Calls & Messaging", "Data & Connectivity",
              "Devices & Hardware", "Entertainment & Streaming", "IoT & Smart Home", "Navigation & Location",
              "Orders, Shipping & Returns", "Other", "Plans & Subscriptions", "Promotions & Loyalty",
              "Repairs & Warranty", "Roaming & International", "Security & Privacy", "Support & Service",
              "Wearables & Health"]

    tokenizer = AutoTokenizer.from_pretrained(repo)
    base = AutoModelForSequenceClassification.from_pretrained(
        "Qwen/Qwen3.5-4B",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True,
                                               bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.float16,
                                               bnb_4bit_use_double_quant=True),
        device_map="auto",
        num_labels=len(labels),
        problem_type="multi_label_classification",
    )
    base.config.get_text_config().pad_token_id = tokenizer.pad_token_id
    model = PeftModel.from_pretrained(base, repo).eval()

    return model, tokenizer, labels


def load_sentiment_classifier_model() -> SentimentClassifier:
    return SentimentClassifier(
        hf_hub_download(repo_id="prinstonsam/talkmap-sentiment-classifier",
                        filename="weights.json.gz"))


def load_urgency_classifier_model() -> UrgencyClassifier:
    return UrgencyClassifier(
        hf_hub_download(repo_id="prinstonsam/talkmap-urgency-classifier",
                        filename="weights.json.gz"))


def load_ner_model() -> object:
    return NERClassifier(model_name="Qwen/Qwen3.5-4B",
                         model_params=dict(quantization_config=BitsAndBytesConfig(
                             load_in_4bit=True,
                             bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16,
                             bnb_4bit_use_double_quant=True),
                             device_map="auto",
                             trust_remote_code=True,
                             torch_dtype=torch.float16,
                             attn_implementation="eager"))


class ClientTextProcessor:
    def __init__(self,
                 intent_classifier: PeftModel,
                 intent_tokenizer: TokenizersBackend | SentencePieceBackend,
                 intent_labels: List[str],
                 sentiment_classifier: SentimentClassifier,
                 urgency_classifier: UrgencyClassifier,
                 ner_model: NERClassifier):
        self._intent_classifier = intent_classifier
        self._intent_tokenizer = intent_tokenizer
        self._intent_labels = intent_labels
        self._sentiment_classifier = sentiment_classifier
        self._urgency_classifier = urgency_classifier
        self._ner_model = ner_model

    def process(self, text: str):
        inputs = self._intent_tokenizer(text,
                                        return_tensors="pt",
                                        truncation=True,
                                        max_length=256).to(self._intent_classifier.device)
        with torch.no_grad():
            intents_probs = torch.sigmoid(self._intent_classifier(**inputs).logits[0].float())

        intents = [self._intent_labels[i]
                   for i, p in enumerate(intents_probs)
                   if p >= 0.5]
        intents = intents if intents else ["Other"]

        sentiment = self._sentiment_classifier.predict(customer_turns=text)

        urgency = self._urgency_classifier.predict(text)

        named_entities = self._ner_model.extract_named_entities(client_text=text)

        return {"intents": intents,
                "sentiment": sentiment.get('label', 'neutral'),
                "urgency": urgency.get('label', 'medium'),
                "named_entities": named_entities}
