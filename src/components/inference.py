from typing import Tuple, List
import json

import torch
from datasets import Dataset, DatasetDict
from huggingface_hub import hf_hub_download
from peft import PeftModel
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer,
                          BitsAndBytesConfig,
                          TokenizersBackend,
                          SentencePieceBackend)

from src.components.instruction_retrieval import ArticleFinder
from src.components.ner import NERClassifier
from src.components.responses import draft_response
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


class ResponseDrafter:
    def __init__(self,
                 article_finder: ArticleFinder,
                 model,
                 tokenizer: TokenizersBackend | SentencePieceBackend):
        self._article_finder = article_finder
        self._model = model
        self._tokenizer = tokenizer

    def draft_response(self, text, intents, min_sim=0.08):
        articles, best_sim = self._article_finder.find(text, intents)
        return draft_response(self._model,
                              self._tokenizer,
                              text,
                              articles,
                              best_sim,
                              min_sim=min_sim)


def eval_text(text,
              client_text_processor: ClientTextProcessor,
              response_drafter: ResponseDrafter):
    processed_entry = client_text_processor.process(text)
    draft = response_drafter.draft_response(text, processed_entry['intents'], min_sim=0.08)

    return processed_entry, draft


def eval_and_show(dataset,
                  entry_id: int,
                  client_text_processor: ClientTextProcessor,
                  response_drafter: ResponseDrafter,
                  id2label):
    entry = dataset[entry_id]
    text = entry['text']
    labels = [id2label[l] for l in entry['labels']]

    processed_entry, draft = eval_text(text,
                                       client_text_processor=client_text_processor,
                                       response_drafter=response_drafter)

    correct_labels = [i for i in processed_entry["intents"] if i in labels]
    incorrect_labels = [i for i in processed_entry["intents"] if i not in labels]
    missed_labels = [i for i in labels if i not in processed_entry["intents"]]

    print("\n=== Текст ===")
    print(text)

    print("\n=== Метки ===")
    print(f'Ожидаемые метки: {labels}')
    print(f'✅ Верно присвоенные intent-метки: {correct_labels}')
    print(f'❌ Неверно присвоенные intent-метки: {incorrect_labels}')
    print(f'❓️ Пропущенные ожидаемые метки: {missed_labels}')

    print("\n=== Характеристика текста клиента ===")
    print(f'Тональность: {processed_entry["sentiment"]}')
    print(f'Срочность: {processed_entry["urgency"]}')
    print(f'Ключевые слова: {processed_entry["named_entities"]}')

    print("\n=== Черновик ответа ===")
    print(f"Черновик ответа:", json.dumps(draft, indent=4))
