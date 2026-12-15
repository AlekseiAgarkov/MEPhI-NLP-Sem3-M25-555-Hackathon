# Предсказания intent-модели k=3 на тестовых диалогах. Запускается на Runpod, GPU.
# Запуск: рядом лежат id2label.json и папка adapter_k3 с адаптером
# prinstonsam/talkmap-intent-classifier-k3. Токен Hugging Face передаётся через HF_TOKEN.
import json, time
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from peft import PeftModel
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig

K = 3
BASE = "Qwen/Qwen3.5-4B"
ADAPTER = "adapter_k3"
id2label = {int(i): l for i, l in json.load(open("id2label.json")).items()}
labels = [id2label[i] for i in range(len(id2label))]
label2id = {l: i for i, l in id2label.items()}

ds = load_dataset("agarkov-aleksei1/selected-client-conversations-labeled")["test"].to_pandas()
print(ds.shape, list(ds.columns), flush=True)

# тот же вход, что в обучении: первые K реплик клиента через перевод строки
rows = []
for cid, g in ds.sort_values(["conversation_id", "date_time"]).groupby("conversation_id"):
    g = g.head(K)
    if len(g) < K:
        continue
    rows.append({"conversation_id": cid, "text": "\n".join(g.text), "labels": list(g.labels.iloc[0])})
test = pd.DataFrame(rows)
print("диалогов:", len(test), flush=True)

tokenizer = AutoTokenizer.from_pretrained(ADAPTER)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
                         bnb_4bit_use_double_quant=True)
base = AutoModelForSequenceClassification.from_pretrained(
    BASE, quantization_config=bnb, device_map="auto", num_labels=len(labels),
    problem_type="multi_label_classification")
base.config.pad_token_id = tokenizer.pad_token_id
base.config.get_text_config().pad_token_id = tokenizer.pad_token_id
model = PeftModel.from_pretrained(base, ADAPTER).eval()
print("model loaded", torch.cuda.get_device_name(0), flush=True)

probs = []
t0 = time.time()
for i, text in enumerate(test.text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(model.device)
    with torch.no_grad():
        probs.append(torch.sigmoid(model(**inputs).logits[0].float()).cpu().numpy())
    if (i + 1) % 50 == 0:
        print(f"{i + 1}/{len(test)} {time.time() - t0:.0f}s", flush=True)
probs = np.array(probs)

y = np.zeros_like(probs, dtype=int)
for i, labs in enumerate(test.labels):
    for l in labs:
        y[i, l if isinstance(l, (int, np.integer)) else label2id[l]] = 1
pred = (probs >= 0.5).astype(int)
f1 = f1_score(y, pred, average="macro", zero_division=0)
print("macro_f1 при пороге 0.5:", round(f1, 3), "(в обучении было 0.444)", flush=True)
per = f1_score(y, pred, average=None, zero_division=0)
out = pd.DataFrame(probs, columns=labels)
out.insert(0, "conversation_id", test.conversation_id)
out.to_csv("intent_probs_test.csv", index=False)
pd.DataFrame({"label": labels, "f1": per.round(3), "support": y.sum(0), "predicted": pred.sum(0)}).to_csv("intent_f1_by_label.csv", index=False)
json.dump({"macro_f1": round(float(f1), 4), "n": len(test), "where": "Runpod, " + torch.cuda.get_device_name(0),
           "threshold": 0.5, "seconds": round(time.time() - t0)}, open("intent_pred_meta.json", "w"))
print("без единой категории выше порога:", int((pred.sum(1) == 0).sum()), flush=True)
print("done", flush=True)
