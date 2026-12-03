import datasets
from datasets import load_dataset


def load_telecom_conversation_corpus() -> datasets.arrow_dataset.Dataset:
    return load_dataset("talkmap/telecom-conversation-corpus", split="train")
