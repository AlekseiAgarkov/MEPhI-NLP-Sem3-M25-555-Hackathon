import datasets
from datasets import load_dataset


def load_telecom_conversation_corpus() -> datasets.arrow_dataset.Dataset:
    return load_dataset("talkmap/telecom-conversation-corpus", split="train")


def load_conversations_labeled_dataset() -> datasets.arrow_dataset.DatasetDict:
    return load_dataset("agarkov-aleksei1/selected-conversations-labeled")


def load_client_conversations_labeled_dataset() -> datasets.arrow_dataset.DatasetDict:
    return load_dataset("agarkov-aleksei1/selected-client-conversations-labeled")


def load_agent_conversations_labeled_dataset() -> datasets.arrow_dataset.DatasetDict:
    return load_dataset("agarkov-aleksei1/selected-agent-conversations-labeled")
