import csv
import random
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from src.config import DATA_DIR, SEED

CLIENTS_PATH = DATA_DIR / "selected_convos_clients.csv"
SENTIMENT_DIR = DATA_DIR / "sentiment"
WINDOWS = (1, 2, 3, 4, 6, 8, 10)
AUDIT_WINDOW = 3
AUDIT_SIZE = 100
LATE_AUDIT_WINDOW = 8
LATE_AUDIT_SIZE = 32
VALIDATION_SIZE = 200

_CREDENTIAL = re.compile(
    r"(?i)(\b(?:pin(?:\s+(?:code|number))?|passcode|"
    r"(?:account|phone|card)\s+(?:number|no\.?))"
    r"(?:\s*\bis\b)?[\s.:#=]*(?=\d))(\d(?:[ .()-]*\d){2,18})(?!\d)"
)

_LONG_NUMBER = re.compile(r"(?<!\w)\d{7,19}(?!\w)")


def normalize_turn(text: str) -> str:
    """Normalize transcript whitespace and mask common numeric credentials."""
    normalized = _CREDENTIAL.sub(r"\1[redacted]", " ".join(text.split()))
    return _LONG_NUMBER.sub("[redacted]", normalized)


def load_customer_dialogues(path: Path = CLIENTS_PATH) -> dict[str, tuple[str, ...]]:
    grouped = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"conversation_id", "date_time", "text"}.issubset(
            reader.fieldnames or ()
        ):
            raise ValueError(f"{path}: expected conversation_id, date_time and text")
        for row in reader:
            if row.get("speaker", "client") != "client":
                continue
            text = normalize_turn(row["text"] or "")
            if text:
                timestamp = datetime.fromisoformat(row["date_time"])
                grouped[row["conversation_id"]].append((timestamp, text))
    return {
        conversation_id: tuple(
            text for _, text in sorted(turns, key=lambda turn: turn[0])
        )
        for conversation_id, turns in grouped.items()
    }


def sentiment_split(conversations: dict[str, tuple[str, ...]]) -> dict[str, str]:
    """Freeze conversation IDs before obtaining or inspecting sentiment labels."""
    ids = sorted(conversations)
    if len(ids) <= AUDIT_SIZE + VALIDATION_SIZE:
        raise ValueError(
            "Not enough conversations for the fixed train/validation/audit split"
        )
    random.Random(SEED).shuffle(ids)
    return {
        **dict.fromkeys(ids[:AUDIT_SIZE], "audit"),
        **dict.fromkeys(ids[AUDIT_SIZE : AUDIT_SIZE + VALIDATION_SIZE], "validation"),
        **dict.fromkeys(ids[AUDIT_SIZE + VALIDATION_SIZE :], "train"),
    }


def late_audit_ids(
    conversations: dict[str, tuple[str, ...]], splits: dict[str, str]
) -> list[str]:
    return [
        cid
        for cid, split in splits.items()
        if split == "audit" and len(conversations[cid]) >= LATE_AUDIT_WINDOW
    ][:LATE_AUDIT_SIZE]
