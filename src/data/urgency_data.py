import csv
import re

from src.components.urgency_rules import LABELS
from src.config import DATA_DIR
from src.data.sentiment_data import sentiment_split

URGENCY_DIR = DATA_DIR / "urgency"
WINDOWS = (1, 2, 3, 5, 8, 10)
AUDIT_WINDOW = 3

_RISK_CUE = re.compile(
    r"\b(?:fraud|scam|stolen|lost (?:my|the)|compromised|hacked|unauthori[sz]ed|suspicious|"
    r"no service|emergency|stranded|on[ -]call|today|tomorrow|urgently|immediately|can.t make|unable to make)\b",
    re.IGNORECASE,
)


def urgency_split(dialogues):
    splits = sentiment_split(dialogues)
    selected = {
        group: [
            cid
            for cid, split in splits.items()
            if split == group
            and _RISK_CUE.search(" ".join(dialogues[cid][:AUDIT_WINDOW]))
        ]
        for group in ("train", "validation")
    }
    for cid in selected["train"][:20] + selected["validation"][:10]:
        splits[cid] = "challenge"
    return splits


def teacher_examples(dialogues, splits):
    with (URGENCY_DIR / "qwen_sample.csv").open(encoding="utf-8", newline="") as stream:
        keys = {
            (row["conversation_id"], int(row["n_turns"]))
            for row in csv.DictReader(stream)
        }
    if any(
        cid not in splits or n not in WINDOWS or n > len(dialogues[cid])
        for cid, n in keys
    ):
        raise ValueError("Invalid urgency teacher sample")
    return keys


def read_labels(path, dialogues, allowed_ids, *, allowed_windows=None):
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"conversation_id", "n_turns", "label"}.issubset(
            reader.fieldnames or ()
        ):
            raise ValueError(f"{path}: expected conversation_id, n_turns and label")
        for row in reader:
            cid, window = row["conversation_id"], int(row["n_turns"])
            label = row["label"].strip().lower()
            key = cid, window
            if (
                cid not in allowed_ids
                or window not in WINDOWS
                or window > len(dialogues[cid])
                or label not in LABELS
                or key in result
                or (allowed_windows is not None and window not in allowed_windows)
            ):
                raise ValueError(
                    f"{path}:{reader.line_num}: unexpected label row {key}"
                )
            result[key] = label
    return dict(sorted(result.items()))
