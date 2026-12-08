import csv
import urllib.request
from pathlib import Path
from typing import Set

import pandas as pd

from src.config import DATA_DIR

__all__ = ['load_ngsl']


def download_ngsl(path):
    url = "https://www.newgeneralservicelist.com/s/NGSL_12_lemmatized_for_research.csv"

    with urllib.request.urlopen(url) as response:
        lines = response.read().decode("utf-8-sig").splitlines()

    ngsl_words = set()
    for row in csv.reader(lines):
        if row and not row[0].startswith("##"):
            ngsl_words.update(w.strip().lower() for w in row if w.strip())

    print(len(ngsl_words), "words loaded")

    with open(Path(path) / "ngsl_words.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["word"])
        for word in sorted(ngsl_words):
            writer.writerow([word])


def load_ngsl(fp=DATA_DIR / "ngsl_words.csv") -> Set[str]:
    return set(pd.read_csv(fp)['word'].tolist())


if __name__ == "__main__":
    download_ngsl(path=DATA_DIR)
