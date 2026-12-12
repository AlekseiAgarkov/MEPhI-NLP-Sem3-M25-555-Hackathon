import csv
import tempfile
import unittest
from pathlib import Path

from src.components.sentiment import LABELS, SentimentClassifier
from src.data.sentiment_data import load_customer_dialogues, sentiment_split


class SentimentDataTest(unittest.TestCase):
    def test_orders_fractional_timestamps_and_excludes_agent(self):
        rows = [
            ("c1", "2023-01-01T10:00:00.1+00:00", "client", "My PIN is #1234."),
            ("c1", "2023-01-01T10:00:00+00:00", "client", "  Hello   there!  "),
            ("c1", "2023-01-01T10:00:00.05+00:00", "agent", "How can I help?"),
            ("c1", "2023-01-01T10:00:01+00:00", "client", " "),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dialogues.csv"
            with path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(("conversation_id", "date_time", "speaker", "text"))
                writer.writerows(rows)
            actual = load_customer_dialogues(path)
        self.assertEqual(actual, {"c1": ("Hello there!", "My PIN is #[redacted].")})

    def test_split_is_deterministic_at_conversation_level(self):
        sample = {str(i): ("first", "second", "third") for i in range(310)}
        split = sentiment_split(sample)
        self.assertEqual(split, sentiment_split(dict(reversed(list(sample.items())))))
        self.assertEqual(set(split), set(sample))
        self.assertEqual(list(split.values()).count("audit"), 100)
        self.assertEqual(list(split.values()).count("validation"), 200)


class SentimentInferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = SentimentClassifier()

    def test_message_and_single_turn_list_agree(self):
        message = "I've been told this charge would be removed. It is still on my bill."
        result = self.model.predict(message)
        self.assertEqual(result, self.model.predict([message, " "]))
        self.assertEqual(tuple(result["scores"]), LABELS)
        self.assertAlmostEqual(sum(result["scores"].values()), 1)
        self.assertEqual(result["confidence"], max(result["scores"].values()))

    def test_uses_latest_ten_nonempty_turns(self):
        turns = ["Yes, I have tried restarting."] * 9 + ["My calls keep dropping."]
        result = self.model.predict(turns)
        self.assertEqual(result["n_turns"], 10)
        self.assertEqual(result, self.model.predict(["Earlier turn", "", *turns]))

    def test_rejects_empty_dialogue(self):
        with self.assertRaisesRegex(ValueError, "non-empty"):
            self.model.predict([" ", ""])


if __name__ == "__main__":
    unittest.main()
