import unittest

from src.components.urgency import UrgencyClassifier
from src.components.urgency_rules import priority_evidence, rule_priority
from src.data.sentiment_data import load_customer_dialogues
from src.data.urgency_data import teacher_examples, urgency_split


class UrgencyPolicyTest(unittest.TestCase):
    def assert_priority(self, expected, *turns):
        self.assertEqual(rule_priority(priority_evidence(turns)), expected)

    def test_hypothetical_theft_and_active_theft(self):
        self.assert_priority("low", "What if my phone is stolen? Can I suspend my SIM?")
        self.assert_priority(
            "high", "My phone was stolen.", "Here is my account number."
        )

    def test_anger_alone_keeps_actual_fault_at_medium(self):
        self.assert_priority(
            "medium",
            "This is ridiculous. The streaming app keeps crashing. Fix it ASAP.",
        )

    def test_partial_outage_and_hypothetical_emergency_stay_medium(self):
        self.assert_priority(
            "medium",
            "I'm calling about my mobile hotspot.",
            "It keeps saying no service. What if I have a medical emergency today?",
        )

    def test_blocking_deadline_requires_consequences_and_time(self):
        self.assert_priority(
            "medium", "My app is not working. I need this fixed for work ASAP."
        )
        self.assert_priority(
            "high",
            "My mobile data keeps dropping.",
            "I have an important call now and need the connection.",
        )

    def test_account_risk_supports_both_spellings(self):
        for spelling in ("unauthorized", "unauthorised"):
            with self.subTest(spelling=spelling):
                self.assert_priority(
                    "high", f"I see an {spelling} transfer on my account."
                )

    def test_loss_of_primary_line_is_high(self):
        self.assert_priority(
            "high", "There is no service on my phone. I can't make or receive calls."
        )

    def test_confirmed_fix_and_uncertain_fix(self):
        first = "My mobile service is down. I can't make or receive calls."
        self.assert_priority("high", first, "I will see if it works now.")
        self.assert_priority(
            "low", first, "I can make calls again. The service is restored."
        )

    def test_unrelated_resolution_cannot_clear_account_risk(self):
        self.assert_priority(
            "high",
            "I noticed suspicious transactions on my account.",
            "The Wi-Fi is working now.",
        )

    def test_actual_safety_emergency_is_high(self):
        self.assert_priority(
            "high",
            "I'm in an emergency. There was a serious accident and I am trapped.",
        )
        self.assert_priority("low", "What if I need to call someone in an emergency?")


class UrgencySplitTest(unittest.TestCase):
    def test_audit_and_challenge_have_exact_teacher_comparison_keys(self):
        dialogues = load_customer_dialogues()
        splits = urgency_split(dialogues)
        keys = teacher_examples(dialogues, splits)
        self.assertEqual(sum(split == "audit" for split in splits.values()), 100)
        self.assertEqual(sum(split == "challenge" for split in splits.values()), 30)
        for cid, split in splits.items():
            if split in ("audit", "challenge"):
                self.assertIn((cid, 3), keys)
                self.assertNotIn((cid, 1), keys)


class UrgencyInferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = UrgencyClassifier()

    def test_early_critical_evidence_persists_past_the_text_window(self):
        result = self.model.predict(
            ["My SIM card was stolen."] + ["Okay, one moment."] * 11
        )
        self.assertEqual(result["label"], "high")
        self.assertEqual(result["decision_source"], "critical_evidence")
        self.assertEqual(result["n_turns"], 12)
        self.assertAlmostEqual(sum(result["model_scores"].values()), 1)

    def test_empty_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "non-empty"):
            self.model.predict(["", " "])
