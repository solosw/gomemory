import json
from pathlib import Path
import tempfile
import unittest

import compare
import prepare


def fixture():
    return [{"sample_id": "sample", "observation": "SECRET_OBSERVATION",
             "session_summary": "SECRET_SUMMARY", "event_summary": "SECRET_EVENTS",
             "conversation": {
                 "speaker_a": "A", "speaker_b": "B",
                 "session_10": [{"dia_id": "D10:1", "speaker": "B", "text": "late",
                                 "blip_caption": "a tree", "qa": "SECRET_NESTED"}],
                 "session_10_date_time": "late date",
                 "session_2": [{"dia_id": "D2:1", "speaker": "A", "text": "early"}],
                 "session_2_date_time": "early date"},
             "qa": [{"question": "test", "answer": "SECRET_ANSWER", "category": 1, "evidence": ["D2:1"]},
                    {"question": "trap", "category": 5, "adversarial_answer": "WRONG_GUESS", "evidence": []},
                    {"question": "count", "answer": 2, "category": 4, "evidence": []}]}]


class PreparationTests(unittest.TestCase):
    def test_allowlist_prevents_label_leakage_and_sorts_sessions_numerically(self):
        corpus, questions, stats = prepare.prepare_records(fixture())
        self.assertEqual([row["session_id"] for row in corpus], ["session_2", "session_10"])
        self.assertEqual(set(corpus[0]), {"conversation_id", "session_id", "turn_id", "timestamp", "speaker", "content"})
        self.assertNotIn("SECRET", json.dumps(corpus))
        self.assertIn("[Date: early date] A: early", corpus[0]["content"])
        self.assertIn("[Image caption: a tree]", corpus[1]["content"])
        self.assertEqual([row["question_id"] for row in questions], ["sample:qa:0000", "sample:qa:0002"])
        self.assertEqual(questions[1]["answer"], "2")
        self.assertEqual(stats["questions_selected"], 2)

    def test_adversarial_missing_answer_is_null_not_the_adversarial_answer(self):
        _, questions, _ = prepare.prepare_records(fixture(), include_adversarial=True)
        self.assertIsNone(questions[1]["answer"])
        self.assertNotIn("adversarial_answer", questions[1])
        self.assertEqual(questions[2]["question_id"], "sample:qa:0002")

    def test_manifest_and_files_match_actual_input(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.json"
            source.write_text(json.dumps(fixture()), encoding="utf-8")
            out = Path(directory) / "data"
            manifest = prepare.prepare(source, out)
            self.assertEqual(manifest["source_bytes"], source.stat().st_size)
            self.assertEqual(manifest["statistics"]["turns"], 2)
            self.assertEqual(len(compare.read_jsonl(out / "locomo.questions.jsonl")), 2)
            self.assertEqual(manifest, json.loads((out / "locomo.manifest.json").read_text()))

    def test_duplicate_turn_ids_rejected(self):
        data = fixture()
        data[0]["conversation"]["session_10"][0]["dia_id"] = "D2:1"
        with self.assertRaises(ValueError):
            prepare.prepare_records(data)


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.questions = [{"question_id": "q1", "category": 1, "answer": "red blue"},
                          {"question_id": "q2", "category": 2, "answer": "7 May 2023"}]

    def test_missing_predictions_do_not_reduce_denominator(self):
        report = compare.compare(self.questions, [{"question_id": "q1", "hypothesis": "red blue"}], [])
        self.assertEqual(report["denominator"], 2)
        self.assertEqual(report["overall"]["gomemory"]["em"], 0.5)
        self.assertEqual(report["overall"]["gomemory"]["missing"], 1)
        self.assertEqual(report["overall"]["mem0"]["missing"], 2)
        self.assertEqual(report["by_category"]["2"]["gomemory"]["em"], 0)
        self.assertEqual(report["paired"]["em"]["gomemory_wins"], 1)

    def test_unknown_and_duplicate_predictions_and_gold_are_rejected(self):
        duplicate = [{"question_id": "q1", "hypothesis": "x"}] * 2
        unknown = [{"question_id": "unknown", "hypothesis": "x"}]
        for predictions in (duplicate, unknown):
            with self.assertRaises(ValueError):
                compare.compare(self.questions, predictions, [])
        with self.assertRaises(ValueError):
            compare.compare(self.questions + [self.questions[0]], [], [])

    def test_generic_f1_counts_repeated_tokens_and_normalizes(self):
        self.assertEqual(compare.score("The RED, blue!", "red blue")["em"], 1)
        self.assertAlmostEqual(compare.score("red red blue", "red blue")["token_f1"], 0.8)
        self.assertEqual(compare.score("", "red blue")["token_f1"], 0)

    def test_adversarial_excluded_even_if_present_in_gold(self):
        report = compare.compare(self.questions + [{"question_id": "q5", "category": 5, "answer": None}],
                                 [{"question_id": "q5", "hypothesis": "wrong guess"}], [])
        self.assertEqual(report["denominator"], 2)
        self.assertEqual(report["excluded_adversarial"], 1)
        self.assertFalse(report["official_judge"])


if __name__ == "__main__":
    unittest.main()
