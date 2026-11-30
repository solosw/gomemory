import copy
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import judge_layered_artifact as artifact
import judge_threeway
import score_layered as scorer
import test_score_layered as fixture_module


class JudgeLayeredArtifactTest(unittest.TestCase):
    def setUp(self):
        # Reuse the real audit fixture; only the local tokenizer is mocked there.
        self.fixture = fixture_module.ScoreLayeredTest(methodName="runTest")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        f = self.fixture
        self.root, self.prefix = f.root, f.prefix
        self.baseline = self.root / "old.metrics.json"
        original_questions = copy.deepcopy(f.questions)
        original_contexts = copy.deepcopy(f.contexts)
        original_queries = copy.deepcopy(f.queries)
        f.questions, f.answers, f.contexts, f.queries = [], [], [], []
        for i in range(20):
            question = copy.deepcopy(original_questions[i % 2])
            question.update(question_id=f"c1:qa:{i:04d}", question=f"Synthetic question {i}?",
                            category=i % 4 + 1)
            f.questions.append(question)
            f.answers.append({"question_id": question["question_id"], "hypothesis": question["answer"]})
            context = copy.deepcopy(original_contexts[i % 2])
            context.update(question_id=question["question_id"], question=question["question"])
            f.contexts.append(context)
            query = copy.deepcopy(original_queries[i % 2])
            query["question_id"] = question["question_id"]
            f.queries.append(query)
        f.report.update(selected_question_ids=[q["question_id"] for q in f.questions],
                        answered=20, queries=f.queries)
        f.report["configuration"]["MaxQuestions"] = 20
        # Foreign conversations may reuse turn IDs but must not enter evidence.
        f.write_rows(f.corpus, f.turns + [{**f.turns[0], "conversation_id": "foreign", "content": "Foreign."}])
        f.report["corpus_sha256"] = scorer.sha(f.corpus)
        f.write_rows(f.source_questions, f.questions)
        f.report["questions_sha256"] = scorer.sha(f.source_questions)
        f.flush()
        self.audit = scorer.score_run(self.prefix)
        self.old = {"shared": {
            "corpus_sha256": f.report["corpus_sha256"], "questions_sha256": f.report["questions_sha256"],
            "selected_question_ids": f.report["selected_question_ids"],
            "chat_model": "qwen:latest", "embedding_model": "nomic:latest",
            "model_digests": {"qwen": "sha1", "nomic:latest": "sha2"}, "space_id": "nomic-space"},
            "questions": [{**q, "hybrid-rerank": {"hypothesis": q["answer"] if i % 2 == 0 else "Old synthetic answer"}}
                          for i, q in enumerate(f.questions)]}
        self.save(self.baseline, self.old)
        self.metrics = artifact.suffix(self.prefix, ".metrics.json")
        self.save(self.metrics, self.audit)
        self.output = self.root / "blind"
        self.args = SimpleNamespace(prefix=self.prefix, baseline=self.baseline, output=self.output,
                                    inputs=artifact.suffix(self.output, ".inputs.json"),
                                    assignments=artifact.suffix(self.output, ".assignments.json"),
                                    verdicts=self.root / "verdicts.json", agent_id="fixture-agent", run_id="fixture-run")
        no_model = patch.object(judge_threeway, "request_json", side_effect=AssertionError("model calls forbidden"))
        self.no_model = no_model.start()
        self.addCleanup(no_model.stop)

    @staticmethod
    def save(path, value):
        path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")

    def prepared(self):
        blind, private = artifact.prepare(self.args)
        raw = {"calibration": [
            {"id": row["id"], "verdict": case["expected"], "reason": "Synthetic calibration fixture"}
            for row, case in zip(blind["calibration"], judge_threeway.CALIBRATION)],
            "results": [{"item_sha256": row["item_sha256"],
                         "verdict": "incorrect" if row["input"]["candidate_answer"] == "Old synthetic answer" else "correct",
                         "reason": "Synthetic fixture verdict; not a real answer evaluation"}
                        for row in blind["items"]]}
        self.save(self.args.verdicts, raw)
        return blind, private, raw

    def test_prepare_blinds_deduplicates_and_hides_calibration_expectations(self):
        blind, private, _ = self.prepared()
        self.assertEqual(len(blind["items"]), 30)
        self.assertEqual(len(private["assignments"]), 40)
        self.assertEqual(private["inputs_sha256"], artifact.digest(blind))
        self.assertEqual(blind["rubric"], judge_threeway.RUBRIC)
        self.assertNotIn("layered", json.dumps(blind["items"]))
        self.assertNotIn("hybrid-rerank", json.dumps(blind))
        self.assertNotIn("expected", json.dumps(blind))
        for row in blind["items"]:
            self.assertEqual(set(row), {"item_sha256", "input"})
            self.assertEqual(set(row["input"]), {"question", "reference_answer", "candidate_answer", "evidence"})
            self.assertEqual(row["item_sha256"], artifact.digest(row["input"]))
            self.assertEqual([e["turn_id"] for e in row["input"]["evidence"]], ["D1:1", "D1:2"])
            self.assertNotIn("Foreign.", json.dumps(row))
        for row in blind["calibration"]:
            self.assertEqual(row["id"], artifact.digest(row["input"]))
            self.assertNotIn("name", row["input"])
        self.assertIn("entire checksum-verified corpus", blind["instructions"])
        self.assertIn("never be fed back into generation", blind["instructions"])
        self.assertEqual(blind["corpus"]["sha256"], scorer.sha(self.fixture.corpus))
        self.no_model.assert_not_called()

    def test_aggregate_uses_assignment_denominators_and_separate_19q_sensitivity(self):
        self.prepared()
        report = artifact.aggregate(self.args)
        self.assertEqual(report["summary"]["layered"], {
            "correct": 20, "total": 20, "accuracy": 1,
            "by_category": {str(i): {"correct": 5, "total": 5, "accuracy": 1} for i in range(1, 5)}})
        old = report["summary"]["hybrid-rerank"]
        self.assertEqual((old["correct"], old["total"], old["accuracy"]), (10, 20, .5))
        self.assertEqual(old["by_category"]["2"], {"correct": 0, "total": 5, "accuracy": 0})
        sensitivity = report["sensitivity_excluding_disputed"]
        self.assertEqual((sensitivity["layered"]["correct"], sensitivity["layered"]["total"]), (19, 19))
        self.assertEqual((sensitivity["hybrid-rerank"]["correct"], sensitivity["hybrid-rerank"]["total"]), (10, 19))
        self.assertEqual(len(report["questions"]), 20)
        self.assertEqual(report["disputed_questions"], ["c1:qa:0005"])
        self.assertFalse(report["official_judge"])
        self.assertIsNone(report["judge"]["model_id"])
        self.assertIsNone(report["full_context_verification"])
        self.assertEqual(report["calibration_passed"], 5)
        self.assertIn("model_id=null", artifact.render(report))
        self.assertIn("10/19", artifact.render(report))
        self.assertIn("不是同预算", report["comparison_caveat"])
        self.no_model.assert_not_called()

    def test_same_session_radius_two_includes_original_text_and_never_crosses_boundaries(self):
        state, _, _ = artifact.build_artifacts(self.prefix, self.baseline)
        state["turns"] = [
            {"conversation_id": "c1", "session_id": "s1" if i < 6 else "s2", "turn_id": f"T{i}",
             "timestamp": "8 May 2023", "speaker": "Pat", "content": f"Original {i}"}
            for i in range(8)]
        for q in state["questions"]:
            q["evidence"] = ["T3", "T3"]
        with patch.object(artifact, "source_state", return_value=state):
            _, blind, _ = artifact.build_artifacts(self.prefix, self.baseline)
        for row in blind["items"]:
            evidence = row["input"]["evidence"]
            self.assertEqual([e["turn_id"] for e in evidence], [f"T{i}" for i in range(1, 6)])
            self.assertEqual(evidence[2]["content"], "Original 3")
        for q in state["questions"]:
            q["evidence"] = ["T5"]
        with patch.object(artifact, "source_state", return_value=state):
            _, blind, _ = artifact.build_artifacts(self.prefix, self.baseline)
        self.assertEqual([e["turn_id"] for e in blind["items"][0]["input"]["evidence"]], ["T3", "T4", "T5"])

    def test_partial_run_or_incomplete_audit_creates_nothing(self):
        original = copy.deepcopy(self.fixture.report)
        for status in ("running", "failed"):
            self.save(artifact.suffix(self.prefix, ".report.json"), {"status": status})
            with self.assertRaisesRegex(ValueError, "completed"):
                artifact.prepare(self.args)
            self.assertFalse(self.args.inputs.exists())
            self.assertFalse(self.args.assignments.exists())
        self.save(artifact.suffix(self.prefix, ".report.json"), original)
        self.audit["audit"]["completed"] = False
        self.save(self.metrics, self.audit)
        with self.assertRaisesRegex(ValueError, "complete layered audit"):
            artifact.prepare(self.args)
        self.assertFalse(self.args.inputs.exists())
        self.audit["audit"]["completed"] = True
        del self.audit["audit"]["tokenizer"]
        self.save(self.metrics, self.audit)
        with self.assertRaisesRegex(ValueError, "complete layered audit"):
            artifact.prepare(self.args)
        self.assertFalse(self.args.inputs.exists())

    def test_requires_exactly_twenty_questions_even_with_valid_completed_audit(self):
        f = self.fixture
        f.questions = f.questions[:-1]
        f.answers = f.answers[:-1]
        f.contexts = f.contexts[:-1]
        f.queries = f.queries[:-1]
        f.report.update(answered=19, queries=f.queries,
                        selected_question_ids=[q["question_id"] for q in f.questions])
        f.report["configuration"]["MaxQuestions"] = 19
        f.flush()
        self.save(self.metrics, scorer.score_run(self.prefix))
        with self.assertRaisesRegex(ValueError, "20 unique question IDs"):
            artifact.prepare(self.args)
        self.assertFalse(self.args.inputs.exists())

    def test_audit_manifest_and_saved_answer_tampering(self):
        original_audit = copy.deepcopy(self.audit)
        del self.audit["audit"]["artifacts"][".contexts.jsonl"]
        self.save(self.metrics, self.audit)
        with self.assertRaisesRegex(ValueError, "artifact manifest"):
            artifact.prepare(self.args)
        self.save(self.metrics, original_audit)
        answers_path = artifact.suffix(self.prefix, ".jsonl")
        answers_path.write_text(answers_path.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "source checksum"):
            artifact.prepare(self.args)
        self.assertFalse(self.args.inputs.exists())

    def test_rejects_model_digest_corpus_questions_and_selection_mismatch(self):
        original = copy.deepcopy(self.old)
        for key, value in (("corpus_sha256", "changed"), ("questions_sha256", "changed"),
                           ("selected_question_ids", self.old["shared"]["selected_question_ids"][:-1]),
                           ("model_digests", {"qwen": "other", "nomic:latest": "sha2"})):
            with self.subTest(key=key):
                damaged = copy.deepcopy(original)
                damaged["shared"][key] = value
                self.save(self.baseline, damaged)
                with self.assertRaises(ValueError):
                    artifact.prepare(self.args)
                self.assertFalse(self.args.inputs.exists())
        self.save(self.baseline, original)
        original["questions"][0]["question"] = "Changed question"
        self.save(self.baseline, original)
        with self.assertRaisesRegex(ValueError, "question content differs"):
            artifact.prepare(self.args)

    def test_aggregate_rebuild_rejects_inputs_sha_rubric_calibration_and_assignment_tampering(self):
        blind, private, _ = self.prepared()
        mutations = [
            (self.args.inputs, blind, lambda v: v["items"][0]["input"].update(candidate_answer="Tampered")),
            (self.args.inputs, blind, lambda v: v["items"][0].update(item_sha256="0" * 64)),
            (self.args.inputs, blind, lambda v: v.update(rubric="Changed rubric")),
            (self.args.inputs, blind, lambda v: v["calibration"][0]["input"].update(question="Changed calibration")),
            (self.args.assignments, private, lambda v: v["assignments"][0].update(group="hybrid-rerank")),
            (self.args.assignments, private, lambda v: v.update(inputs_sha256="0" * 64)),
        ]
        for path, original, change in mutations:
            with self.subTest(path=path, change=change):
                value = copy.deepcopy(original)
                change(value)
                self.save(path, value)
                with self.assertRaisesRegex(ValueError, "differ from rebuilt"):
                    artifact.aggregate(self.args)
                self.save(path, original)
        # Even consistent new inputs/assignments cannot silently replace a saved source.
        self.old["questions"][0]["hybrid-rerank"]["hypothesis"] = "Changed source"
        self.save(self.baseline, self.old)
        with self.assertRaisesRegex(ValueError, "differ from rebuilt"):
            artifact.aggregate(self.args)

    def test_duplicate_missing_extra_calibrations_and_results_are_rejected(self):
        _, _, original = self.prepared()
        for phase in ("calibration", "results"):
            for change in ("duplicate", "missing", "extra"):
                with self.subTest(phase=phase, change=change):
                    raw = copy.deepcopy(original)
                    if change == "duplicate":
                        raw[phase].append(raw[phase][0])
                    elif change == "missing":
                        raw[phase].pop()
                    else:
                        row = copy.deepcopy(raw[phase][0])
                        row["id" if phase == "calibration" else "item_sha256"] = "unexpected"
                        raw[phase].append(row)
                    self.save(self.args.verdicts, raw)
                    with self.assertRaisesRegex(ValueError, "duplicate|missing or extra"):
                        artifact.aggregate(self.args)

    def test_all_five_calibrations_must_pass_and_verdict_reason_is_strict(self):
        _, _, original = self.prepared()
        for i in range(5):
            raw = copy.deepcopy(original)
            row = raw["calibration"][i]
            row["verdict"] = "incorrect" if row["verdict"] == "correct" else "correct"
            self.save(self.args.verdicts, raw)
            with self.assertRaisesRegex(ValueError, "failed calibration"):
                artifact.aggregate(self.args)
        for phase in ("calibration", "results"):
            for fields in ({"verdict": "maybe"}, {"reason": "  "}, {"reason": 1}, {"unexpected": True}):
                raw = copy.deepcopy(original)
                raw[phase][0].update(fields)
                self.save(self.args.verdicts, raw)
                with self.assertRaises(ValueError):
                    artifact.aggregate(self.args)
        raw = copy.deepcopy(original)
        raw["context_verification"] = "Checked full synthetic corpus, not a real dataset."
        self.save(self.args.verdicts, raw)
        self.assertEqual(artifact.aggregate(self.args)["full_context_verification"], raw["context_verification"])
        self.args.agent_id = " "
        with self.assertRaisesRegex(ValueError, "agent-id"):
            artifact.aggregate(self.args)

    def test_duplicate_json_fields_and_nonfinite_are_rejected(self):
        self.prepared()
        for text in ('{"calibration":[],"calibration":[],"results":[]}', '{"calibration":NaN,"results":[]}'):
            self.args.verdicts.write_text(text)
            with self.assertRaisesRegex(ValueError, "duplicate JSON key|non-finite"):
                artifact.aggregate(self.args)

    def cli(self, *args):
        return subprocess.run([sys.executable, "-B", str(Path(artifact.__file__)), *map(str, args)],
                              capture_output=True, text=True, timeout=15)

    def test_cli_outputs_new_files_only_and_failed_aggregate_writes_no_scores(self):
        self.prepared()
        inputs_before = self.args.inputs.read_bytes()
        with self.assertRaisesRegex(ValueError, "already exists"):
            artifact.prepare(self.args)
        self.assertEqual(self.args.inputs.read_bytes(), inputs_before)
        output = self.root / "result"
        common = ("--prefix", self.prefix, "--baseline", self.baseline, "--inputs", self.args.inputs,
                  "--assignments", self.args.assignments, "--verdicts", self.args.verdicts,
                  "--agent-id", self.args.agent_id, "--run-id", self.args.run_id, "--output", output)
        raw = artifact.load(self.args.verdicts)
        bad_calibration = copy.deepcopy(raw)
        bad_calibration["calibration"][0]["verdict"] = "incorrect"
        self.save(self.args.verdicts, bad_calibration)
        result = self.cli("aggregate", *common)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("failed calibration", result.stderr)
        self.assertFalse(artifact.suffix(output, ".report.json").exists())
        self.assertFalse(artifact.suffix(output, ".md").exists())
        raw["results"].pop()
        self.save(self.args.verdicts, raw)
        result = self.cli("aggregate", *common)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertFalse(artifact.suffix(output, ".report.json").exists())
        self.assertFalse(artifact.suffix(output, ".md").exists())
        # Restore valid synthetic verdicts without recreating the prepared artifacts.
        _, blind, _ = artifact.build_artifacts(self.prefix, self.baseline)
        raw["results"] = [{"item_sha256": row["item_sha256"], "verdict": "correct", "reason": "Fixture"}
                          for row in blind["items"]]
        self.save(self.args.verdicts, raw)
        result = self.cli("aggregate", *common)
        self.assertEqual(result.returncode, 0, result.stderr)
        report_path = artifact.suffix(output, ".report.json")
        saved = report_path.read_bytes()
        self.assertEqual(artifact.load(report_path)["status"], "completed")
        self.assertTrue(artifact.suffix(output, ".md").exists())
        result = self.cli("aggregate", *common)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(report_path.read_bytes(), saved)
        fresh = self.root / "cli-blind"
        result = self.cli("prepare", "--prefix", self.prefix, "--baseline", self.baseline, "--output", fresh)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(artifact.load(artifact.suffix(fresh, ".inputs.json")), artifact.load(self.args.inputs))

    def test_second_existing_output_prevents_first_output_creation(self):
        self.args.assignments.write_text("existing private file")
        with self.assertRaisesRegex(ValueError, "already exists"):
            artifact.prepare(self.args)
        self.assertFalse(self.args.inputs.exists())
        self.assertEqual(self.args.assignments.read_text(), "existing private file")


if __name__ == "__main__":
    unittest.main()
