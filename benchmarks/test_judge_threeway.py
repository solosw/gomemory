import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import judge_threeway as judge
from score_judge_artifact import indexed

class JudgeTests(unittest.TestCase):
    def test_artifact_rejects_duplicate_ids(self):
        with self.assertRaisesRegex(ValueError,"duplicate"):
            indexed([{"id":"a"},{"id":"a"}],"id",{"a"})

    def test_artifact_rejects_missing_or_extra_ids(self):
        for rows in ([{"id":"a"}], [{"id":"a"},{"id":"b"},{"id":"c"}]):
            with self.assertRaisesRegex(ValueError,"missing or extra"):
                indexed(rows,"id",{"a","b"})

    def test_strict_response_validation(self):
        good={"verdict":"correct","reason":"Equivalent meaning."}
        self.assertEqual(judge.validate_verdict(json.dumps(good)),good)
        invalid=[dict(good,extra=1),dict(good,reason=""),dict(good,error_type="incomplete"),dict(good,verdict="yes")]
        for value in invalid:
            with self.assertRaises(ValueError): judge.validate_verdict(json.dumps(value))
        with self.assertRaises(ValueError): judge.validate_verdict('{"verdict":"correct","verdict":"incorrect","error_type":"none","reason":"x"}')

    def test_summary_preserves_per_question_denominators(self):
        assignments=[{"mode":mode,"category":cat,"item_sha256":key} for mode in judge.MODES for cat,key in [(1,"a"),(2,"b")]]
        verdicts={"a":{"verdict":"correct","error_type":"none"},"b":{"verdict":"incorrect","error_type":"temporal"}}
        for result in judge.summarize(assignments,verdicts).values():
            self.assertEqual((result["correct"],result["total"],result["accuracy"]),(1,2,0.5))
            self.assertEqual(result["by_category"]["2"]["accuracy"],0)

    def fixture(self):
        q={"question_id":"q1","conversation_id":"conv","question":"What?","answer":"A","category":1,"evidence":["D1"],**{m:{"hypothesis":"A"} for m in judge.MODES}}
        return {"shared":{"corpus_sha256":"sha","chat_model":"judge"},"questions":[q],"summary":{}}

    def test_inputs_deduplicate_and_hide_mode(self):
        with tempfile.TemporaryDirectory() as temp:
            corpus=Path(temp)/"corpus"
            corpus.write_text(json.dumps({"conversation_id":"conv","turn_id":"D1","session_id":"s1","timestamp":"date","speaker":"Pat","content":"A"}))
            base=self.fixture();base["shared"]["corpus_sha256"]=judge.sha(corpus.read_bytes())
            with patch.object(judge,"score_run",return_value=base):
                _,items,assignments=judge.prepare_inputs(Path(temp)/"run",corpus)
            self.assertEqual(len(items),1);self.assertEqual(len(assignments),3)
            self.assertNotIn("mode",next(iter(items.values())))
            self.assertEqual(next(iter(items.values()))["evidence"][0]["content"],"A")
            corpus.write_text("tampered")
            with patch.object(judge,"score_run",return_value=base):
                with self.assertRaises(ValueError): judge.prepare_inputs(Path(temp)/"run",corpus)

    def test_calibration_failure_does_not_publish_accuracy(self):
        with tempfile.TemporaryDirectory() as temp:
            prefix=Path(temp)/"input";out=Path(temp)/"output"
            for suffix in (".questions.jsonl",".memories.jsonl")+tuple("."+m+".jsonl" for m in judge.MODES): Path(str(prefix)+suffix).write_text("[]")
            args=argparse.Namespace(prefix=prefix,output=out,corpus=Path(temp)/"unused",host="http://127.0.0.1:11434",model="judge",timeout=1,disputed_question=[])
            def response(host,endpoint,payload=None,timeout=120):
                if endpoint=="/api/tags": return {"models":[{"name":"judge","digest":"fixed"}]}
                return {"done":True,"done_reason":"stop","message":{"content":json.dumps({"verdict":"incorrect","reason":"Wrong."})}}
            with patch.object(judge,"prepare_inputs",return_value=(self.fixture(),{},[])),patch.object(judge,"request_json",side_effect=response):
                with self.assertRaisesRegex(ValueError,"calibration"): judge.run(args)
            report=json.loads(Path(str(out)+".report.json").read_text())
            self.assertEqual(report["status"],"failed");self.assertNotIn("summary",report)
            self.assertFalse(Path(str(out)+".md").exists())
            with patch.object(judge,"prepare_inputs",return_value=(self.fixture(),{},[])),patch.object(judge,"request_json",side_effect=response):
                with self.assertRaisesRegex(ValueError,"prefix must be new"): judge.run(args)

if __name__=="__main__": unittest.main()
