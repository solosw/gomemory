import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from score_threeway import MODES, SHARED, score_run

class ScoreThreewayTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.prefix = Path(self.temp.name)/"run"
        self.write(".memories.jsonl", b"{}\n")
        digest = hashlib.sha256(b"{}\n").hexdigest()
        self.base = {k: "same" for k in SHARED}
        self.base.update(status="completed", selected_question_ids=["q1","q2"], snapshot_sha256=digest, top_k=10, answered=2)
        self.dump(".report.json", {"status":"completed","snapshot_sha256":digest,"writes_confirmed":1,"memories_confirmed":1})
        questions = [{"question_id":q,"question":"Where?","answer":"The beach","category":1,"evidence":["D1:1"]} for q in ("q1","q2")]
        self.jsonl(".questions.jsonl", questions)
        traces = []
        for mode in MODES:
            r = dict(self.base, queries=[{"question_id":q,"source_ids":["D1:1"],"recall_ms":1,"answer_ms":2} for q in ("q1","q2")])
            self.dump("."+mode+".jsonl.report.json",r)
            self.jsonl("."+mode+".jsonl",[{"question_id":q,"hypothesis":"beach"} for q in ("q1","q2")])
            traces.extend({"retrieval":mode,"question_id":q,"stages":{"final":[{"source_ids":["D1:1"],"score":1}]}} for q in ("q1","q2"))
        self.jsonl(".trace.jsonl", traces)
    def write(self,suffix,data):
        Path(str(self.prefix)+suffix).write_bytes(data)
    def dump(self,suffix,data):
        self.write(suffix,json.dumps(data).encode())
    def jsonl(self,suffix,rows):
        self.write(suffix,("\n".join(map(json.dumps,rows))+"\n").encode())
    def test_scores_and_per_question_evidence_denominator(self):
        r=score_run(self.prefix)
        for mode in MODES:
            self.assertEqual(r["summary"][mode]["token_f1"],1)
            self.assertEqual(r["summary"][mode]["evidence_total"],2)
            self.assertEqual(r["summary"][mode]["evidence_hits"],2)
    def test_top30_reports_full_context_and_strict_top10(self):
        from score_threeway import render
        sources = ["noise" + str(i) for i in range(10)] + ["D1:1"]
        for mode in MODES:
            r = json.loads(Path(str(self.prefix) + "." + mode + ".jsonl.report.json").read_text())
            r["top_k"] = 30
            for q in r["queries"]:
                q["source_ids"] = sources
            self.dump("." + mode + ".jsonl.report.json", r)
        traces = [json.loads(line) for line in Path(str(self.prefix) + ".trace.jsonl").read_text().splitlines()]
        for t in traces:
            t["stages"]["final"] = [{"source_ids":[source],"score":1} for source in sources]
        self.jsonl(".trace.jsonl", traces)
        report = score_run(self.prefix)
        for s in report["summary"].values():
            self.assertEqual(s["evidence_hits"], 2)
            self.assertEqual(s["evidence_hits_at_10"], 0)
            self.assertEqual(s["evidence_recall_at_k"], 1)
            self.assertEqual(s["evidence_recall_at_10"], 0)
        self.assertIn("最终 Top 30", render(report, self.prefix))

    def test_latency_uses_complete_query_totals(self):
        from score_threeway import latency_stats
        s = latency_stats([{"recall_ms":1,"answer_ms":100},{"recall_ms":100,"answer_ms":1},{"recall_ms":2,"answer_ms":2}])
        self.assertEqual(s["total_ms_median"],101)
        self.assertEqual(s["total_ms_p95"],101)
        self.assertAlmostEqual(s["total_ms_mean"],206/3)
        s = latency_stats([{"recall_ms":i,"answer_ms":0} for i in range(1,21)])
        self.assertEqual(s["total_ms_p95"],19)

    def test_rejects_partial(self):
        self.dump(".report.json",{"status":"failed"})
        with self.assertRaisesRegex(ValueError,"completed"): score_run(self.prefix)
    def test_rejects_snapshot_tamper(self):
        self.write(".memories.jsonl",b"changed")
        with self.assertRaisesRegex(ValueError,"checksum"): score_run(self.prefix)
    def test_rejects_mismatched_budget(self):
        r=dict(self.base,queries=[]);r["context_chars_budget"]="different"
        self.dump(".hybrid.jsonl.report.json",r)
        with self.assertRaisesRegex(ValueError,"mismatched"): score_run(self.prefix)
    def graph_fixture(self):
        mode = "hybrid-graph-rerank"
        data = b"[]\n"
        self.write(".graph.json", data)
        graph = dict(self.base, queries=[{"question_id":q,"source_ids":["D1:1"],"recall_ms":1,"answer_ms":2} for q in ("q1","q2")], graph_sha256=hashlib.sha256(data).hexdigest(), graph_edges=0, graph_policy="bounded graph v1")
        self.dump("."+mode+".jsonl.report.json", graph)
        self.jsonl("."+mode+".jsonl", [{"question_id":q,"hypothesis":"beach"} for q in ("q1","q2")])
        traces = [json.loads(line) for line in Path(str(self.prefix)+".trace.jsonl").read_text().splitlines()]
        traces.extend({"retrieval":mode,"question_id":q,"stages":{"final":[{"source_ids":["D1:1"],"score":1}],"graph-expanded":[]}} for q in ("q1","q2"))
        self.jsonl(".trace.jsonl", traces)
        self.dump(".report.json", {"status":"completed","snapshot_sha256":self.base["snapshot_sha256"],"writes_confirmed":1,"memories_confirmed":1,"runs":{m:{} for m in MODES+(mode,)}})
    def test_v7_requires_structured_subgraph(self):
        self.graph_fixture()
        mode = "hybrid-graph-rerank"
        report = json.loads(Path(str(self.prefix)+"."+mode+".jsonl.report.json").read_text())
        report["graph_policy"] = "v7: structured subgraph"
        self.dump("."+mode+".jsonl.report.json", report)
        with self.assertRaisesRegex(ValueError, "subgraph required"):
            score_run(self.prefix)

    def test_subgraph_validates_authority_paths_and_budgets(self):
        import copy
        from score_threeway import validate_subgraph
        def encoded(value):
            return json.dumps(value, sort_keys=True, separators=(",", ":"))
        def node(name):
            return {"Ref":{"Partition":{"Scope":{"Tenant":"benchmark","Namespace":"locomo","OwnerType":"conversation","OwnerID":"c1"},"Layer":"locomo"},"ID":name},"Version":1,"Status":"active","Content":"original "+name}
        def ref(m):
            return {"Ref":m["Ref"],"Version":m["Version"]}
        a,b,c = [node(name) for name in ("a","b","c")]
        edges = [{"From":ref(b),"To":ref(a),"Type":"custom/association","Basis":"declared source","Strength":1}, {"From":ref(b),"To":ref(c),"Type":"related","Basis":"derived association","Strength":.5}]
        graph = {"Nodes":[a,b,c],"Edges":edges,"Paths":[{"Query":"Where?","Nodes":[ref(a),ref(b),ref(c)],"Edges":[0,1]}],"Traversals":[{"Query":"Where?","Partition":a["Ref"]["Partition"],"Seeds":[ref(a)],"Limits":{"Candidates":50,"Seeds":1,"NeighborCandidates":4,"Neighbors":4,"AddedNodes":2,"Hops":2},"ExpandedNodes":2,"ExaminedEdges":3,"AddedNodes":2,"Truncated":True,"StopReasons":["hops_limit"]}],"Truncated":True,"StopReasons":["hops_limit"]}
        trace = {"stages":{"final":[{"ref":c["Ref"],"version":1}]}}
        snapshots = {encoded(m["Ref"]):m for m in (a,b,c)}
        indexed = {encoded({"From":e["From"],"To":e["To"],"Relation":e["Type"],"Basis":e["Basis"],"Strength":e["Strength"]}) for e in edges}
        question = {"conversation_id":"c1","question":"Where?"}
        stats = validate_subgraph(graph,trace,snapshots,indexed,question)
        self.assertEqual(stats["nodes"],3)
        self.assertEqual(stats["graph_paths"],1)
        self.assertEqual(stats["max_path_hops"],2)
        for mode in ("body","edge","index","route","budget","foreign","state"):
            with self.subTest(mode=mode):
                bad = copy.deepcopy(graph)
                if mode == "body": bad["Nodes"][1]["Content"] = "fabricated"
                if mode == "edge": bad["Edges"][0]["Type"] = "fabricated"
                if mode == "index": bad["Paths"][0]["Edges"][0] = 99
                if mode == "route": bad["Paths"][0]["Nodes"][1] = ref(a)
                if mode == "budget": bad["Traversals"][0]["AddedNodes"] = 3
                if mode == "foreign": bad["Nodes"][1]["Ref"]["Partition"]["Scope"]["OwnerID"] = "foreign"
                if mode == "state": bad["Truncated"] = False
                with self.assertRaises(ValueError): validate_subgraph(bad,trace,snapshots,indexed,question)

    def test_optional_graph_is_scored(self):
        self.graph_fixture()
        r = score_run(self.prefix)
        self.assertEqual(r["summary"]["hybrid-graph-rerank"]["evidence_hits"], 2)
    def test_standalone_graph_needs_no_baseline_artifacts(self):
        from score_threeway import render
        self.graph_fixture()
        mode = "hybrid-graph-rerank"
        run = json.loads(Path(str(self.prefix)+".report.json").read_text())
        run["runs"] = {mode: {}}
        self.dump(".report.json", run)
        traces = [json.loads(line) for line in Path(str(self.prefix)+".trace.jsonl").read_text().splitlines()]
        self.jsonl(".trace.jsonl", [row for row in traces if row["retrieval"] == mode])
        for baseline in MODES:
            for suffix in (".jsonl", ".jsonl.report.json"):
                Path(str(self.prefix)+"."+baseline+suffix).unlink()
        r = score_run(self.prefix)
        self.assertEqual(set(r["summary"]), {mode})
        self.assertIn("图关联记忆运行", render(r, self.prefix))
    def test_rejects_graph_tamper(self):
        self.graph_fixture()
        self.write(".graph.json", b"[{}]\n")
        with self.assertRaisesRegex(ValueError,"graph artifact"): score_run(self.prefix)
    def test_rejects_incomplete_graph(self):
        self.graph_fixture()
        self.jsonl(".hybrid-graph-rerank.jsonl", [])
        with self.assertRaisesRegex(ValueError,"missing"): score_run(self.prefix)
    def test_rejects_missing_answers(self):
        self.jsonl(".hybrid-rerank.jsonl",[{"question_id":"q1","hypothesis":"beach"}])
        with self.assertRaisesRegex(ValueError,"missing"): score_run(self.prefix)

class ScoreV8ContextTest(unittest.TestCase):
    setUp = ScoreThreewayTest.setUp
    write = ScoreThreewayTest.write
    dump = ScoreThreewayTest.dump
    jsonl = ScoreThreewayTest.jsonl

    def v8_fixture(self):
        import copy
        mode = "hybrid-graph-rerank"
        partition = {"Scope":{"Tenant":"benchmark","Namespace":"locomo","OwnerType":"conversation","OwnerID":"c1"},"Layer":"locomo"}
        def node(name, source, text=None):
            return {"Ref":{"Partition":copy.deepcopy(partition),"ID":name},"Version":1,"Status":"active","Content":text or "original " + name,"Sources":[{"ID":source}]}
        def ref(node):
            return {"Ref":node["Ref"],"Version":node["Version"]}
        def candidate(node):
            return {"ref":node["Ref"],"version":1,"source_ids":[s["ID"] for s in node["Sources"]],"score":1.0}
        a, b, c = node("a", "D1:2"), node("b", "D1:1", '原文 <claim>&"quoted"\nline\u2028separator\u2029end'), node("c", "D1:3")
        noise = [node("n" + str(i), "N:" + str(i)) for i in range(10)]
        edges = [{"From":ref(b),"To":ref(a),"Type":"custom/association","Basis":"declared evidence","Strength":1}, {"From":ref(b),"To":ref(c),"Type":"related","Basis":"derived association","Strength":.5}]
        chain = {"Query":"Where?","Nodes":[ref(a),ref(b),ref(c)],"Edges":[0,1],"Score":6.5,"Scored":True}
        direct = [{"Query":"Where?","Nodes":[ref(n)],"Edges":[],"Rank":i + 2,"Score":1.0,"Scored":True} for i,n in enumerate(noise)]
        graph = {"Nodes":[a,b,c] + noise,"Edges":edges,"Paths":[chain] + direct,"Traversals":[{"Query":"Where?","Partition":partition,"Seeds":[ref(a)],"Limits":{"Candidates":100,"Seeds":12,"NeighborCandidates":24,"Neighbors":12,"AddedNodes":0,"Hops":6,"Nodes":160,"Edges":1024,"Frontier":12,"TimeBudgetMS":1500},"ExpandedNodes":20,"ExaminedEdges":100,"AddedNodes":0,"ScoredPaths":40,"ElapsedMS":14.5,"Truncated":True,"StopReasons":["frontier_limit"]}],"Truncated":True,"StopReasons":["frontier_limit"]}
        context_chain = copy.deepcopy(chain)
        context_chain["Edges"] = [1,0]
        context_graph = {"Nodes":noise + [b,a,c],"Edges":[edges[1],edges[0]],"Paths":copy.deepcopy(direct) + [context_chain],"Traversals":None,"Truncated":False,"StopReasons":None}
        text = self.context_text(context_graph)
        context = {"Graph":context_graph,"Text":text,"Chars":len(text),"Truncated":False,"StopReasons":None}
        trace = {"retrieval":mode,"question_id":"q1","subgraph":graph,"context":context,"answer_user":self.answer_user(text),"stages":{"retrieved":[candidate(c)] + [candidate(n) for n in noise],"final":[candidate(n) for n in context_graph["Nodes"]],"reranked":[candidate(c)] + [candidate(n) for n in noise]}}
        query = {"question_id":"q1","retrieved":len(context_graph["Nodes"]),"context_chars":len(text),"source_ids":[s["ID"] for n in context_graph["Nodes"] for s in n["Sources"]],"recall_ms":1,"answer_ms":2}
        records = [a,b,c] + noise
        self.jsonl(".memories.jsonl", records)
        digest = hashlib.sha256(Path(str(self.prefix) + ".memories.jsonl").read_bytes()).hexdigest()
        self.dump(".report.json", {"status":"completed","snapshot_sha256":digest,"writes_confirmed":len(records),"memories_confirmed":len(records),"runs":{mode:{}}})
        index = [{"From":e["From"],"To":e["To"],"Relation":e["Type"],"Basis":e["Basis"],"Strength":e["Strength"]} for e in edges]
        data = (json.dumps(index) + "\n").encode()
        self.write(".graph.json", data)
        report = dict(self.base, queries=[query], context_chars_budget=12000, selected_question_ids=["q1"],snapshot_sha256=digest,top_k=30,graph_sha256=hashlib.sha256(data).hexdigest(),graph_edges=len(index),graph_policy="v8: ranked bounded chains in actual context")
        question = {"question_id":"q1","conversation_id":"c1","question":"Where?","answer":"beach","category":1,"evidence":["D1:1"]}
        self.jsonl(".questions.jsonl", [question])
        self.jsonl("."+mode+".jsonl", [{"question_id":"q1","hypothesis":"beach"}])
        self.persist_v8(trace, report)
        return trace, report, records, index, question

    def persist_v8(self, trace, report):
        self.jsonl(".trace.jsonl", [trace])
        self.dump(".hybrid-graph-rerank.jsonl.report.json", report)

    @staticmethod
    def answer_user(text):
        return "Memories (JSON; relations are associations, not independent factual claims):\n" + text + "\nQuestion: Where?"

    @staticmethod
    def context_text(graph):
        def key(node):
            return json.dumps([node["Ref"],node["Version"]],sort_keys=True)
        nodes = graph.get("Nodes") or []
        labels = {key(n):i + 1 for i,n in enumerate(nodes)}
        value = {"memories":[{"id":i + 1,"text":n["Content"]} for i,n in enumerate(nodes)]}
        if graph.get("Edges"):
            value["relations"] = [{"from":labels[key(e["From"])],"to":labels[key(e["To"])],"type":e["Type"],"basis":e["Basis"]} for e in graph["Edges"]]
        routes = [[labels[key(n)] for n in p["Nodes"]] for p in graph.get("Paths") or [] if p.get("Edges")]
        if routes:
            value["paths"] = routes
        return json.dumps(value,ensure_ascii=False,separators=(",",":")).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")

    def test_v8_counts_actual_bridge_at11_not_retrieved_leaf(self):
        from score_threeway import render
        trace, _, _, _, _ = self.v8_fixture()
        report = score_run(self.prefix)
        mode = "hybrid-graph-rerank"
        summary = report["summary"][mode]
        self.assertEqual(summary["evidence_hits"],1)
        self.assertEqual(summary["evidence_hits_at_10"],0)
        self.assertEqual(summary["evidence_recall_at_k"],1)
        self.assertEqual(summary["evidence_recall_at_10"],0)
        self.assertEqual(summary["stage_evidence_hits"]["retrieved"],0)
        self.assertEqual(summary["stage_evidence_hits"]["final"],1)
        self.assertEqual(report["questions"][0][mode]["context"]["graph_paths"],1)
        self.assertEqual(len(json.loads(trace["context"]["Text"])["paths"]),1)
        self.assertIn("\\u003cclaim\\u003e\\u0026",trace["context"]["Text"])
        self.assertIn("\\u2028",trace["context"]["Text"])
        self.assertNotIn("graph-expanded",summary["stage_evidence_hits"])
        self.assertIn("实际回答上下文",render(report,self.prefix))

    def test_v8_rejects_context_tampering_and_budget_bypasses(self):
        import copy
        original, original_report, _, _, _ = self.v8_fixture()
        for kind in ("missing_context","missing_answer","truncated_body","forged_snapshot","foreign_snapshot","forged_sources","wrong_chars","report_chars","character_budget","node_budget","final_order","edge_type","path_score","path_route","answer_user","report_count","report_source_order","duplicate_final"):
            with self.subTest(kind=kind):
                trace, report = copy.deepcopy(original), copy.deepcopy(original_report)
                context, query = trace["context"], report["queries"][0]
                if kind == "missing_context": del trace["context"]
                elif kind == "missing_answer": del trace["answer_user"]
                elif kind == "truncated_body":
                    value = json.loads(context["Text"])
                    value["memories"][10]["text"] = value["memories"][10]["text"][:4]
                    context["Text"] = json.dumps(value,ensure_ascii=False,separators=(",",":"))
                    context["Chars"] = query["context_chars"] = len(context["Text"])
                    trace["answer_user"] = self.answer_user(context["Text"])
                elif kind == "forged_snapshot": context["Graph"]["Nodes"][10]["Content"] = "fabricated bridge"
                elif kind == "foreign_snapshot": context["Graph"]["Nodes"][10]["Ref"]["Partition"]["Scope"]["OwnerID"] = "foreign"
                elif kind == "forged_sources":
                    trace["stages"]["final"][0]["source_ids"] = ["D1:1"]
                    query["source_ids"] = list(dict.fromkeys(s for c in trace["stages"]["final"] for s in c["source_ids"]))
                elif kind == "wrong_chars": context["Chars"] -= 1
                elif kind == "report_chars": query["context_chars"] -= 1
                elif kind == "character_budget": report["context_chars_budget"] = context["Chars"] - 1
                elif kind == "node_budget": report["top_k"] = len(trace["stages"]["final"]) - 1
                elif kind == "final_order": trace["stages"]["final"].reverse()
                elif kind == "edge_type": context["Graph"]["Edges"][0]["Type"] = "fabricated"
                elif kind == "path_score": context["Graph"]["Paths"][-1]["Score"] = 900
                elif kind == "path_route": context["Graph"]["Paths"][-1]["Nodes"][1] = copy.deepcopy(context["Graph"]["Paths"][-1]["Nodes"][0])
                elif kind == "answer_user": trace["answer_user"] += " additional answer hint"
                elif kind == "report_count": query["retrieved"] -= 1
                elif kind == "report_source_order": query["source_ids"].reverse()
                elif kind == "duplicate_final": trace["stages"]["final"].append(copy.deepcopy(trace["stages"]["final"][0]))
                self.persist_v8(trace,report)
                with self.assertRaises(ValueError): score_run(self.prefix)

    def test_v8_rejects_impossible_traversal_work_and_nonfinite_scores(self):
        import copy
        original, report, _, _, _ = self.v8_fixture()
        for kind in ("added","expanded","edges","scored","elapsed","path_score","rank","stops"):
            with self.subTest(kind=kind):
                trace = copy.deepcopy(original)
                state = trace["subgraph"]["Traversals"][0]
                if kind == "added": state["AddedNodes"] = 1
                elif kind == "expanded": state["ExpandedNodes"] = 73
                elif kind == "edges": state["ExaminedEdges"] = 1025
                elif kind == "scored": state["ScoredPaths"] = -1
                elif kind == "elapsed": state["ElapsedMS"] = float("inf")
                elif kind == "path_score": trace["subgraph"]["Paths"][0]["Score"] = float("nan")
                elif kind == "rank": trace["subgraph"]["Paths"][1]["Rank"] = 99
                elif kind == "stops": state["StopReasons"] = []
                self.persist_v8(trace,report)
                with self.assertRaises(ValueError): score_run(self.prefix)

    def test_v8_rejects_real_but_unselected_explanation_as_context_bridge(self):
        import copy
        from score_threeway import validate_context
        trace, report, records, index, question = self.v8_fixture()
        unused = copy.deepcopy(records[0])
        unused["Ref"]["ID"] = "unused-explanation"
        unused["Sources"] = [{"ID":"D1:999"}]
        unused["Content"] = "authoritative but unselected evidence"
        trace["subgraph"]["Nodes"].append(unused)
        trace["context"]["Graph"]["Nodes"].append(unused)
        snapshots = {json.dumps(n["Ref"],sort_keys=True,separators=(",",":")):n for n in records + [unused]}
        indexed = {json.dumps(e,sort_keys=True,separators=(",",":")) for e in index}
        with self.assertRaisesRegex(ValueError,"bridge has no selected"):
            validate_context(trace,report,report["queries"][0],snapshots,indexed,question)

    def test_v8_accepts_empty_actual_context_only_when_empty(self):
        trace, report, _, _, _ = self.v8_fixture()
        empty = {"Nodes":None,"Edges":None,"Paths":None,"Traversals":None,"Truncated":False,"StopReasons":None}
        trace["subgraph"] = empty
        trace["stages"]["retrieved"] = trace["stages"]["final"] = []
        trace["context"] = {"Text":"{}","Graph":empty,"Chars":2,"Truncated":False,"StopReasons":None}
        trace["answer_user"] = self.answer_user("{}")
        report["queries"][0].update(retrieved=0,source_ids=[],context_chars=2)
        self.persist_v8(trace,report)
        self.assertEqual(score_run(self.prefix)["summary"]["hybrid-graph-rerank"]["evidence_hits"],0)
        trace, report, _, _, _ = self.v8_fixture()
        trace["context"]["Text"] = "{}"
        trace["context"]["Chars"] = report["queries"][0]["context_chars"] = 2
        trace["answer_user"] = self.answer_user("{}")
        self.persist_v8(trace,report)
        with self.assertRaises(ValueError): score_run(self.prefix)


if __name__=="__main__": unittest.main()
