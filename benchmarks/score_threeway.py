#!/usr/bin/env python3
"""Score completed retrieval comparisons or a standalone graph run; no model calls."""
import argparse
import hashlib
import json
from math import ceil, isfinite
from statistics import mean, median
from pathlib import Path
from compare import read_jsonl, predictions_by_id, score

MODES = ("semantic", "hybrid", "hybrid-rerank")
SHARED = ("corpus_sha256", "questions_sha256", "snapshot_sha256", "model_digests", "chat_model", "embedding_model", "space_id", "dimensions", "top_k", "context_chars_budget", "answer_system", "selected_question_ids", "conversation_ids")


def latency_stats(queries):
    totals = sorted(q["recall_ms"] + q["answer_ms"] for q in queries)
    return {"recall_ms_mean": mean(q["recall_ms"] for q in queries), "answer_ms_mean": mean(q["answer_ms"] for q in queries), "total_ms_mean": mean(totals), "total_ms_median": median(totals), "total_ms_p95": totals[ceil(.95 * len(totals)) - 1], "total_ms_max": totals[-1], "p95_method": "nearest-rank"}


def _encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _version(value):
    if not isinstance(value, dict) or type(value.get("Version")) is not int or value["Version"] <= 0 or not isinstance(value.get("Ref"), dict):
        raise ValueError("invalid versioned subgraph reference")
    return _encoded([value["Ref"], value["Version"]])


def _finite(value):
    return type(value) in (int, float) and isfinite(value)


def _stop_state(value):
    reasons = value.get("StopReasons") or []
    if not isinstance(reasons, list) or any(not isinstance(r, str) or not r for r in reasons) or len(set(reasons)) != len(reasons) or type(value.get("Truncated")) is not bool or value["Truncated"] != bool(reasons):
        raise ValueError("subgraph stop state inconsistent")
    return reasons


def _graph_nodes(graph, snapshots, question):
    if not isinstance(graph, dict):
        raise ValueError("structured subgraph required")
    nodes = graph.get("Nodes") or []
    if not isinstance(nodes, list):
        raise ValueError("subgraph nodes must be a list")
    partition = {"Scope": {"Tenant": "benchmark", "Namespace": "locomo", "OwnerType": "conversation", "OwnerID": question["conversation_id"]}, "Layer": "locomo"}
    known = {}
    for node in nodes:
        key = _version(node)
        if key in known or node["Ref"].get("Partition") != partition or snapshots.get(_encoded(node["Ref"])) != node or node.get("Status") != "active":
            raise ValueError("non-authoritative or foreign subgraph node")
        known[key] = node
    return known, partition


def _graph_edges(graph, known, indexed_edges):
    edges = graph.get("Edges") or []
    if not isinstance(edges, list):
        raise ValueError("subgraph edges must be a list")
    for edge in edges:
        if not isinstance(edge, dict) or set(edge) != {"From", "To", "Type", "Basis", "Strength"}:
            raise ValueError("invalid subgraph edge")
        original = {"From": edge["From"], "To": edge["To"], "Relation": edge["Type"], "Basis": edge["Basis"], "Strength": edge["Strength"]}
        if _version(edge["From"]) not in known or _version(edge["To"]) not in known or edge["From"]["Ref"] == edge["To"]["Ref"] or not _finite(edge["Strength"]) or not 0 < edge["Strength"] <= 1 or _encoded(original) not in indexed_edges:
            raise ValueError("dangling or non-indexed subgraph edge")
    return edges


def _path_key(path, edges, known):
    if not isinstance(path, dict):
        raise ValueError("invalid subgraph discovery path")
    route, steps = path.get("Nodes") or [], path.get("Edges") or []
    if not isinstance(route, list) or not isinstance(steps, list) or not route or len(steps) != len(route) - 1 or any(_version(v) not in known for v in route):
        raise ValueError("invalid subgraph discovery path")
    if type(path.get("Rank", 0)) is not int or path.get("Rank", 0) < 0 or type(path.get("Scored", False)) is not bool or not _finite(path.get("Score", 0)):
        raise ValueError("invalid subgraph path ranking metadata")
    relations = []
    for i, index in enumerate(steps):
        if type(index) is not int or not 0 <= index < len(edges):
            raise ValueError("subgraph path edge index invalid")
        edge = edges[index]
        if {_version(edge["From"]), _version(edge["To"])} != {_version(route[i]), _version(route[i + 1])}:
            raise ValueError("subgraph path is not contiguous")
        relations.append(edge)
    return _encoded({"Query":path.get("Query"), "Nodes":route, "Relations":relations, "Rank":path.get("Rank", 0), "Score":path.get("Score", 0), "Scored":path.get("Scored", False)})


def validate_subgraph(graph, trace, snapshots, indexed_edges, question, v8=False):
    """Validate returned snapshots and indexed routes, independently of gold."""
    known, partition = _graph_nodes(graph, snapshots, question)
    nodes = graph.get("Nodes") or []
    edges = _graph_edges(graph, known, indexed_edges)
    paths = graph.get("Paths") or []
    if not isinstance(paths, list):
        raise ValueError("subgraph paths must be a list")
    stage = "retrieved" if v8 else "final"
    if stage not in trace["stages"]:
        raise ValueError("structured retrieved stage required")
    final = {_encoded([c["ref"], c["version"]]) for c in trace["stages"][stage]}
    if not final <= known.keys():
        raise ValueError("final candidate missing from subgraph")
    queries = {question["question"], *(trace.get("executed_queries") or [])}
    traversals = graph.get("Traversals") or []
    roots = {}
    for traversal in traversals:
        limits = traversal["Limits"]
        seeds = traversal.get("Seeds") or []
        if traversal["Query"] not in queries or traversal["Partition"] != partition or any(_version(s) not in known for s in seeds):
            raise ValueError("invalid subgraph traversal origin")
        if any(k not in limits for k in ("Candidates", "Seeds", "NeighborCandidates", "Neighbors", "AddedNodes", "Hops")) or any(type(value) is not int or value < (0 if v8 and name == "AddedNodes" else 1) for name, value in limits.items()):
            raise ValueError("subgraph traversal exceeded budget")
        counts = [traversal[k] for k in ("AddedNodes", "ExpandedNodes", "ExaminedEdges")]
        if any(type(value) is not int or value < 0 for value in counts):
            raise ValueError("subgraph traversal work count invalid")
        expanded_limit = len(seeds) + traversal["AddedNodes"]
        if v8 and "Nodes" in limits:
            expanded_limit = limits["Nodes"]
            if len(seeds) > limits["Nodes"] or limits["AddedNodes"] > limits["Nodes"]:
                raise ValueError("subgraph traversal exceeded node budget")
            if "Frontier" in limits:
                expanded_limit = min(expanded_limit, limits["Seeds"] + (limits["Hops"] - 1) * limits["Frontier"])
        if len(seeds) > limits["Seeds"] or not traversal["AddedNodes"] <= limits["AddedNodes"] or traversal["ExpandedNodes"] > expanded_limit or traversal["ExaminedEdges"] > traversal["ExpandedNodes"] * limits["NeighborCandidates"] or (v8 and "Edges" in limits and traversal["ExaminedEdges"] > limits["Edges"]):
            raise ValueError("subgraph traversal exceeded budget")
        if v8:
            if type(traversal.get("ScoredPaths", 0)) is not int or traversal.get("ScoredPaths", 0) < 0 or not _finite(traversal.get("ElapsedMS", 0)) or traversal.get("ElapsedMS", 0) < 0:
                raise ValueError("invalid subgraph scoring work")
        for seed in seeds:
            key = (traversal["Query"], _version(seed))
            roots[key] = max(roots.get(key, 0), limits["Hops"])
        _stop_state(traversal)
    if v8 and traversals and all("Nodes" in t["Limits"] for t in traversals) and len(nodes) > sum(t["Limits"]["Nodes"] for t in traversals):
        raise ValueError("returned subgraph exceeded node budget")
    for path in paths:
        _path_key(path, edges, known)
        route, steps = path["Nodes"], path.get("Edges") or []
        if _version(route[-1]) not in final or path.get("Query") not in queries:
            raise ValueError("invalid subgraph discovery path")
        if steps and len(steps) > roots.get((path["Query"], _version(route[0])), -1):
            raise ValueError("subgraph path has no traversal seed or exceeds hop budget")
        if v8 and not steps and path.get("Rank", 0):
            query_index = (trace.get("executed_queries") or []).index(path["Query"]) + 1 if path["Query"] != question["question"] else None
            stage_name = "reranked" if query_index is None else f"query-{query_index}-reranked"
            source = trace["stages"].get(stage_name) or []
            position = path["Rank"] - 1
            if position >= len(source) or _encoded([source[position]["ref"], source[position]["version"]]) != _version(route[0]):
                raise ValueError("direct subgraph path rank differs from query retrieval")
    reasons = _stop_state(graph)
    stats = {"nodes":len(nodes), "edges":len(edges), "paths":len(paths), "graph_paths":sum(bool(p.get("Edges")) for p in paths), "max_path_hops":max((len(p.get("Edges") or []) for p in paths), default=0), "truncated":graph["Truncated"], "stop_reasons":reasons}
    if v8:
        stats.update(expanded_nodes=sum(t["ExpandedNodes"] for t in traversals), examined_edges=sum(t["ExaminedEdges"] for t in traversals), added_nodes=sum(t["AddedNodes"] for t in traversals), scored_paths=sum(t.get("ScoredPaths", 0) for t in traversals), traversal_ms=sum(t.get("ElapsedMS", 0) for t in traversals))
    return stats


def validate_context(trace, report, query_report, snapshots, indexed_edges, question):
    """Bind actual model input to complete source records and returned paths."""
    context = trace.get("context")
    if not isinstance(context, dict) or "answer_user" not in trace:
        raise ValueError("v8 context and answer_user required")
    text = context.get("Text")
    if not isinstance(text, str) or type(context.get("Chars")) is not int or context["Chars"] != len(text) or not 0 < context["Chars"] <= report["context_chars_budget"]:
        raise ValueError("actual context character budget or length mismatch")
    reasons = _stop_state(context)
    graph = context.get("Graph")
    known, _ = _graph_nodes(graph, snapshots, question)
    nodes, paths = graph.get("Nodes") or [], graph.get("Paths") or []
    edges = _graph_edges(graph, known, indexed_edges)
    if graph.get("Traversals") or not isinstance(paths, list):
        raise ValueError("context must contain selected evidence units only")
    original = trace["subgraph"]
    original_known, _ = _graph_nodes(original, snapshots, question)
    original_edges = original.get("Edges") or []
    if not known.keys() <= original_known.keys() or not {_encoded(e) for e in edges} <= {_encoded(e) for e in original_edges}:
        raise ValueError("context nodes or edges not returned by retrieval")
    original_paths = {_path_key(p, original_edges, original_known) for p in (original.get("Paths") or [])}
    _stop_state(graph)
    used_edges, supported_nodes = set(), set()
    for path in paths:
        if _path_key(path, edges, known) not in original_paths:
            raise ValueError("context path not returned by retrieval")
        used_edges.update(path.get("Edges") or [])
        supported_nodes.update(_version(v) for v in path["Nodes"])
    retrieved = {_encoded([item["ref"], item["version"]]) for item in trace["stages"]["retrieved"]}
    if not known.keys() <= retrieved | supported_nodes:
        raise ValueError("context bridge has no selected evidence path")
    if used_edges != set(range(len(edges))):
        raise ValueError("context edge has no selected evidence path")
    final = trace["stages"]["final"]
    if [_encoded([item["ref"], item["version"]]) for item in final] != [_version(node) for node in nodes]:
        raise ValueError("actual final stage differs from context node order")
    labels = {_version(node):i + 1 for i, node in enumerate(nodes)}
    expected = {"memories":[{"id":i + 1, "text":node["Content"]} for i, node in enumerate(nodes)]}
    if edges:
        expected["relations"] = [{"from":labels[_version(e["From"])], "to":labels[_version(e["To"])], "type":e["Type"], "basis":e["Basis"]} for e in edges]
    routed = [[labels[_version(v)] for v in p["Nodes"]] for p in paths if p.get("Edges")]
    if routed:
        expected["paths"] = routed
    rendered = json.dumps(expected, ensure_ascii=False, separators=(",", ":"))
    for character, escaped in (("<", "\\u003c"), (">", "\\u003e"), ("&", "\\u0026"), ("\u2028", "\\u2028"), ("\u2029", "\\u2029")):
        rendered = rendered.replace(character, escaped)
    if text != rendered and not (text == "{}" and not nodes and not edges and not paths):
        raise ValueError("context text differs from complete authoritative evidence")
    expected_user = "Memories (JSON; relations are associations, not independent factual claims):\n" + text + "\nQuestion: " + question["question"]
    if trace["answer_user"] != expected_user:
        raise ValueError("actual answer user message differs from context")
    if query_report.get("retrieved") != len(nodes) or query_report.get("context_chars") != context["Chars"]:
        raise ValueError("context report count or character length mismatch")
    sources = list(dict.fromkeys(source for node in nodes for source in [s["ID"] for s in node.get("Sources") or [] if s.get("ID")]))
    if query_report["source_ids"] != sources:
        raise ValueError("actual context report source order mismatch")
    return {"nodes":len(nodes), "edges":len(edges), "paths":len(paths), "graph_paths":len(routed), "chars":context["Chars"], "truncated":context["Truncated"], "stop_reasons":reasons}


def validate_v8_stages(trace, snapshots, question, top_k):
    stages = trace["stages"]
    if "retrieved" not in stages or "final" not in stages or any(not isinstance(rows, list) for rows in stages.values()):
        raise ValueError("v8 retrieved and final stages required")
    partition = {"Scope": {"Tenant": "benchmark", "Namespace": "locomo", "OwnerType": "conversation", "OwnerID": question["conversation_id"]}, "Layer":"locomo"}
    for stage, rows in stages.items():
        if stage in ("retrieved", "final") and len(rows) > top_k:
            raise ValueError("v8 stage exceeds top-k")
        for item in rows:
            if not isinstance(item, dict) or type(item.get("version")) is not int or item["version"] <= 0 or not isinstance(item.get("ref"), dict):
                raise ValueError("invalid v8 stage candidate")
            node = snapshots.get(_encoded(item["ref"]))
            if node is None or node["Ref"]["Partition"] != partition or node["Version"] != item["version"] or node["Status"] != "active" or item.get("source_ids") != [source["ID"] for source in node.get("Sources") or [] if source.get("ID")] or not _finite(item.get("score")):
                raise ValueError("non-authoritative v8 stage candidate or sources")
        if stage in ("retrieved", "final") and len({_encoded([i["ref"], i["version"]]) for i in rows}) != len(rows):
            raise ValueError("duplicate v8 final or retrieved candidate")



def score_run(prefix):
    def path(suffix):
        return Path(str(prefix) + suffix)
    run = json.loads(path(".report.json").read_text())
    if run.get("status") != "completed":
        raise ValueError("comparison must be completed; partial runs are not scored")
    snapshots = path(".memories.jsonl").read_bytes()
    actual_sha = hashlib.sha256(snapshots).hexdigest()
    if run["snapshot_sha256"] != actual_sha:
        raise ValueError("snapshot checksum mismatch")
    questions = read_jsonl(path(".questions.jsonl"))
    ids = [q["question_id"] for q in questions]
    if not ids or len(set(ids)) != len(ids) or any(q["category"] == 5 for q in questions):
        raise ValueError("unique non-adversarial question set required")
    declared = set(run.get("runs", MODES))
    graph_mode = "hybrid-graph-rerank"
    if declared not in (set(MODES), set(MODES) | {graph_mode}, {graph_mode}):
        raise ValueError("unsupported run modes")
    modes = tuple(m for m in MODES + (graph_mode,) if m in declared)
    reports = {m: json.loads(path("." + m + ".jsonl.report.json").read_text()) for m in modes}
    if "hybrid-graph-rerank" in reports:
        graph = reports["hybrid-graph-rerank"]
        graph_data = path(".graph.json").read_bytes()
        if hashlib.sha256(graph_data).hexdigest() != graph.get("graph_sha256") or len(json.loads(graph_data)) != graph.get("graph_edges") or not graph.get("graph_policy"):
            raise ValueError("graph artifact checksum or policy mismatch")
        if "hybrid-rerank" in reports and any(graph.get(k) != reports["hybrid-rerank"].get(k) for k in ("reranker", "rerank_model", "rerank_health", "fallback_reason")):
            raise ValueError("graph reranker differs from baseline")
    base = reports[modes[0]]
    reranked_report = reports.get("hybrid-rerank", reports.get(graph_mode, {}))
    if base["selected_question_ids"] != ids or base["snapshot_sha256"] != actual_sha or type(base["top_k"]) is not int or base["top_k"] <= 0:
        raise ValueError("question order, snapshot or top-k mismatch")
    outputs, queries = {}, {}
    traces, subgraphs, contexts, trace_rows = {}, {}, {}, {}
    snapshot_records = {json.dumps(m["Ref"], sort_keys=True, separators=(",", ":")): m for m in read_jsonl(path(".memories.jsonl")) if "Ref" in m}
    indexed_edges = {json.dumps(e, sort_keys=True, separators=(",", ":")) for e in json.loads(path(".graph.json").read_text())} if graph_mode in modes else set()
    for row in read_jsonl(path(".trace.jsonl")):
        key = (row["retrieval"], row["question_id"])
        if key in traces:
            raise ValueError("duplicate trace")
        traces[key] = row["stages"]
        trace_rows[key] = row
    for mode, report in reports.items():
        if report["status"] != "completed" or any(report[k] != base[k] for k in SHARED):
            raise ValueError("incomplete or mismatched comparison: " + mode)
        outputs[mode] = predictions_by_id(read_jsonl(path("." + mode + ".jsonl")), set(ids))
        queries[mode] = {q["question_id"]: q for q in report["queries"]}
        if set(outputs[mode]) != set(ids) or set(queries[mode]) != set(ids) or len(report["queries"]) != len(ids):
            raise ValueError("missing or duplicate results: " + mode)
    rows = []
    for q in questions:
        qid = q["question_id"]
        evidence = set(q["evidence"])
        if not evidence:
            raise ValueError("reference evidence required")
        row = {**q}
        for mode in modes:
            stages = traces[(mode, qid)]
            final = stages["final"]
            source_ids = [s for candidate in final for s in candidate["source_ids"]]
            if len(final) > base["top_k"] or set(source_ids) != set(queries[mode][qid]["source_ids"]):
                raise ValueError("final trace and report differ")
            v8 = mode == graph_mode and reports[mode]["graph_policy"].startswith("v8:")
            if v8:
                validate_v8_stages(trace_rows[(mode, qid)], snapshot_records, q, base["top_k"])
            if mode == graph_mode and reports[mode]["graph_policy"].startswith(("v7:", "v8:")):
                subgraphs[(mode, qid)] = validate_subgraph(trace_rows[(mode, qid)].get("subgraph"), trace_rows[(mode, qid)], snapshot_records, indexed_edges, q, v8=v8)
            if v8:
                contexts[(mode, qid)] = validate_context(trace_rows[(mode, qid)], reports[mode], queries[mode][qid], snapshot_records, indexed_edges, q)
            stage_hits = {}
            for name, candidates in stages.items():
                stage_sources = {s for c in candidates for s in c["source_ids"]}
                stage_hits[name] = {"candidates": len(candidates), "evidence_hits": sorted(evidence & stage_sources)}
            hypothesis = outputs[mode][qid]
            hits = sorted(evidence & set(source_ids))
            row[mode] = {**score(hypothesis, q["answer"]), "hypothesis": hypothesis, "source_ids": source_ids, "evidence_hits": hits, "stage_hits": stage_hits}
            if (mode, qid) in subgraphs:
                row[mode]["subgraph"] = subgraphs[(mode, qid)]
            if (mode, qid) in contexts:
                row[mode]["context"] = contexts[(mode, qid)]
        rows.append(row)
    denominator = sum(len(set(q["evidence"])) for q in questions)
    summary = {}
    for mode in modes:
        hits = sum(len(r[mode]["evidence_hits"]) for r in rows)
        hits10 = sum(len(set(r["evidence"]) & {source for c in traces[(mode, r["question_id"])]["final"][:10] for source in c["source_ids"]}) for r in rows)
        summary[mode] = {"questions": len(rows), "token_f1": sum(r[mode]["token_f1"] for r in rows)/len(rows), "em": sum(r[mode]["em"] for r in rows)/len(rows), "evidence_hits": hits, "evidence_total": denominator, "top_k": base["top_k"], "evidence_recall_at_k": hits/denominator, "evidence_hits_at_10": hits10, "evidence_recall_at_10": hits10/denominator, "latency": latency_stats(reports[mode]["queries"]), "all_evidence_questions": sum(set(r[mode]["evidence_hits"]) == set(r["evidence"]) for r in rows), "recall_ms": sum(q["recall_ms"] for q in reports[mode]["queries"]), "answer_ms": sum(q["answer_ms"] for q in reports[mode]["queries"]), "stage_evidence_hits": {name: sum(len(r[mode]["stage_hits"].get(name, {}).get("evidence_hits", [])) for r in rows) for name in dict.fromkeys(name for r in rows for name in r[mode]["stage_hits"])}}
    evidence_basis = "v8 graph uses actual complete answer-context nodes, including bridges; other modes use candidates before rendering" if contexts else "before rendering"
    return {"metric": "generic-normalized-em-token-f1", "official_judge": False, "evidence_metric": f"sum per-question distinct gold turn IDs intersecting final top-{base['top_k']} source IDs / sum per-question distinct gold turn IDs; {evidence_basis}; strict top-10 is also reported", "shared": {k: base[k] for k in SHARED}, "writes_confirmed": run["writes_confirmed"], "memories_confirmed": run["memories_confirmed"], "graph": {k: reports.get("hybrid-graph-rerank", {}).get(k) for k in ("graph_policy", "graph_sha256", "graph_edges", "graph_build_ms")}, "reranker": {k: reranked_report.get(k) for k in ("reranker", "rerank_model", "fallback_reason", "rerank_health")}, "summary": summary, "questions": rows}


def render(report, prefix):
    labels = {"semantic": "纯向量", "hybrid": "混合（Porter＋停用词＋RRF）", "hybrid-rerank": "混合＋rerank", "hybrid-graph-rerank": "混合＋图关联＋rerank"}
    graph_enabled = "hybrid-graph-rerank" in report["summary"]
    actual_context = str(report["graph"].get("graph_policy", "")).startswith("v8:")
    standalone = len(report["summary"]) == 1
    group_name = "单组" if standalone else ("四组" if graph_enabled else "三组")
    title = "# LoCoMo 图关联记忆运行" if standalone else f"# LoCoMo 同快照{group_name}检索比较"
    count = len(report["questions"])
    total_evidence = next(iter(report["summary"].values()))["evidence_total"]
    shared = report["shared"]
    lines = [title, "", f"一次写入 {report['writes_confirmed']} 条原文，确认 {report['memories_confirmed']} 条记忆；同一正文／向量快照，共 {count} 道题。{group_name}最终 Top {shared['top_k']}、上下文 {shared['context_chars_budget']} Unicode 字符，回答模型 {shared['chat_model']}，向量模型 {shared['embedding_model']}。该实验隔离检索策略，不代表四层系统端到端质量。", "", f"| 配置 | Token F1 | EM | 最终证据@{shared['top_k']} | 严格证据@10 | 全证据命中题数 |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    fusion_note = "图版本保留两路候选并集（最多 100），再进行按问题选择的图扩展和统一重排；完整候选集的最终选择策略见下方 graph_policy。" if graph_enabled and str(report["graph"].get("graph_policy", "")).startswith(("v2:","v3:", "v4:", "v5:", "v6:", "v7:", "v8:")) else "融合保留 50 后重排，再取 10。"
    if actual_context:
        lines.insert(3, "v8 的证据命中按实际回答上下文计算，包含完整装入预算的中间节点；未送入回答的解释子图节点不算命中。严格 @10 按上下文节点顺序计算。")
        fusion_note = "原问题和缺失事实补查先分别重排，再从关键命中继续有界多跳，按完整证据链评分和组装实际回答上下文；节点、边、深度和时间预算见 graph_policy。"
    for mode, s in report["summary"].items():
        lines.append(f"| {labels[mode]} | {s['token_f1']:.2%} | {s['em']:.2%} | {s['evidence_hits']}/{s['evidence_total']} = {s['evidence_recall_at_k']:.2%} | {s['evidence_hits_at_10']}/{s['evidence_total']} = {s['evidence_recall_at_10']:.2%} | {s['all_evidence_questions']}/{count} |")
    lines += ["", "## 查询耗时", "", "检索耗时包含查询规划及补查；单题总耗时为检索加回答生成，不含一次性的原文写入和构图。P95 使用 nearest-rank。", "", "| 配置 | 平均检索 | 平均生成 | 总耗时均值 | P50 | P95 | 最长 |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for mode, s in report["summary"].items():
        t = s["latency"]
        lines.append(f"| {labels[mode]} | {t['recall_ms_mean']/1000:.3f}s | {t['answer_ms_mean']/1000:.3f}s | {t['total_ms_mean']/1000:.3f}s | {t['total_ms_median']/1000:.3f}s | {t['total_ms_p95']/1000:.3f}s | {t['total_ms_max']/1000:.3f}s |")

    lines += ["", f"混合默认每路候选 50，RRF 常数 60、等权。{fusion_note}最终取 {shared['top_k']}。BM25 默认英语 Porter 词干化并过滤停用词。", "", "实际重排配置：", "", "```json", json.dumps(report["reranker"], ensure_ascii=False, indent=2), "```", "", "实际使用的重排实现和回退原因以上述记录为准。crossencoder 路径对 query-document 对进行本地联合编码打分，模型版本、设备与截断长度见 health；LLM 路径采用固定相关性量表、8 篇一批，批间同分保持融合顺序，两种路径分别记录。", "", "## 阶段证据命中", "", f"下列分母均为同一批 {total_evidence} 个‘题目－证据’关系；候选池大于 10，不能把候选池召回误称为 Recall@10。", "", "```json", json.dumps({m:s["stage_evidence_hits"] for m,s in report["summary"].items()}, indent=2), "```", "", "## 图关联策略" if standalone else "## 证据变化", ""]
    if graph_enabled:
        lines += ["", "图关联配置（关键命中和补查后进行有界多跳；完整证据链参与回答；构图只读取语料）：" if actual_context else "图关联配置（基础候选全部保留，图扩展后统一重排；构图只读取语料）：", "", "```json", json.dumps(report["graph"], ensure_ascii=False, indent=2), "```", ""]
    graph_context_note = "实际选入上下文的起点、中间节点和关系用于回答；证据命中只统计 context.Graph.Nodes，不统计整个解释子图。" if actual_context else "额外的起点和中间节点用于解释，未加入回答上下文证据命中。"
    returned_graphs = [(r["question_id"], r.get("hybrid-graph-rerank", {}).get("subgraph")) for r in report["questions"]]
    if returned_graphs and all(s is not None for _, s in returned_graphs):
        stats = [s for _, s in returned_graphs]
        lines += ["", "## 返回的查询子图", "", f"共 {len(stats)} 份已校验子图，逐题累计 {sum(s['nodes'] for s in stats)} 个原文节点、{sum(s['edges'] for s in stats)} 条关系边、{sum(s['paths'] for s in stats)} 条发现路径，其中 {sum(s['graph_paths'] for s in stats)} 条经过真实图边。其余为直接检索路径；同一结果可以有多个查询来源。", "", f"{sum(s['truncated'] for s in stats)}/{len(stats)} 题触及扩展边界。下表‘图路径’只统计经过关系边的路径，不能把该子图当作完整连通分量。{graph_context_note}", "", "| 题目 | 原文节点 | 关系边 | 图路径 | 停止原因 |", "| --- | ---: | ---: | ---: | --- |"]
        for qid, s in returned_graphs:
            lines.append(f"| {qid} | {s['nodes']} | {s['edges']} | {s['graph_paths']} | {', '.join(s['stop_reasons'])} |")
        lines += [""]
    for r in report["questions"]:
        if standalone:
            break
        before = set(r["semantic"]["evidence_hits"])
        hybrid = set(r["hybrid"]["evidence_hits"])
        after = set(r["hybrid-rerank"]["evidence_hits"])
        if before != hybrid or hybrid != after:
            lines.append(f"- {r['question_id']} — {r['question']}：向量 {sorted(before)}；混合 {sorted(hybrid)}；重排 {sorted(after)}。")
    lines += ["", "## 复现与限制", "", f"- 共同记忆快照 SHA-256：`{report['shared']['snapshot_sha256']}`。", f"- 启动参数：[launch]({prefix.name}.launch.json)；原始状态：[report]({prefix.name}.report.json)。", f"- 全部阶段排名：[trace]({prefix.name}.trace.jsonl)；逐题答案／证据／指标：[metrics]({prefix.name}.metrics.json)。", "- 评分复用 benchmarks/compare.py 的大小写、标点、冠词规范化 Token F1；不是 LoCoMo 官方 judge，也不是语义事实准确率。", f"- 证据召回按{'实际回答上下文中的完整原文节点（含桥节点）' if actual_context else '最终候选、渲染截断前'}计算；分母 {total_evidence} 是逐题证据关系，不是全局唯一 turn 数。", f"- 这是固定 {count} 题的小样本；提示词和检索策略经过本地迭代，未用 gold 生成查询或选择候选，不据此推断全量结果。", "- 评分器只接受所选模式全部完成的运行，失败或部分运行不混入本表，也不按零分计。", ""]
    if graph_enabled and not standalone:
        lines += ["## 图关联逐题证据变化", ""]
        for r in report["questions"]:
            before, after = set(r["hybrid-rerank"]["evidence_hits"]), set(r["hybrid-graph-rerank"]["evidence_hits"])
            if before != after:
                lines.append(f"- {r['question_id']}：新增 {sorted(after-before)}；丢失 {sorted(before-after)}。")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", required=True, type=Path)
    args = parser.parse_args()
    report = score_run(args.prefix)
    # Never replace old scores; use a new run prefix to reevaluate.
    with Path(str(args.prefix)+".metrics.json").open("x", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2)
        out.write("\n")
    with Path(str(args.prefix)+".md").open("x", encoding="utf-8") as out:
        out.write(render(report,args.prefix))
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
