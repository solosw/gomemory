#!/usr/bin/env python3
"""Audit and score completed layered LoCoMo runs offline; never call a model."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import subprocess

from layered_resume_audit import validate_history
from compare import score
from prepare import CATEGORY_NAMES

ROOT = Path(__file__).resolve().parent.parent
SUFFIXES = (".report.json", ".memories.jsonl", ".questions.jsonl", ".contexts.jsonl", ".jsonl", ".writes.jsonl")
CAVEAT = ("描述性比较：旧运行是原文检索、Top 10、12000 Unicode 字符预算；"
          "新运行包含事实维护、最后会话工作状态及来源展开，使用完整 JSON token 预算。"
          "摄入方式、输出格式、上下文窗口及预算均可能不同，不是同预算的单因素消融。")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def unique_object(pairs):
    out = {}
    for key, value in pairs:
        require(key not in out, "duplicate JSON key: " + key)
        out[key] = value
    return out


def decode(text):
    def invalid(value):
        raise ValueError("non-finite JSON constant: " + value)
    return json.loads(text, object_pairs_hook=unique_object, parse_constant=invalid)


def read_jsonl(path):
    return [decode(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def configured_path(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def positive(value, name):
    require(type(value) is int and value > 0, name + " must be a positive integer")
    return value


def finite(value, name):
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
            name + " must be finite and non-negative")
    return value


def moment(value):
    require(isinstance(value, str) and value, "timestamp required")
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    require(result.tzinfo is not None, "timezone required on run/record timestamps")
    return result


def ref_key(ref):
    require(set(ref) == {"Partition", "ID"}, "invalid memory reference fields/roles")
    partition = ref["Partition"]
    require(set(partition) == {"Scope", "Layer"}, "invalid partition fields/roles")
    scope = partition["Scope"]
    require(set(scope) == {"Tenant", "Namespace", "OwnerType", "OwnerID"}, "invalid scope fields/roles")
    fields = tuple(scope[k] for k in ("Tenant", "Namespace", "OwnerType", "OwnerID"))
    key = fields + (partition["Layer"], ref["ID"])
    require(all(isinstance(x, str) and x.strip() for x in key), "invalid full memory reference")
    return key


def snapshot_key(snapshot):
    return ref_key(snapshot["Ref"]), positive(snapshot["Version"], "snapshot version")


def external_sources(sources):
    return {(s["ID"], s.get("Role", "")) for s in sources or [] if not s.get("Memory") and s.get("ID")}


def source_keys(sources):
    return {canonical(s) for s in sources or []}


def unique_rows(rows, ids, name):
    out = {}
    for row in rows:
        key = row["question_id"]
        require(key in ids, name + " contains unknown question ID: " + str(key))
        require(key not in out, name + " contains duplicate question ID: " + key)
        out[key] = row
    require(set(out) == set(ids), name + " has missing question IDs")
    return out


def count_texts(models, texts):
    """One local tokenizer process, independently encoding every saved text."""
    python = configured_path(models["tokenizer_python"])
    tokenizer = configured_path(models["tokenizer_path"])
    require(sha(tokenizer) == models["tokenizer_sha256"], "tokenizer checksum mismatch")
    program = (
        "import json,sys,tokenizers; from tokenizers import Tokenizer; "
        "t=Tokenizer.from_file(sys.argv[1]); texts=json.load(sys.stdin); "
        "print(json.dumps({'counts':[len(t.encode(x,add_special_tokens=False).ids) for x in texts],"
        "'tokenizers_version':tokenizers.__version__}))"
    )
    result = subprocess.run([str(python), "-c", program, str(tokenizer)],
                            input=json.dumps(texts, ensure_ascii=False), text=True,
                            capture_output=True, timeout=60, check=False)
    require(result.returncode == 0, "local tokenizer failed: " + result.stderr[-1000:])
    output = decode(result.stdout)
    counts = output["counts"]
    require(len(counts) == len(texts) and all(type(x) is int and x >= 0 for x in counts),
            "invalid independent tokenizer result")
    return counts, {"python": str(python), "path": str(tokenizer),
                    "sha256": models["tokenizer_sha256"],
                    "tokenizers_version": output["tokenizers_version"],
                    "add_special_tokens": False}


def validate_record(record):
    key = ref_key(record["Ref"])
    positive(record["Version"], "record version")
    require(isinstance(record["Content"], str) and record["Content"].strip(), "empty record content")
    require(record["Status"] in ("active", "deleted", "superseded"), "unknown record status")
    moment(record["RecordedAt"])
    require(set(record) == {"Ref", "Kind", "Content", "Attributes", "Version", "Status", "RecordedAt", "ValidFrom", "ValidUntil", "ExpiresAt", "Sources", "Supersedes"}, "invalid record fields/roles")
    require(record.get("Sources") is None or isinstance(record["Sources"], list), "invalid record sources")
    for source in record.get("Sources") or []:
        require(set(source) == {"ID", "Role", "Memory", "Version"}, "invalid source fields")
        require(isinstance(source["ID"], str) and isinstance(source["Role"], str), "invalid source ID/Role")
        if source["Memory"] is not None:
            snapshot_key({"Ref": source["Memory"], "Version": source["Version"]})
        else:
            require(bool(source["ID"]) and source["Version"] == 0, "invalid external source")
    return key


def user_scope(conversation):
    return {"Tenant": "example", "Namespace": "layered", "OwnerType": "user",
            "OwnerID": json.dumps([conversation], separators=(",", ":"))}


def working_scope(conversation, session):
    return {"Tenant": "example", "Namespace": "layered", "OwnerType": "session",
            "OwnerID": json.dumps([conversation, "dataset-agent", session], separators=(",", ":"))}


def validate_raw(record, turn, scope):
    require(record["Ref"]["Partition"] == {"Scope": scope, "Layer": "episodic"}, "raw scope/layer mismatch")
    require(record["Content"] == turn["content"] and record["Kind"] == "event", "raw corpus content/kind mismatch")
    require(record["Version"] == 1 and record["Status"] == "active", "raw corpus version/status mismatch")
    require(external_sources(record.get("Sources")) == {(turn["turn_id"], "user")}
            and len(record.get("Sources") or []) == 1, "raw turn source mismatch")
    require(not any(s.get("Memory") for s in record["Sources"]), "raw source unexpectedly derived")
    expected = {"message_time": turn["timestamp"], "speaker": turn["speaker"],
                "session_id": turn["session_id"], "turn_id": turn["turn_id"]}
    require(record["Attributes"] == expected, "raw corpus metadata mismatch")


def validate_context(row, question, query, records, scope, latest_scope, finished):
    require(row.get("error", "") == "" and query.get("error", "") == "", "query/context reports error")
    require(row["question"] == question["question"], "context question differs from selected question")
    bundle = row["bundle"]
    require(bundle.get("Summary") is None, "dataset context must not add an untraced bundle summary")
    items = bundle.get("Items") or []
    expected = {"type": "memory_context"}
    if items:
        expected["items"] = items
    if bundle.get("Sources"):
        expected["sources"] = bundle["Sources"]
    text = row["rendered_text"]
    require(isinstance(text, str), "rendered context must be text")
    if items:
        require(decode(text) == expected, "rendered context differs from bundle or contains extra fields/roles")
    else:
        require(text == "" and not bundle.get("Sources"), "empty context must render empty")
    require(row["token_count"] == bundle["TokenCount"] == query["context_tokens"], "context token counts disagree")
    require(type(row["token_count"]) is int and row["token_count"] >= 0, "invalid context token count")
    require(query["context_items"] == len(items), "context item count differs from report")
    require(row.get("omissions") == query.get("omissions"), "context omissions differ from report")
    snapshots, sections, cited, raw = {}, Counter(), set(), set()
    union = set()
    for item in items:
        require(set(item) == {"Content", "Snapshot", "Sources", "Metadata"}, "unexpected context item fields/roles")
        require(set(item["Snapshot"]) == {"Ref", "Version"}, "unexpected snapshot fields/roles")
        require(set(item["Metadata"]) <= {"Section", "Kind", "EvidenceStatus", "RecordedAt", "ValidFrom", "ValidUntil", "ExpiresAt", "Attributes"}, "unexpected metadata fields/roles")
        key, version = snapshot_key(item["Snapshot"])
        require(key not in snapshots, "duplicate or conflicting context snapshot")
        require(key in records, "context snapshot absent from saved memories")
        record = records[key]
        require(record["Version"] == version, "context version differs from saved memory")
        require(record["Status"] == "active", "context contains inactive memory")
        if record.get("ExpiresAt"):
            require(moment(record["ExpiresAt"]) > finished, "context expired before run finished")
        require(item["Content"] == record["Content"], "context content differs from saved memory")
        require(item.get("Sources") == record.get("Sources"), "context sources differ from saved memory")
        metadata = item["Metadata"]
        for name in ("Kind", "RecordedAt", "ValidFrom", "ValidUntil", "ExpiresAt", "Attributes"):
            require(metadata.get(name) == record.get(name), "context metadata differs from snapshot: " + name)
        section = metadata["Section"]
        layer = record["Ref"]["Partition"]["Layer"]
        if layer in ("episodic", "semantic"):
            require(record["Ref"]["Partition"]["Scope"] == scope, "foreign user snapshot in context")
            require(section in ({"episodic", "evidence"} if layer == "episodic" else {"semantic"}), "section/layer mismatch")
        else:
            require(layer == "working" and section == "working" and record["Ref"]["Partition"]["Scope"] == latest_scope,
                    "foreign session or unselected procedure in context")
        sections[section] += 1
        cited.update(s[0] for s in external_sources(item.get("Sources")))
        union.update(source_keys(item.get("Sources")))
        if layer == "episodic":
            raw.update(s[0] for s in external_sources(item.get("Sources")))
        snapshots[key] = item
    bundle_sources = bundle.get("Sources") or []
    require(source_keys(bundle_sources) == union and len(bundle_sources) == len(union), "bundle source union mismatch")
    require(dict(sections) == query["sections"], "context section counts differ from report")
    require(set(query["source_ids"]) == cited and len(query["source_ids"]) == len(cited), "query cited source IDs differ from context")
    for item in items:
        sources = item.get("Sources") or []
        support = []
        for source in sources:
            if not source.get("Memory"):
                continue
            key, version = snapshot_key({"Ref": source["Memory"], "Version": source["Version"]})
            require(key in snapshots and snapshots[key]["Snapshot"]["Version"] == version,
                    "source snapshot is missing from rendered payload")
            target = snapshots[key]
            require(target["Snapshot"]["Ref"]["Partition"] == {"Scope": scope, "Layer": "episodic"}
                    and target["Metadata"]["Section"] in ("evidence", "episodic"), "source is not same-user original evidence")
            require(target["Snapshot"] != item["Snapshot"], "self-supporting context snapshot")
            support.append(target)
        if item["Metadata"]["Section"] == "semantic":
            require(item["Metadata"].get("EvidenceStatus") == "complete", "semantic evidence status is not complete")
            claimed = external_sources(sources)
            # External-ID fallback may carry evidence without a MemorySource.
            supporting_ids = set().union(*(external_sources(x.get("Sources")) for x in support)) if support else set()
            matches = [x for x in items if x["Snapshot"]["Ref"]["Partition"] == {"Scope": scope, "Layer": "episodic"}
                       and external_sources(x.get("Sources")) & claimed]
            require(support or matches, "semantic fact has no original evidence")
            supporting_ids.update(set().union(*(external_sources(x.get("Sources")) for x in matches)) if matches else set())
            require(claimed <= supporting_ids, "semantic external source ID/Role has no original evidence")
    roots = sum(count for section, count in sections.items() if section != "evidence")
    return {"text": text, "raw_source_ids": sorted(raw), "cited_source_ids": sorted(cited),
            "sections": dict(sections), "roots": roots, "items": len(items)}


def score_run(prefix, baseline=None):
    prefix = Path(prefix)
    paths = {suffix: Path(str(prefix) + suffix) for suffix in SUFFIXES}
    run = decode(paths[".report.json"].read_text(encoding="utf-8"))
    require(run.get("status") == "completed" and not run.get("error"), "run must be completed; failed/partial runs are not scored")
    options = run["configuration"]
    corpus_path, question_path = configured_path(options["Corpus"]), configured_path(options["Questions"])
    require(sha(corpus_path) == run["corpus_sha256"], "corpus checksum mismatch")
    require(sha(question_path) == run["questions_sha256"], "questions checksum mismatch")
    require(sha(paths[".memories.jsonl"]) == run["snapshot_sha256"], "snapshot checksum mismatch")
    models = run["models"]
    tokenizer_path = configured_path(models["tokenizer_path"])
    require(sha(tokenizer_path) == models["tokenizer_sha256"], "tokenizer checksum mismatch")
    started, finished = moment(run["started_at"]), moment(run["finished_at"])
    require(finished >= started, "run completion precedes start")
    all_turns = read_jsonl(corpus_path)
    require(all_turns and run["conversation_id"] == all_turns[0]["conversation_id"], "run did not select first corpus conversation")
    conversation = run["conversation_id"]
    turns = [t for t in all_turns if t["conversation_id"] == conversation]
    turn_by_id = {t["turn_id"]: t for t in turns}
    require(len(turn_by_id) == len(turns), "corpus contains duplicate turn IDs")
    count = len(turns)
    require(run["writes_confirmed"] == run["episodic_records"] == count,
            "incomplete writes or raw corpus count mismatch")
    questions = read_jsonl(paths[".questions.jsonl"])
    selected = [q for q in read_jsonl(question_path) if q["conversation_id"] == conversation][:positive(options["MaxQuestions"], "MaxQuestions")]
    require(questions == selected and questions, "selected questions differ from source first-question selection")
    ids = [q["question_id"] for q in questions]
    require(len(set(ids)) == len(ids) and run["selected_question_ids"] == ids and run["answered"] == len(ids), "question IDs/count mismatch")
    for q in questions:
        require(type(q["category"]) is int and q["category"] in CATEGORY_NAMES and q["category"] != 5,
                "unique non-adversarial questions required")
        require(isinstance(q["answer"], str) and q["answer"].strip(), "reference answer required")
        require(q.get("evidence") and all(x in turn_by_id for x in q["evidence"]), "reference evidence must name selected corpus turns")
    answers = unique_rows(read_jsonl(paths[".jsonl"]), ids, "answers")
    contexts = unique_rows(read_jsonl(paths[".contexts.jsonl"]), ids, "contexts")
    queries = unique_rows(run["queries"], ids, "query reports")
    records = {}
    for record in read_jsonl(paths[".memories.jsonl"]):
        key = validate_record(record)
        require(key not in records, "duplicate saved memory reference")
        records[key] = record
    layers = Counter(key[-2] for key in records)
    require(layers.get("semantic", 0) == run["semantic_records_including_inactive"]
            and layers.get("working", 0) == run["working_records_all_sessions"]
            and layers.get("episodic", 0) == count and set(layers) <= {"semantic", "working", "episodic"},
            "saved layer counts differ from report")
    scope = user_scope(conversation)
    session_scopes = [working_scope(conversation, t["session_id"]) for t in turns]
    for record in records.values():
        partition = record["Ref"]["Partition"]
        require(partition["Scope"] in (session_scopes if partition["Layer"] == "working" else [scope]), "saved memory has foreign scope")
    raw_by_turn = {}
    for record in records.values():
        if record["Ref"]["Partition"]["Layer"] != "episodic":
            continue
        origins = external_sources(record.get("Sources"))
        require(len(origins) == 1, "raw record requires one source")
        tid = next(iter(origins))[0]
        require(tid in turn_by_id and tid not in raw_by_turn, "raw turn missing/duplicated/unknown")
        validate_raw(record, turn_by_id[tid], scope)
        raw_by_turn[tid] = record
    require(set(raw_by_turn) == set(turn_by_id), "not all original corpus turns were preserved")
    writes = read_jsonl(paths[".writes.jsonl"])
    expected_phases = [(t["turn_id"], t["session_id"], phase) for t in turns for phase in ("episodic", "semantic", "working")]
    failed_phases, resume_artifacts = validate_history(
        prefix, run, writes, expected_phases,
        (require, sha, decode, read_jsonl, configured_path, canonical, validate_record))
    acknowledged = set()
    phase_ms = Counter()
    for write in writes:
        phase_ms[write["phase"]] += finite(write["elapsed_ms"], "write elapsed_ms")
        if write.get("error"):
            continue
        memories = write.get("memories") or []
        if write["phase"] == "episodic":
            require(len(memories) == 1 and memories[0] == raw_by_turn[write["turn_id"]], "raw write receipt differs from saved original")
        for record in memories:
            validate_record(record)
            require(record["Ref"]["Partition"]["Layer"] == write["phase"], "write phase/layer mismatch")
            acknowledged.add(canonical(record))
    require(all(canonical(r) in acknowledged for r in records.values()), "saved memory was not acknowledged in write audit")
    latest_scope = working_scope(conversation, turns[-1]["session_id"])
    budget, root_limit = positive(options["ContextTokens"], "ContextTokens"), positive(options["TopK"], "TopK")
    rows, texts, section_totals, omission_totals = [], [], Counter(), Counter()
    for q in questions:
        qid = q["question_id"]
        hypothesis = answers[qid].get("hypothesis")
        require(isinstance(hypothesis, str) and hypothesis.strip(), "empty or invalid hypothesis")
        audited = validate_context(contexts[qid], q, queries[qid], records, scope, latest_scope, finished)
        require(audited["roots"] <= root_limit, "context exceeds configured root top-k")
        tokens = contexts[qid]["token_count"]
        require(tokens <= budget, "context exceeds configured token budget")
        evidence = set(q["evidence"])
        raw_hits = sorted(evidence & set(audited["raw_source_ids"]))
        cited_hits = sorted(evidence & set(audited["cited_source_ids"]))
        section_totals.update(audited["sections"])
        omission_totals.update(x["Reason"] for x in contexts[qid].get("omissions") or [])
        rows.append({**q, **score(hypothesis, q["answer"]), "hypothesis": hypothesis,
                     "raw_evidence_hits": raw_hits, "cited_source_evidence_hits": cited_hits,
                     **{k: v for k, v in audited.items() if k != "text"}, "context_tokens": tokens,
                     "recall_ms": finite(queries[qid]["recall_ms"], "recall_ms"),
                     "answer_ms": finite(queries[qid]["answer_ms"], "answer_ms"),
                     "omissions": contexts[qid].get("omissions") or []})
        texts.append(audited["text"])
    counts, token_backend = count_texts(models, texts)
    require(counts == [r["context_tokens"] for r in rows], "independent tokenizer counts differ from saved contexts")
    denominator = sum(len(set(q["evidence"])) for q in questions)
    raw_hits = sum(len(r["raw_evidence_hits"]) for r in rows)
    cited_hits = sum(len(r["cited_source_evidence_hits"]) for r in rows)
    summary = {"questions": len(rows), "token_f1": sum(r["token_f1"] for r in rows) / len(rows),
               "em": sum(r["em"] for r in rows) / len(rows), "evidence_total": denominator,
               "raw_evidence_hits": raw_hits, "raw_evidence_recall": raw_hits / denominator,
               "cited_source_evidence_hits": cited_hits, "cited_source_evidence_recall": cited_hits / denominator,
               "all_raw_evidence_questions": sum(set(r["raw_evidence_hits"]) == set(r["evidence"]) for r in rows),
               "all_cited_source_evidence_questions": sum(set(r["cited_source_evidence_hits"]) == set(r["evidence"]) for r in rows),
               "context_tokens": {"min": min(counts), "mean": sum(counts) / len(counts), "max": max(counts), "budget": budget},
               "sections": dict(section_totals), "omission_reasons": dict(omission_totals),
               "recall_ms": sum(r["recall_ms"] for r in rows), "answer_ms": sum(r["answer_ms"] for r in rows),
               "write_ms": finite(run["write_ms"], "write_ms"), "write_phase_ms": dict(phase_ms)}
    artifacts = {suffix: {"path": str(path.resolve()), "sha256": sha(path)} for suffix, path in paths.items()}
    for name, path in (("corpus", corpus_path), ("source_questions", question_path),
                       ("tokenizer", tokenizer_path), ("scorer", Path(__file__)),
                       ("compare", Path(__file__).with_name("compare.py")),
                       ("prepare", Path(__file__).with_name("prepare.py")),
                       ("resume_auditor", Path(__file__).with_name("layered_resume_audit.py"))):
        artifacts[name] = {"path": str(path.resolve()), "sha256": sha(path)}
    result = {"metric": "generic-normalized-em-token-f1", "official_judge": False,
              "semantic_judge": "not run by this offline scorer; token F1/EM are diagnostic only",
              "evidence_metric": "sum of per-question distinct gold turn IDs with actual episodic originals in rendered model payload / sum of per-question distinct gold turn IDs; not Recall@10",
              "cited_source_metric": "same denominator, but any selected item may cite a source ID; not proof the original text entered the model",
              "run": {k: run[k] for k in ("started_at", "finished_at", "corpus_sha256", "questions_sha256", "snapshot_sha256", "conversation_id", "selected_question_ids", "models", "configuration", "embedding_space", "policy", "answer_system")},
              "audit": {"completed": True, "original_turns": count, "write_phases": len(writes),
                        "saved_memory_counts": dict(layers), "tokenizer": token_backend, "artifacts": artifacts,
                        "failed_historical_phases": len(failed_phases), "resume_artifacts": resume_artifacts,
                        "writes_attempted": run["writes_attempted"], "resume": run.get("resume"),
                        "visibility_at": run["finished_at"], "scope": "snapshot and source structure, not semantic truth"},
              "summary": summary, "questions": rows}
    if baseline is not None:
        add_baseline(result, baseline)
    return result


def model_name(name):
    """Only an omitted tag and :latest are aliases; registry ports are not tags."""
    require(isinstance(name, str) and name.strip() == name and bool(name), "configured model name required")
    return name[:-7] if name.endswith(":latest") else name


def resolve_model_digest(configured_name, digests):
    require(isinstance(digests, dict), "model digest mapping required")
    normalized = model_name(configured_name)
    matches = {name: digest for name, digest in digests.items() if model_name(name) == normalized}
    require(matches, "model digest missing for configured model: " + configured_name)
    require(all(isinstance(digest, str) and digest.strip() for digest in matches.values()),
            "model digest missing for configured model: " + configured_name)
    require(len(set(matches.values())) == 1, "model digests differ between aliases for: " + configured_name)
    return {"configured_name": configured_name, "actual_names": sorted(matches),
            "digest": next(iter(matches.values()))}


def add_baseline(result, baseline):
    path = Path(baseline)
    if not str(path).endswith(".metrics.json"):
        path = Path(str(path) + ".metrics.json")
    old = decode(path.read_text(encoding="utf-8"))
    current = result["run"]
    shared = old["shared"]
    require(shared["corpus_sha256"] == current["corpus_sha256"] and shared["questions_sha256"] == current["questions_sha256"], "baseline corpus/questions differ")
    require(shared["selected_question_ids"] == current["selected_question_ids"], "baseline question selection differs")
    model_comparison = {}
    for capability in ("chat_model", "embedding_model"):
        old_name, new_name = shared[capability], current["models"][capability]
        require(model_name(old_name) == model_name(new_name), "baseline configured models differ: " + capability)
        old_model = resolve_model_digest(old_name, shared["model_digests"])
        new_model = resolve_model_digest(new_name, current["models"]["model_digests"])
        require(old_model["digest"] == new_model["digest"], "baseline model digests differ: " + capability)
        model_comparison[capability] = {"baseline": old_model, "current": new_model}
    require(shared["space_id"] == current["embedding_space"]["ID"], "baseline embedding space differs")
    old_rows = unique_rows(old["questions"], current["selected_question_ids"], "baseline")
    f1_deltas, em_deltas, hits, baseline_rows = [], [], 0, []
    for row in result["questions"]:
        previous = old_rows[row["question_id"]]
        require(all(previous[k] == row[k] for k in ("question", "answer", "evidence", "category")), "baseline question content differs")
        mode = previous["hybrid-rerank"]
        recalculated = score(mode["hypothesis"], row["answer"])
        require(all(math.isclose(recalculated[k], mode[k], rel_tol=1e-12, abs_tol=1e-12) for k in recalculated), "baseline diagnostic score mismatch")
        old_hits = sorted(set(row["evidence"]) & set(mode["source_ids"]))
        require(set(old_hits) == set(mode["evidence_hits"]), "baseline evidence hit mismatch")
        hits += len(old_hits)
        f1_deltas.append(row["token_f1"] - recalculated["token_f1"])
        em_deltas.append(row["em"] - recalculated["em"])
        baseline_rows.append({"question_id": row["question_id"], **recalculated, "hypothesis": mode["hypothesis"], "evidence_hits": old_hits})
    def paired(deltas):
        return {"new_wins": sum(x > 0 for x in deltas), "baseline_wins": sum(x < 0 for x in deltas),
                "ties": sum(x == 0 for x in deltas), "mean_new_minus_baseline": sum(deltas) / len(deltas)}
    result["baseline"] = {"path": str(path.resolve()), "sha256": sha(path), "mode": "hybrid-rerank",
                          "caveat": CAVEAT, "context_chars_budget": shared["context_chars_budget"],
                          "model_comparison": model_comparison,
                          "summary": {"questions": len(baseline_rows), "token_f1": sum(r["token_f1"] for r in baseline_rows) / len(baseline_rows),
                                      "em": sum(r["em"] for r in baseline_rows) / len(baseline_rows), "evidence_hits": hits,
                                      "evidence_total": result["summary"]["evidence_total"]},
                          "paired": {"token_f1": paired(f1_deltas), "em": paired(em_deltas)}, "questions": baseline_rows}


def render(report):
    s = report["summary"]
    lines = ["# LoCoMo 联合上下文：离线审计与诊断指标", "",
             "所有写入、问题和回答均已完成；已核验原文、快照、来源、模型输入及真实 tokenizer。",
             "Token F1 / EM 是字符串诊断指标；本脚本没有执行语义评审，也不是官方 LoCoMo judge。", "",
             "| 指标 | 结果 |", "| --- | ---: |",
             f"| 问题数 | {s['questions']} |", f"| Token F1 | {s['token_f1']:.2%} |", f"| EM | {s['em']:.2%} |",
             f"| 原文证据进入实际上下文 | {s['raw_evidence_hits']}/{s['evidence_total']} = {s['raw_evidence_recall']:.2%} |",
             f"| 所有原文证据齐全的题数 | {s['all_raw_evidence_questions']}/{s['questions']} |",
             f"| 条目引用来源命中（单列） | {s['cited_source_evidence_hits']}/{s['evidence_total']} |",
             f"| 上下文 token 最小／平均／最大 | {s['context_tokens']['min']} / {s['context_tokens']['mean']:.1f} / {s['context_tokens']['max']} |",
             f"| 完整记忆 JSON 预算 | {s['context_tokens']['budget']} tokens |", "",
             "证据分母为逐题去重后的题目—证据关系，不是全局唯一消息数。来源展开可以增加原文条目，以上不称为 Recall@10。",
             "系统消息、问题、chat template 和输出预留不包含在记忆 JSON 预算内。", "",
             "## 阶段耗时与组成", "", "~~~json", json.dumps({k: s[k] for k in ("write_ms", "write_phase_ms", "recall_ms", "answer_ms", "sections", "omission_reasons")}, ensure_ascii=False, indent=2), "~~~", ""]
    if "baseline" in report:
        b = report["baseline"]
        lines += ["## 历史 BGE 结果的描述性比较", "", b["caveat"], "",
                  "| 配置 | Token F1 | EM | 标注证据命中 |", "| --- | ---: | ---: | ---: |",
                  f"| 历史原文＋BGE | {b['summary']['token_f1']:.2%} | {b['summary']['em']:.2%} | {b['summary']['evidence_hits']}/{s['evidence_total']}（渲染前 Top 10） |",
                  f"| 联合上下文 | {s['token_f1']:.2%} | {s['em']:.2%} | {s['raw_evidence_hits']}/{s['evidence_total']}（实际原文） |", ""]
    lines += ["## 逐题结果", ""]
    for row in report["questions"]:
        lines += [f"{row['question_id']} — {row['question']}", "", f"标准答案：{row['answer']}", "",
                  f"实际答案：{row['hypothesis']}", "",
                  f"Token F1 {row['token_f1']:.2%}；EM {row['em']:.0%}；原文证据 {row['raw_evidence_hits']} / {sorted(set(row['evidence']))}；来源引用命中 {row['cited_source_evidence_hits']}；上下文 {row['context_tokens']} tokens。", ""]
    lines += ["## 审计边界", "", "本审计验证精确快照、来源结构和原文保留，不证明模型抽取或回答在语义上正确。到期时间按运行完成时检查，不使用评分时的当前日期；没有提供跨后端事务快照证明。完整 SHA-256、模型版本、配置、计数后端和省略详情保存在 metrics JSON。", ""]
    return "\n".join(lines)


def save_report(report, output):
    paths = [Path(str(output) + ".metrics.json"), Path(str(output) + ".md")]
    require(all(not p.exists() and not p.is_symlink() for p in paths), "output already exists; use a new output prefix")
    paths[0].parent.mkdir(parents=True, exist_ok=True)
    with paths[0].open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    with paths[1].open("x", encoding="utf-8") as stream:
        stream.write(render(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", required=True, type=Path)
    parser.add_argument("--baseline", type=Path, help="historical threeway prefix or .metrics.json")
    parser.add_argument("--output", type=Path, help="new output prefix (default: input prefix)")
    args = parser.parse_args()
    try:
        result = score_run(args.prefix, args.baseline)
        save_report(result, args.output or args.prefix)
        print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        parser.exit(2, f"score_layered: {error}\n")


if __name__ == "__main__":
    main()
