"""Validate preserved write history for layered dataset resumes, without model calls."""
import math
from pathlib import Path


def validate_history(prefix, run, writes, expected, api, seen=None):
    require, sha, decode, read_jsonl, path_of, canonical, validate_record = api
    seen = set() if seen is None else seen
    prefix = Path(prefix).resolve()
    require(prefix not in seen and len(seen) < 16, "cyclic or excessive resume chain")
    seen.add(prefix)
    failures, artifacts = set(), []
    resume = run.get("resume")
    configured = run["configuration"].get("Resume")
    require(bool(resume) == bool(configured), "resume metadata/configuration mismatch")
    if resume:
        source = path_of(resume["prefix"]).resolve()
        require(source == path_of(configured).resolve(), "resume source prefix mismatch")
        paths = {suffix: Path(str(source) + suffix) for suffix in (".report.json", ".memories.jsonl", ".writes.jsonl")}
        for suffix, field in ((".report.json", "report_sha256"), (".memories.jsonl", "snapshot_sha256"), (".writes.jsonl", "writes_sha256")):
            require(sha(paths[suffix]) == resume[field], "resume source checksum mismatch: " + suffix)
            artifacts.append({"path": str(paths[suffix]), "sha256": resume[field]})
        old = decode(paths[".report.json"].read_text(encoding="utf-8"))
        require(old.get("status") == "failed" and old.get("error") and not old.get("answered"), "resume source must be failed before answering")
        require(old["snapshot_sha256"] == resume["snapshot_sha256"], "resume snapshot report mismatch")
        for field in ("corpus_sha256", "questions_sha256", "conversation_id", "models", "embedding_space", "answer_system"):
            require(old[field] == run[field], "resume changed " + field)
        config = lambda r: {k: v for k, v in r["configuration"].items() if k not in ("Output", "Resume")}
        require(config(old) == config(run), "resume changed configuration")
        old_policy, new_policy = dict(old["policy"]), dict(run["policy"])
        old_resolver, new_resolver = old_policy.pop("resolver_output", None), new_policy.pop("resolver_output", None)
        require(old_policy == new_policy, "resume changed unrelated policy")
        if old_resolver != new_resolver:
            require(resume.get("policy_revision") == "resolver action-specific anyOf schema v2; only resolver_output policy changes; old confirmed decisions retained verbatim"
                    and isinstance(old_resolver, str) and old_resolver.startswith("one decision per draft;")
                    and isinstance(new_resolver, str) and new_resolver.startswith("action-specific anyOf v2:"), "unexplained resolver policy revision")
        inherited = read_jsonl(paths[".writes.jsonl"])
        require(inherited and len(inherited) == resume["inherited_rows"] and writes[:len(inherited)] == inherited, "resume receipts changed or missing")
        require(Path(str(prefix) + ".writes.jsonl").read_bytes().startswith(paths[".writes.jsonl"].read_bytes()), "resume receipts are not a verbatim prefix")
        for current, previous in (("inherited_confirmed", "writes_confirmed"), ("inherited_attempts", "writes_attempted"), ("inherited_write_ms", "write_ms"), ("inherited_elapsed_ms", "elapsed_ms")):
            require(resume[current] == old[previous], "resume inherited statistics mismatch")
        old_failures, old_artifacts = validate_history(source, old, inherited, expected, api, seen)
        failures.update(old_failures)
        artifacts.extend(old_artifacts)
        saved = read_jsonl(paths[".memories.jsonl"])
        acknowledged = {canonical(m) for w in inherited if not w.get("error") for m in w.get("memories") or []}
        refs = set()
        for memory in saved:
            ref = validate_record(memory)
            require(ref not in refs and canonical(memory) in acknowledged, "resume snapshot unacknowledged or duplicated")
            refs.add(ref)
        layers = {}
        for memory in saved:
            layer = memory["Ref"]["Partition"]["Layer"]
            layers[layer] = layers.get(layer, 0) + 1
        require(layers.get("episodic", 0) == old["episodic_records"]
                and layers.get("semantic", 0) == old["semantic_records_including_inactive"]
                and layers.get("working", 0) == old["working_records_all_sessions"], "resume snapshot count mismatch")
        require(math.isclose(run["write_ms"] - resume["inherited_write_ms"], run["new_write_ms"], abs_tol=0.001), "resume new write duration mismatch")
    position, confirmed, elapsed = 0, 0, 0.0
    for index, write in enumerate(writes):
        require(position < len(expected) and (write["turn_id"], write["session_id"], write["phase"]) == expected[position], "write audit has missing, duplicate or reordered phases")
        duration = write["elapsed_ms"]
        require(type(duration) in (int, float) and math.isfinite(duration) and duration >= 0, "invalid write duration")
        elapsed += duration
        if write.get("error"):
            if run["status"] == "failed" and index == len(writes) - 1:
                # Only stages known to fail before publishing state can resume.
                require(not write.get("memories") and write["phase"] in ("semantic", "working"), "partial or unknown failed write cannot resume")
                require(write["phase"] == "working" or "process write: resolve:" in write["error"] or "process write: prepare:" in write["error"], "failed semantic commit outcome is not known")
                require(write["error"] in run["error"], "failed report/receipt error mismatch")
                failures.add(index)
            require(index in failures, "unexplained failed write receipt")
        else:
            if write["phase"] == "working":
                confirmed += 1
            position += 1
    require(run["writes_confirmed"] == confirmed and run["writes_attempted"] == confirmed + len(failures), "write audit attempt accounting mismatch")
    # Older runs timed complete successful turns; resumed runs time each phase.
    # Keep report write_ms and receipt phase durations separate.
    require(type(run["write_ms"]) in (int, float) and math.isfinite(run["write_ms"]) and run["write_ms"] >= 0, "invalid reported write duration")
    if run["status"] == "completed":
        require(position == len(expected), "incomplete resumed write phases")
    else:
        require(writes and len(writes) - 1 in failures, "failed source lacks terminal failed receipt")
    return failures, artifacts
