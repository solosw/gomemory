#!/usr/bin/env python3
"""Prepare label-free LoCoMo corpus and a separate question/answer file."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parent
CATEGORY_NAMES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}
SOURCE_URL = "https://github.com/snap-research/LoCoMo"


def prepare_records(data, include_adversarial=False):
    if not isinstance(data, list) or not data:
        raise ValueError("dataset must be a non-empty list")
    corpus, questions = [], []
    conversations, categories = set(), Counter()
    sessions = 0
    for entry in data:
        conversation_id = entry["sample_id"]
        if not isinstance(conversation_id, str) or not conversation_id or conversation_id in conversations:
            raise ValueError("sample_id must be a unique non-empty string")
        conversations.add(conversation_id)
        conversation = entry["conversation"]
        session_keys = sorted((key for key in conversation if re.fullmatch(r"session_\d+", key)),
                              key=lambda key: int(key.split("_")[1]))
        turn_ids = set()
        for session_id in session_keys:
            sessions += 1
            timestamp = conversation.get(f"{session_id}_date_time", "")
            if not isinstance(timestamp, str):
                raise ValueError("session timestamp must be a string")
            for turn in conversation[session_id]:
                turn_id, speaker = turn["dia_id"], turn["speaker"]
                text, caption = turn.get("text", ""), turn.get("blip_caption", "")
                if not all(isinstance(value, str) for value in (turn_id, speaker, text, caption)):
                    raise ValueError("turn fields must be strings")
                if not turn_id or turn_id in turn_ids:
                    raise ValueError("turn IDs must be unique within a conversation")
                turn_ids.add(turn_id)
                if caption:
                    text = f"{text} [Image caption: {caption}]".strip()
                if not text.strip():
                    continue
                # Allowlist only: annotations never enter the corpus.
                corpus.append({"conversation_id": conversation_id, "session_id": session_id,
                               "turn_id": turn_id, "timestamp": timestamp, "speaker": speaker,
                               "content": f"[Date: {timestamp}] {speaker}: {text}"})
        for index, question in enumerate(entry["qa"]):
            category = question["category"]
            if type(category) is not int or category not in CATEGORY_NAMES:
                raise ValueError("unknown question category")
            categories[category] += 1
            if category == 5 and not include_adversarial:
                continue
            answer = question.get("answer")
            if category != 5 and (answer is None or isinstance(answer, bool) or not isinstance(answer, (str, int, float))):
                raise ValueError("categories 1-4 need a scalar reference answer")
            if answer is not None:
                answer = str(answer)
            evidence = question.get("evidence", [])
            if not isinstance(evidence, list) or not all(isinstance(item, str) for item in evidence):
                raise ValueError("evidence must be a list of dialog IDs")
            if not isinstance(question["question"], str) or not question["question"].strip():
                raise ValueError("question must be a non-empty string")
            questions.append({"conversation_id": conversation_id,
                              "question_id": f"{conversation_id}:qa:{index:04d}",
                              "question": question["question"], "answer": answer,
                              "category": category, "evidence": list(evidence)})
    return corpus, questions, {"conversations": len(conversations), "sessions": sessions,
                               "turns": len(corpus), "questions_total": sum(categories.values()),
                               "questions_selected": len(questions),
                               "categories": {str(k): categories[k] for k in sorted(categories)}}


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def git_revision(path):
    try:
        completed = subprocess.run(["git", "-C", str(path.parent), "rev-parse", "HEAD"],
                                   check=True, capture_output=True, text=True, timeout=5)
        return completed.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def prepare(input_path, output_dir, include_adversarial=False):
    raw = input_path.read_bytes()
    corpus, questions, stats = prepare_records(json.loads(raw), include_adversarial)
    output_dir.mkdir(parents=True, exist_ok=True)
    corpus_path, questions_path = output_dir / "locomo.corpus.jsonl", output_dir / "locomo.questions.jsonl"
    write_jsonl(corpus_path, corpus)
    write_jsonl(questions_path, questions)
    manifest = {"dataset": "LoCoMo-10", "source_url": SOURCE_URL,
                "source_revision": git_revision(input_path),
                "source_sha256": hashlib.sha256(raw).hexdigest(), "source_bytes": len(raw),
                "license": "CC-BY-NC-4.0", "include_adversarial": include_adversarial,
                "category_names": {str(k): v for k, v in CATEGORY_NAMES.items()}, "statistics": stats,
                "outputs": {path.name: {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                            for path in (corpus_path, questions_path)}}
    (output_dir / "locomo.manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "sources/locomo/data/locomo10.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--include-adversarial", action="store_true", help="include category 5; needs separate abstention evaluation")
    args = parser.parse_args()
    try:
        manifest = prepare(args.input, args.output_dir, args.include_adversarial)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"prepare: {error}\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
