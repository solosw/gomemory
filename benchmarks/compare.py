#!/usr/bin/env python3
"""Compare paired answer files using generic EM/token-F1, not an official judge."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import string

from prepare import CATEGORY_NAMES


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def normalize(text):
    text = text.casefold().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def score(hypothesis, answer):
    predicted, expected = normalize(hypothesis), normalize(answer)
    p_tokens, e_tokens = predicted.split(), expected.split()
    if not p_tokens or not e_tokens:
        return {"em": 0.0, "token_f1": 0.0}
    common = sum((Counter(p_tokens) & Counter(e_tokens)).values())
    f1 = 2 * common / (len(p_tokens) + len(e_tokens))
    return {"em": float(predicted == expected), "token_f1": f1}


def predictions_by_id(rows, known_ids):
    result = {}
    for row in rows:
        question_id = row["question_id"]
        if question_id not in known_ids:
            raise ValueError(f"unknown prediction question_id: {question_id}")
        if question_id in result:
            raise ValueError(f"duplicate prediction question_id: {question_id}")
        if not isinstance(row.get("hypothesis"), str):
            raise ValueError(f"hypothesis must be a string: {question_id}")
        result[question_id] = row["hypothesis"]
    return result


def aggregate(rows, side):
    count = len(rows)
    return {"count": count, "missing": sum(not row[side]["present"] for row in rows),
            "em": sum(row[side]["em"] for row in rows) / count if count else 0.0,
            "token_f1": sum(row[side]["token_f1"] for row in rows) / count if count else 0.0}


def compare(questions, gomemory_rows, mem0_rows):
    known = set()
    selected = []
    excluded = 0
    for question in questions:
        question_id = question["question_id"]
        if not isinstance(question_id, str) or not question_id or question_id in known:
            raise ValueError("question IDs must be unique non-empty strings")
        known.add(question_id)
        category = question["category"]
        if type(category) is not int or category not in CATEGORY_NAMES:
            raise ValueError("unknown question category")
        if category == 5:
            excluded += 1
            continue
        if not isinstance(question.get("answer"), str) or not question["answer"].strip():
            raise ValueError(f"reference answer required: {question_id}")
        selected.append(question)
    if not selected:
        raise ValueError("no category 1-4 questions to evaluate")
    outputs = {"gomemory": predictions_by_id(gomemory_rows, known),
               "mem0": predictions_by_id(mem0_rows, known)}
    rows = []
    for question in selected:
        question_id = question["question_id"]
        row = {"question_id": question_id, "category": question["category"]}
        for side, predictions in outputs.items():
            present = question_id in predictions
            row[side] = dict(score(predictions.get(question_id, ""), question["answer"]), present=present)
        rows.append(row)
    report = {"metric": "generic-normalized-em-token-f1", "official_judge": False,
              "denominator": len(selected), "excluded_adversarial": excluded,
              "overall": {side: aggregate(rows, side) for side in outputs},
              "by_category": {}, "paired": {}, "questions": rows}
    for category in sorted({row["category"] for row in rows}):
        subset = [row for row in rows if row["category"] == category]
        report["by_category"][str(category)] = {"name": CATEGORY_NAMES[category],
                                               **{side: aggregate(subset, side) for side in outputs}}
    for metric in ("em", "token_f1"):
        deltas = [row["gomemory"][metric] - row["mem0"][metric] for row in rows]
        report["paired"][metric] = {"gomemory_wins": sum(delta > 0 for delta in deltas),
                                     "mem0_wins": sum(delta < 0 for delta in deltas),
                                     "ties": sum(delta == 0 for delta in deltas),
                                     "mean_gomemory_minus_mem0": sum(deltas) / len(deltas)}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", required=True, type=Path)
    parser.add_argument("--gomemory", required=True, type=Path)
    parser.add_argument("--mem0", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        report = compare(read_jsonl(args.questions), read_jsonl(args.gomemory), read_jsonl(args.mem0))
        rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered, encoding="utf-8")
        summary = {key: value for key, value in report.items() if key != "questions"}
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"compare: {error}\n")


if __name__ == "__main__":
    main()
