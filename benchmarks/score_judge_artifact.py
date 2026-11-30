#!/usr/bin/env python3
"""Validate and aggregate saved blind agent judgments; makes no model calls."""
import argparse
import datetime
import json
from pathlib import Path
from judge_threeway import CALIBRATION, RUBRIC, encoded, prepare_inputs, sha, summarize, validate_verdict
from score_threeway import MODES

LABELS={"semantic":"纯向量","hybrid":"混合","hybrid-rerank":"混合＋BGE"}

def indexed(rows,key,expected):
    if not isinstance(rows,list): raise ValueError("array required")
    values={}
    for row in rows:
        identity=row[key]
        if identity in values: raise ValueError("duplicate identity: "+identity)
        values[identity]=row
    if set(values)!=set(expected): raise ValueError("missing or extra judgment identities")
    return values

def aggregate(args):
    base,items,assignments=prepare_inputs(args.prefix,args.corpus)
    blind=json.loads(args.inputs.read_text());raw=json.loads(args.verdicts.read_text())
    if blind["rubric"]!=RUBRIC: raise ValueError("rubric changed since evaluation")
    supplied=indexed(blind["items"],"item_sha256",items)
    if any(supplied[key]["input"]!=value or sha(encoded(value).encode())!=key for key,value in items.items()): raise ValueError("blind items differ from saved answers or evidence")
    calibrations=indexed(raw["calibration"],"id",[c["name"] for c in CALIBRATION])
    blind_cases=indexed(blind["calibration"],"id",[c["name"] for c in CALIBRATION])
    for case in CALIBRATION:
        if blind_cases[case["name"]]["input"]!={k:v for k,v in case.items() if k not in ("name","expected")}: raise ValueError("calibration inputs changed")
        verdict=calibrations[case["name"]]
        validate_verdict(encoded({k:verdict[k] for k in ("verdict","reason")}))
        if verdict["verdict"]!=case["expected"]: raise ValueError("judge failed calibration; refusing accuracy")
    judgments=indexed(raw["results"],"item_sha256",items)
    for verdict in judgments.values():
        validate_verdict(encoded({k:verdict[k] for k in ("verdict","reason")}))
        if "ambiguity" in verdict and not isinstance(verdict["ambiguity"],str): raise ValueError("ambiguity must be text")
    disputed=set(args.disputed_question)
    ids={q["question_id"] for q in base["questions"]}
    if not disputed<=ids or disputed==ids: raise ValueError("invalid disputed question selection")
    questions={q["question_id"]:{k:q[k] for k in ("question_id","question","answer","category")} for q in base["questions"]}
    for assignment in assignments:
        key=assignment["item_sha256"]
        questions[assignment["question_id"]][assignment["mode"]]={"hypothesis":items[key]["candidate_answer"],**judgments[key]}
    sources=[args.inputs,args.verdicts,args.corpus,Path(__file__),Path(__file__).with_name("judge_threeway.py")]
    sources += [Path(str(args.prefix)+s) for s in (".questions.jsonl",".memories.jsonl")+tuple("."+m+".jsonl" for m in MODES)]
    return {"status":"completed","metric":"custom-blind-reference-assisted-agent-judge-strict-accuracy","official_judge":False,
            "judge":{"method":"independent agent evaluation with frozen rubric; not human labeling","agent_id":args.agent_id,"run_id":args.run_id,"model_id":None,"model_identity_note":"Task result does not expose an immutable backend model ID; no version is inferred","generator":"qwen2.5:7b","model_service_calls":False},
            "source_sha256":{str(p):sha(p.read_bytes()) for p in sources},"shared":base["shared"],"rubric":RUBRIC,"rubric_sha256":sha(RUBRIC.encode()),
            "calibration_passed":len(CALIBRATION),"calibration":list(calibrations.values()),"unique_items":len(items),"total_assignments":len(assignments),
            "evidence_context_radius":2,"full_context_verification":raw.get("context_verification"),"corrections":raw.get("corrections",[]),"summary":summarize(assignments,judgments),"disputed_questions":sorted(disputed),
            "sensitivity_excluding_disputed":summarize([a for a in assignments if a["question_id"] not in disputed],judgments),
            "retrieval_metrics":base["summary"],"questions":list(questions.values()),"created":datetime.datetime.now().isoformat()}

def render(report):
    lines=["# LoCoMo 三组答案的语义正确性评审","","固定 419 条发言、20 道题，直接评审已保存答案，未重新生成答案。主口径采用原始标准答案，要求所有必要事实正确；接受同义表达与有唯一时间锚点的相对时间，部分列表、错误日期和实质矛盾判错。","",
           "评审由独立代理执行，代理只读取匿名问题、标准答案、证据上下文和候选答案，不知道配置名称或检索分数。40 个唯一问答映射回 60 个配置—题目组合，5 个合成校准用例全部通过。初评提供标注证据前后各两条消息；随后复核全部 419 条原文及全部 40 个答案，验证额外事实的真实性。原始初评保留，3 个判错因完整语料支持而纠正，1 个理由修正但判定不变。","",
           "| 配置 | 语义正确率（主指标） | 判对题数 | Token F1 | 证据召回@10 |","| --- | ---: | ---: | ---: | ---: |"]
    for mode,s in report["summary"].items():
        previous=report["retrieval_metrics"][mode]
        lines.append(f"| {LABELS[mode]} | {s['accuracy']:.2%} | {s['correct']}/{s['total']} | {previous['token_f1']:.2%} | {previous['evidence_recall_at_10']:.2%} |")
    lines += ["","## 争议题的敏感性分析","","第 6 题 conv-26:qa:0005 的标准答案写 Sunday，而原文 D2:1 写 last Saturday。三组都答 Saturday；主口径按原始标准答案判错，未修改数据。下面单独排除该题，不与 20 题分母混用：",""]
    for mode,s in report["sensitivity_excluding_disputed"].items(): lines.append(f"- {LABELS[mode]}：{s['correct']}/{s['total']}，{s['accuracy']:.2%}。")
    lines += ["","## 解释与边界","","本次 BGE 将证据召回从 18/31 提高到 22/31；最终语义正确率与纯向量相同，比混合多判对 1 题。仍存在日期偏移、关键信息遗漏和列表不完整。20 题每题对应 5 个百分点，不足以证明一种记忆架构整体胜出。","",
              "本地 Qwen 7B 的首轮输出标签自相矛盾，第二轮相对时间校准失败，均未产生正式题目准确率；没有把失败作为零分。随后采用当前独立代理完成固定规则评审。Task 元数据没有提供可固定的后端模型版本，报告明确记录 model_id=null、agent/run ID 和输入输出校验和。因此这是可审计的代理语义评审结果，不是已固定版本的第三方 judge 服务成绩，不是人工标注，也不是官方 LoCoMo/Mem0 评分。","",
              "教育方向是否必须具体到 counseling certification、职业答案是否必须指出 transgender client population，存在完整性解释边界；本次一致采用标准答案全部必要信息的严格口径。保留全部理由，未根据最终分数改判。","","## 按题型", "", "| 类别 | 纯向量 | 混合 | 混合＋BGE |", "| --- | ---: | ---: | ---: |"]
    for category in sorted(report["summary"]["semantic"]["by_category"]):
        values=[report["summary"][mode]["by_category"][category] for mode in MODES]
        lines.append("| "+category+" | "+" | ".join(f"{s['correct']}/{s['total']} ({s['accuracy']:.2%})" for s in values)+" |")
    lines += ["","类别 1=multi-hop，2=temporal，3=open-domain。","","## 逐题判定",""]
    for q in report["questions"]:
        lines += [q["question_id"]+" — "+q["question"],"","标准答案："+q["answer"],""]
        for mode in MODES:
            v=q[mode];lines.append(f"- {LABELS[mode]}：{v['verdict']}；答案：{v['hypothesis']}；理由：{v['reason']}")
        lines.append("")
    return chr(10).join(lines)+chr(10)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("prefix","inputs","verdicts","output"): p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--corpus",type=Path,default=Path("benchmarks/data/locomo.corpus.jsonl"))
    p.add_argument("--agent-id",required=True);p.add_argument("--run-id",required=True)
    p.add_argument("--disputed-question",action="append",default=[])
    args=p.parse_args()
    if any(Path(str(args.output)+s).exists() for s in (".report.json",".md")): p.error("output prefix must be new")
    report=aggregate(args)
    with Path(str(args.output)+".report.json").open("x") as stream: json.dump(report,stream,ensure_ascii=False,indent=2)
    with Path(str(args.output)+".md").open("x") as stream: stream.write(render(report))
    print(json.dumps({"summary":report["summary"],"sensitivity":report["sensitivity_excluding_disputed"]},indent=2))

if __name__=="__main__": main()
