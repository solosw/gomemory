# LoCoMo 本地双端运行

运行命令均在 `gomemory/` 目录执行。数据版本、许可证和评分定义见 [README](README.md)。默认使用已安装的本地 Ollama 模型；Go 运行器也可显式选择 OpenAI 兼容聊天服务，并保持向量模型在本地。运行器不安装 SDK、不拉模型，不执行 Mem0 Cloud。

## 已验证的离线回放

```sh
go run ./benchmarks/cmd/locomo \
  -offline -conversations 10 -max-questions 1540 \
  -output benchmarks/results/gomemory.offline-smoke.jsonl
```

本次实际回放了 **5,882 条语料、1,540 个查询**，全部写入确认，执行完成。离线模式使用原文写入和子串扫描，只检查公共数据格式、分区隔离与接口调用链；答案输出文件为空，不调用模型，不产生准确率或与 Mem0 比较的质量成绩。报告位于 `benchmarks/results/gomemory.offline-smoke.jsonl.report.json`。

所有输出均要求路径不存在，避免覆盖既有结果；重跑时指定新的 `-output`。失败会保留部分答案和失败报告，不自动重试、回滚或删除本地数据库。

## Go 的 BM25＋向量组合

Go 运行器支持显式选择 `-retrieval hybrid`；默认仍是 `semantic`。沿用原文语义基线的全部模型、数据和预算参数，只改变检索配置，并使用新输出路径：

~~~sh
go run ./benchmarks/cmd/locomo \
  -host http://127.0.0.1:11434 \
  -chat-model "$CHAT_MODEL" -embedding-model "$EMBED_MODEL" \
  -space-id "$SPACE_ID" -dimensions "$EMBED_DIMS" \
  -conversations 1 -max-questions 20 -top-k 10 -context-chars 12000 \
  -retrieval hybrid -candidate-limit 50 \
  -output benchmarks/results/gomemory.hybrid.answers.jsonl
~~~

模型变量的设置见下文。同条件纯向量对照改用 `-retrieval semantic`，并另选输出路径。混合模式也可与现有 `-facts`、OpenAI 聊天配置组合；必须显式开启，不支持用离线子串模式冒充混合召回。

评测直接调用库里的 `retrieve.NewBM25`、`rank.NewRRF` 和 `retrieve.NewHybrid`；`benchmarks/internal/hybrid` 只保留旧测试用的兼容包装，不再维护算法副本。当前 BM25（k1=1.2、b=0.75）默认小写 Unicode 字母／数字分词、英语 Porter 词干化、停用词过滤，`camped`／`camping` 归为同一词干。非 ASCII 词不套英语词干算法。每路独立取 50 个候选，经等权 RRF（常数 60）融合；启用重排时保留 50 个融合候选，重排后再取 10。它扫描授权分区中的有效正文，没有独立持久全文索引，本地便利入口默认仍为纯向量。

历史未启用词干化／停用词的混合实现曾实测一段对话、419 条原文、20 道题，两组均全部写入并回答完成：纯向量 EM 5%、Token F1 24.17%、证据召回 18/31；混合 EM 0%、Token F1 12.70%、证据召回 14/31。该历史配方在样本上下降，不据此宣称混合召回更优或推断全量效果。详见 [配对报告](results/paired.bm25-vector-20261116-104315-a4bc6fe5.md) 和 [逐题指标](results/paired.bm25-vector-20261116-104315-a4bc6fe5.metrics.json)。这是本地模型原文实验，不与之前远端 auto 的事实模式混为一组。

## 同快照三组检索比较

~~~sh
. .gomemory/ollama.env
go run ./benchmarks/cmd/locomo \
  -host "$OLLAMA_HOST" -chat-model "$CHAT_MODEL" -embedding-model "$EMBED_MODEL" \
  -space-id "$SPACE_ID" -dimensions "$EMBED_DIMS" \
  -conversations 1 -max-questions 20 -top-k 10 -context-chars 12000 \
  -retrieval compare -candidate-limit 50 \
  -reranker crossencoder -rerank-url http://127.0.0.1:8766 \
  -rerank-model BAAI/bge-reranker-base -timeout 5m \
  -output benchmarks/results/threeway-new-run
python3 benchmarks/score_threeway.py --prefix benchmarks/results/threeway-new-run
~~~

输出前缀必须全新。比较模式只支持本地 Ollama 原文模式，一次写入后让三个 ReadPlan 共用相同正文及向量；不接受 `-facts`、远端聊天或离线模式。它保存快照、SHA-256、选定问题，以及向量／BM25／融合／重排／最终候选轨迹；评分脚本先核对三组快照、题目、模型和预算一致，拒绝未完成实验。证据召回@10 从最终候选来源计算，发生在上下文字符截断前。

cross-encoder 服务准备与启动见 [适配器说明](../adapters/rerank/README.md)。运行器不下载模型。预检不可用时，整轮明确选择本地聊天模型的 LLM 相关性打分，并保存 `reranker`、`rerank_model` 和 `fallback_reason`；运行中失败保留失败结果，不自动换模型。也可显式选择 `-reranker llm`。Ollama 打分使用原生 schema 约束完整批次，随后仍做数量、索引及有限数值校验。

工作／情景／语义／程序层如何用现有 LayerSpec 组合，见 [四层示例](../examples/layered/README.md)。上述评测固定使用原文记忆，以隔离检索差异，不代表四层记忆策略的端到端得分。

本次库实现的同快照实测已全部完成：纯向量 F1 **24.17%**、证据 **18/31**；混合 F1 **24.41%**、证据 **18/31**；混合＋LLM 重排 F1 **21.96%**、证据 **22/31**。BGE 权重准备连接超时，第三组明确采用 Qwen 回退，并非 BGE 实测。详见 [完整三组报告](results/paired.library-threeway-20261117-162329-65214144.md) 和 [逐题指标](results/paired.library-threeway-20261117-162329-65214144.metrics.json)。

随后已成功下载并验证 BGE 固定版本 `2cfc18c9415c912f9d8155881c133215df768a70`，在 Apple MPS 上完成相同 419 条原文、20 题的三组实测：纯向量 F1 **24.17%**、证据 **18/31**；混合 F1 **24.41%**、证据 **18/31**；混合＋BGE F1 **22.29%**、证据 **22/31**。本次没有 LLM 回退。详见 [BGE 三组报告](results/paired.bge-threeway-20261117-183337-b776ab73.md)、[逐题指标](results/paired.bge-threeway-20261117-183337-b776ab73.metrics.json) 和 [与 LLM 重排比较](results/paired.bge-threeway-20261117-183337-b776ab73.vs-llm.md)。

本机已缓存权重，重启服务可用（当前服务已运行时不要重复启动同一端口）：

~~~sh
benchmarks/results/rerank-env/bin/python adapters/rerank/serve.py \
  --model BAAI/bge-reranker-base \
  --revision 2cfc18c9415c912f9d8155881c133215df768a70 \
  --device mps --max-length 512 --batch-size 16 --port 8766
~~~

## 已保存答案的语义正确性评审

419 条原文、20 题的 BGE 三组实验已补做主指标：纯向量 **10/20（50%）**、混合 **9/20（45%）**、混合＋BGE **10/20（50%）**。采用独立匿名代理和固定的严格语义规则；40 个唯一问答映射回三组 60 个判定，5 个合成校准用例全部通过。所有额外事实均经完整 419 条对话复核；未重新生成答案或改动标准答案。

详见 [完整语义评审报告](results/judge.bge-independent.full-context.md)、[可复算指标与逐题理由](results/judge.bge-independent.full-context.report.json)、[原始判定及复核修正](results/judge.bge-independent.full-context.verdicts.json)。初稿与失败记录保留。第 6 题 gold 为 Sunday、原文为 Saturday，主口径仍按 gold；另行排除该题后为 **52.63%／47.37%／52.63%**（分母 19）。

本地 Qwen 7B 评审未通过校准，未发布其主指标。最终采用代理语义评审，记录 agent/run ID；运行时未暴露可固定的评审模型版本，不能把该结果称为官方 LoCoMo、人工标注或固定版本第三方 judge 成绩。

以下命令只验证和汇总已保存判定，不调用模型；输出前缀必须全新：

~~~sh
python3 benchmarks/score_judge_artifact.py \
  --prefix benchmarks/results/paired.bge-threeway-20261117-183337-b776ab73 \
  --inputs benchmarks/results/judge.bge-independent.inputs.json \
  --verdicts benchmarks/results/judge.bge-independent.full-context.verdicts.json \
  --agent-id agent-ouqfggv7mn6lw2vcad3kbmc43b \
  --run-id run-clrlnhh4crjleioieyvfxbicyw \
  --disputed-question conv-26:qa:0005 \
  --output benchmarks/results/judge.bge-recomputed
~~~

## 本地模型与 SDK 条件

启动已有 Ollama 服务，确认要使用的 chat 和 embedding 模型已安装。两边会先读取 `/api/tags` 校验模型和记录 digest。模型不在列表时直接失败，不下载。客户端提供的 `space-id` 应固定 embedding 模型 revision、维度、距离和前处理；本运行器使用 cosine 且不添加 document/query 前缀。

本机已安装并启动 Ollama 0.40.16，准备了 `qwen2.5:7b` 与 `nomic-embed-text`（768维）。已完成双方首段对话419条原文、20题真实模型比较：均20题完成，EM 5%、token F1 24.17%，召回来源与答案逐题相同。这是原文基线辅助成绩，不是全量或官方 judge 结果。详见 [本次对比记录](results/paired.ollama-raw-20-20261115.md)。本机固定digest和空间参数保存在被忽略的 `.gomemory/ollama.env`。

Python 侧需要本地 Mem0 OSS 的运行依赖与 `ollama` Python 包。运行器在加载 SDK 前检查可选 spaCy 依赖：如果未安装 spaCy，使用 Mem0 原有的文本 fallback；如果已安装 spaCy，则要求 `en_core_web_sm` 已作为包安装且能被 `spacy.load` 本地加载，否则提前报错，要求使用者预装兼容模型。检查不调用 `spacy.cli.download`。仅关闭 BM25 不能避免该路径，因为本地 Mem0 的原文写入仍会调用词形处理。

用自行选择的隔离环境安装 SDK，例如：

```sh
python3 -m venv benchmarks/results/mem0-env
. benchmarks/results/mem0-env/bin/activate
python3 -m pip install -e ../mem0 ollama
```

上述是接入环境的手动命令，运行器本身不会执行它们。源码通过 `--mem0-source ../mem0` 指定，报告分别记录源码声明版本、安装包版本和 `memory/main.py` SHA-256；避免将系统安装版本误当成本地源码。每次运行使用独立的 Qdrant、SQLite 和 SDK 状态目录；没有任何重置旧数据的动作。

## 同一组原文语义基线

下面变量需替换成自己的已安装模型和固定空间值。维度应与实际 embedding 模型输出一致，两边都会校验。默认先完整写入第一段对话，再测该对话的前 20 题；不是只写入证据。顺序使用转换后语料的 session 顺序。

```sh
CHAT_MODEL='your-installed-chat-model'
EMBED_MODEL='your-installed-embedding-model'
SPACE_ID='your-embedding-revision:cosine:no-prefix'
EMBED_DIMS=768

go run ./benchmarks/cmd/locomo \
  -host http://127.0.0.1:11434 \
  -chat-model "$CHAT_MODEL" -embedding-model "$EMBED_MODEL" \
  -space-id "$SPACE_ID" -dimensions "$EMBED_DIMS" \
  -conversations 1 -max-questions 20 -top-k 10 -context-chars 12000 \
  -output benchmarks/results/gomemory.raw.answers.jsonl

python3 benchmarks/run_mem0.py \
  --mem0-source ../mem0 --host http://127.0.0.1:11434 \
  --chat-model "$CHAT_MODEL" --embedding-model "$EMBED_MODEL" \
  --space-id "$SPACE_ID" --dimensions "$EMBED_DIMS" \
  --conversations 1 --max-questions 20 --top-k 10 --context-chars 12000 \
  --output benchmarks/results/mem0.raw.answers.jsonl
```

`EMBED_DIMS=768` 只是配置示例，不表示客户端能把任意模型转换为此维度。完整运行改为两边均 `conversations=10`、`max-questions=1540`。Go 的 `-timeout 2m` 控制每次请求；Python 的 `--timeout 120` 控制标准库预检、embedding 和回答 HTTP 请求，事实模式中 Mem0 SDK 自身的 LLM 超时仍由其 provider 决定。

Go 原文模式使用同步 embedding、CAS 提交和内存精确 cosine 检索。Mem0 原文模式使用 `infer=False`、相同逐条输入和本地 Qdrant，调用新版 `search(query, filters={user_id}, top_k, rerank=False, threshold=0.0)`。两边不是同一个索引实现；不能据此把耗时差异归因于 Go/Python 语言。

本地 Mem0 原生 Ollama embedding provider 会省略 `truncate`，因此本运行器在 SDK 构造后、首次写入前，将**当前实例的 `embedding_model`** 替换为只用于基准的标准库 HTTP 包装器，保留原 provider 的 `config`，不修改 Mem0 源码。文档、查询、更新及 batch 路径均使用同一个 Ollama 模型，每次请求只有一个输入，document/query 前缀均为空，并显式设置 **`truncate:false`**，与 Go 适配器一致。超长输入或模型服务错误直接失败，不裁剪、不降级重试；每个返回向量都校验批次数、维度、有限 float32 数值及非零 cosine 向量。报告的 `embedding_transport` 明确记录这一替换及是否已经完成安装，避免将基准传输行为误称为未修改的 Mem0 provider 默认行为。

为避免可选 fastembed/BM25 隐式下载，Python 运行器针对本地 SDK 已核实的 `_bm25_encoder=False` 状态关闭 BM25，并调用 `_get_bm25_encoder()` 核验已关闭；遇到不兼容版本直接失败。spaCy 的独立检查在 SDK 构造前完成，结果写入 `dependency_preflight`；这一步还防止原文写入及 entity 路径尝试下载语言模型。没有修改 Mem0 源码。报告明确标记 **BM25 关闭、Mem0 原生 dense + entity ranking、基准 embedding 传输包装器**，这仍与 Go 的精确 cosine 排序有策略差异。设置 `MEM0_TELEMETRY=false` 后才加载 SDK。

两边答案生成使用完全相同的 system 提示词、记忆块格式、Ollama chat 模型、temperature=0 和 stream=false。上下文按 **Unicode 字符数**统一截断（包括编号和换行），是明确的字符预算，不是 token 预算。此次辅助运行器没有 tokenizer；不能把字符预算报告成 token 成本。模型原生上下文窗口仍需足够大，正式评测应再固定目标模型兼容的 tokenizer/上下文窗口。

源文件可包含 gold `answer/evidence` 供评分使用，但写入、检索与答案生成只接触白名单字段。Go 问题运行结构不声明答案与证据字段；Python 逐项传入 `question` 字符串。两边都有回归测试核验请求中没有标签泄漏。

## 远端 OpenAI 兼容聊天、本地向量

Go 运行器通过显式参数选择远端聊天：事实提取与最终回答均使用该服务，embedding 始终使用 `-host` 指定的本地 Ollama。仍按原来的逐条事实提取、append-only Resolver、来源验证及精确 cosine 检索流程运行；不加载跨消息上下文、不隐式重试或降级。

先在当前 shell 安全设置并导出 `OPENAI_API_KEY`；不将密钥放进命令行、源码或报告。API base URL 必须包含服务要求的版本前缀（例如 `/v1`），`CHAT_BASE_URL` 由使用者配置：

```sh
. .gomemory/ollama.env
go run ./benchmarks/cmd/locomo \
  -facts -chat-provider openai -chat-base-url "$CHAT_BASE_URL" \
  -chat-api-key-env OPENAI_API_KEY -chat-model auto \
  -chat-structured-output json_schema \
  -host "$OLLAMA_HOST" -embedding-model "$EMBED_MODEL" \
  -space-id "$SPACE_ID" -dimensions "$EMBED_DIMS" \
  -conversations 1 -max-questions 20 -top-k 10 -context-chars 12000 \
  -timeout 2m -output benchmarks/results/gomemory.openai-facts.answers.jsonl
```

`-chat-api-key-env` 默认为 `OPENAI_API_KEY`，只接受环境变量名称；运行器不保存密钥。若服务仅支持 JSON mode，先独立验证兼容性，再显式选择 `-chat-structured-output json_object`；默认 `json_schema`，失败不会自动切换。去掉 `-facts` 可运行原文向量模式，仅答案调用远端聊天。离线模式与远端配置同时指定会提前报错。

报告新增 `chat_provider`、`chat_base_url`、`chat_structured_output`；`host` 仍指本地 Ollama，模型 digest 只核验本地 embedding，不假造远端 `auto` 所解析模型的版本。此时与此前本地聊天的实验是模型替换比较，不能作为同模型的框架对比。真实远端服务可处理发送的公开对话与问题，数据许可证仍适用。

## 固定题集后比较

两边会各自额外保存 `<output>.questions.jsonl`，即本次按同样规则选中的完整评分题集，并在报告中记录选择的 question IDs。只跑 20 题时，用此子集作固定分母，不要对 1,540 题总表只提交 20 题后误读分数。

先核对两份报告的 question IDs、数据 SHA、模型 digest、空间、top-k 和字符预算相同，再执行：

```sh
python3 benchmarks/compare.py \
  --questions benchmarks/results/gomemory.raw.answers.jsonl.questions.jsonl \
  --gomemory benchmarks/results/gomemory.raw.answers.jsonl \
  --mem0 benchmarks/results/mem0.raw.answers.jsonl \
  --output benchmarks/results/raw.paired-report.json
```

生成答案逐行 flush，格式为 `{"question_id":"...","hypothesis":"..."}`。报告保留写入/查询/答案生成耗时、已确认记录、检索来源 ID 和失败。评分是 README 中说明的辅助 EM/token F1；正式结论仍需要双方共用固定 judge。本机已完成上文链接的20题原文基线对比。首次事实实验中Go在第361条输入来源验证失败，记录见 [首次事实实验](results/facts-pair-20261115-190706-98fee6eb.md)。修复生成schema后，Go已重跑完成419条输入、647条事实、20题；与保存的同配置Mem0结果相比，双方EM均5%，token F1分别16.23%和11.85%。详见 [修复后成对结果](results/paired.ollama-facts-fixed-20-20261115.md)。Mem0对照仍含2次SDK内部解析错误。全量尚未运行。

另已完成指定OpenAI兼容接口模型 `auto` 的gomemory事实实验，向量仍为本地nomic-embed-text：419条输入、590条事实、20题，EM 5%、token F1 30.76%。见 [远端auto实验](results/gomemory.openai-auto-schema-facts-20261115-234455-3b704b04.md)。该实验更换了提取/回答模型，并在提示词中明确输出schema，不能与此前本地模型Mem0结果作同模型框架比较；底层auto模型版本未知。

## 事实模式另列实验

两边分别加 `-facts` / `--facts` 并换新输出路径。Go 使用 Ollama 提取与 append-only Resolver，**不自动合并冲突、更新旧事实**。核验本地 Mem0 2.2.1 后，其实际 infer=True 分支是 V3 上下文感知增量提取、hash 去重和新增：读取已有 top10 记忆及最近10条消息，不运行旧版 memory UPDATE/DELETE。现有运行器的 extraction/update 标签较宽泛，实际策略以源码和运行诊断为准。本机未安装 spaCy，实体提取返回空列表；BM25 按既定配置禁用。它们属于不同策略的端到端比较，不能假定相同模型意味着算法相同。

本次运行及单系统辅助评分见 [事实实验记录](results/facts-pair-20261115-190706-98fee6eb.md)。Go 未进入问答，不将空输出误作完整质量零分；Mem0 的 completed 也不能掩盖 SDK 内部吞掉的2次 JSON 解析错误。

## 运行器测试

```sh
go test ./benchmarks/cmd/locomo
go test -race ./benchmarks/cmd/locomo
go vet ./benchmarks/cmd/locomo
python3 -m unittest discover -s benchmarks/cmd/locomo -p 'test_*.py'
```

这些测试使用临时目录和 HTTP 模拟服务，不需要真实模型或 Mem0 SDK。Python 当前 13 个测试覆盖 spaCy 缺失/模型缺失/本地可加载状态、预检在 SDK 构造前停止且不调用下载器、文档与查询长输入完整发送 `truncate:false`、HTTP/服务错误原样失败、向量结构及数值校验，以及标签隔离。
