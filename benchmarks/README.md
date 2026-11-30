# 公共数据集与 Mem0 对比

首轮使用 LoCoMo-10；第二轮计划使用 LongMemEval cleaned S。本目录提供标准库 Python 数据转换和成对答案评分工具。已完成本地 Ollama 下双方首段对话20题的原文基线：均完成419条写入、20题回答，EM 5%、token F1 24.17%，逐题召回及答案相同。详见 [真实运行记录](results/paired.ollama-raw-20-20261115.md)；这不是全量、事实提取或官方 judge 结果。

## 已落地数据

LoCoMo 来源为 [Snap Research 官方仓库](https://github.com/snap-research/LoCoMo)。固定来源 revision、原文件 SHA-256、类别数量见 `datasets.json`。当前文件为 2,805,274 bytes，实数统计为 10 段对话、272 个会话、5,882 条发言、1,986 道问题。

| 类别 | 含义 | 题数 | 默认评分 |
| --- | --- | ---: | --- |
| 1 | 多跳 | 282 | 是 |
| 2 | 时间推理 | 321 | 是 |
| 3 | 开放领域 | 96 | 是 |
| 4 | 单跳 | 841 | 是 |
| 5 | 对抗问题 | 446 | 否 |

默认 1–4 类合计 **1,540 题**，与当前 Mem0 评测脚本的类别选择一致。类别 5 的 `adversarial_answer` 是诱导错误答案，不能作为正确答案；部分题没有 `answer`。若要测它们，应单独定义拒答评分。

源仓库 `LICENSE.txt` 为 **CC BY-NC 4.0**，须保留署名并遵守非商业条件。下载的来源、派生数据和模型结果分别位于被忽略的 `sources/`、`data/`、`results/`，不随本库源代码重新发布。

## 准备与复现

以下命令在 `gomemory/` 运行。已有本地来源克隆时无需联网。新环境可以克隆官方仓库，切换到 `datasets.json` 中固定的 revision：

```sh
git clone https://github.com/snap-research/LoCoMo.git benchmarks/sources/locomo
git -C benchmarks/sources/locomo checkout 3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376
python3 benchmarks/prepare.py
python3 -m unittest discover -s benchmarks -p "test_*.py"
```

生成文件：

- `data/locomo.corpus.jsonl`：仅由 conversation 中的发言构造，按 session 数字顺序、会话内原顺序排列。字段为 `conversation_id`、`session_id`、`turn_id`、`timestamp`、`speaker`、`content`。`content` 统一包含原始日期、说话人、正文和已有 `blip_caption`；不会访问图片链接。
- `data/locomo.questions.jsonl`：字段为 `conversation_id`、`question_id`、`question`、`answer`、`category`、`evidence`。ID 为 `<sample_id>:qa:<原 qa 索引，至少四位>`，例如 `conv-26:qa:0000`。过滤类别不会重新编号。数值答案转换为字符串。
- `data/locomo.manifest.json`：实际读取文件的 SHA-256、字节数、所在 Git revision、统计和输出文件 SHA-256。

语料不包含 `qa`、答案、证据、生成的 observation、session_summary 或标注的 event_summary。写入和检索只能接触语料、当前问题及其对话标识；评分器才读取答案与证据。不要把整个原始 JSON 作为待记忆内容。

需要保留类别 5 时使用不同输出目录，避免覆盖默认问题集：

```sh
python3 benchmarks/prepare.py --include-adversarial --output-dir benchmarks/data/locomo-with-adversarial
```

未提供答案的类别 5 输出 `answer: null`，不会复制诱导错误答案；`compare.py` 始终从常规 EM/F1 中排除类别 5。

## 双方结果格式与离线评分

两边各输出一个 JSONL，每行至少有以下字段，可附加延迟、召回内容等诊断字段：

```json
{"question_id":"conv-26:qa:0000","hypothesis":"7 May 2023"}
```

评分：

```sh
python3 benchmarks/compare.py \
  --questions benchmarks/data/locomo.questions.jsonl \
  --gomemory benchmarks/results/gomemory.answers.jsonl \
  --mem0 benchmarks/results/mem0.answers.jsonl \
  --output benchmarks/results/paired-report.json
```

工具报告整体和分类 EM、token F1、缺失数、逐题分数及成对胜负；分数范围为 0–1。固定使用问题文件中 1–4 类的全部题目作为分母，双方缺失答案均计 0。重复输出 ID、未知 ID、重复问题 ID 或无效答案格式会报错，不能静默缩小分母。若只跑预检子集，应先为双方固定同一份子集问题文件，并在报告中明确题数。

这是**通用归一化 EM/token-F1 健全性检查**：大小写归一化、去 ASCII 标点和英文冠词、空白切词后匹配。它不是 LoCoMo 官方评分，也不是 Mem0 的 LLM judge。多跳题的逗号列表、时间格式、同义表达可能得到保守分数。正式质量结论应另用相同版本的官方或固定 LLM judge，保留逐题判定，并同时报告这些便宜的辅助指标。

## 公平对比条件

先固定两条独立实验路线，再分别报告结果：

1. **原文语义检索基线**：两边按相同粒度写入同一语料，Mem0 使用 `infer=False`，不启用事实提取；两边固定同一 embedding 模型 revision、维度和前处理。
2. **事实记忆流程**：Mem0 使用 `infer=True`；gomemory 使用提取、Resolver、提交和索引流程。本地 Mem0 2.2.1 实际为结合已有记忆及最近消息的增量提取、hash 去重和新增，不应套用旧版 UPDATE/DELETE 说明。相同模型不代表策略相同，报告中必须列出提取提示词、更新/去重规则和上下文加载方式。[首次事实实验](results/facts-pair-20261115-190706-98fee6eb.md) 中 Go 在写入阶段失败；修复后已重跑完整419条输入和20题，双方EM均5%，Go与Mem0的token F1分别16.23%和11.85%，见 [修复后成对结果](results/paired.ollama-facts-fixed-20-20261115.md)。Mem0使用先前保留的同配置结果，含2次内部解析错误；这是小样本辅助评分，非官方judge。

两条路线均需固定对话隔离、写入顺序、时间文本、top-k、答案生成模型及提示词、上下文 token 预算、生成参数和 judge。相同 top-k 不能保证相同上下文长度。统一 tokenizer 和渲染格式后计预算；不要把字符数当 token。两边都应记录失败和缺失，分别报告写入/检索/回答延迟、模型用量以及所用硬件和冷/热启动条件。

Mem0 的 OSS 与 Cloud 分开比较。公开仓库当前展示的 LoCoMo 92.5% 是 Platform 的特定配置结果，不能替代本地 OSS 的实际运行结果；当前本地 SDK、公开评测服务器镜像和论文版本也可能不同。记录本地源码版本和运行配置，不使用默认模型名来推断运行配置一致。

本地 Mem0 的 `evaluation/` 原先是未初始化的子模块。本目录另有官方 [memory-benchmarks](https://github.com/mem0ai/memory-benchmarks) 来源克隆，只用于核验数据处理与评测口径，未执行其模型评测。其依赖、服务器和 LLM judge 需单独配置；运行前检查是否存在 `.env` 覆盖配置。

## 第二阶段：LongMemEval

[LongMemEval 官方仓库](https://github.com/xiaowu0162/LongMemEval) 和 [cleaned 数据集](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned) 提供 500 道问题，覆盖单会话、偏好、跨会话、时间推理、知识更新和拒答。推荐先固定 `longmemeval_s_cleaned.json` 的具体版本，后续再测更长历史；本次未下载或转换它。

`longmemeval_oracle` 只含证据会话，可用于分析答案生成器的上限，不能作为实际长历史记忆检索主成绩。检索指标需使用原始来源映射：LongMemEval 的 session IDs/`has_answer` 和 LoCoMo 的 `dia_id`。抽取后的记忆若不能可靠映射回来源，应报告检索指标不可用，不能把文本包含答案的比例冒充 evidence recall。

## 原文＋混合＋BGE＋图关联

使用 `-retrieval hybrid-graph-rerank` 只运行当前图版本。先完整写入原文，再从同一分区构图：同会话相邻消息、每条记忆的前三条 BM25 内容关联，以及存在时的精确来源引用。构图只读取语料，不接触题目、答案或标注证据。关系类型是开放字符串，由宿主定义语义；框架不限定人物、职业或其他业务实体。内容关联表示可进一步检索的联系，不等于身份或因果证明。

当前 v8 查询流程为向量＋BM25 各 50 条 → RRF 保留候选并集（最多 100 条）→ BGE 按原问题重排 → 本地 Qwen 从前 3 条原文提出最多 2 个、每个至多 160 字符的缺失事实短查询。每次补查独立使用自己的查询做混合检索和 BGE 重排，并将候选硬封顶为 50 条。原问题与补查按 2:1 权重做 RRF；补查首条不在原候选集合时保留其位置，相同新首条只占一次，无新首条则保持原候选排序。该阶段的输出继续交给 `retrieve.NewWalk`。

`Walk` 从重排后的关键命中及补查第一条命中出发，每轮批量评分完整路径，以全局 beam 选择下一轮端点；已在候选池中的节点也可继续沿边扩展。当前评测配置最多 12 个起点、每节点扫描 24 条边、整链 BGE 前最多以 query-term overlap 轻量筛到 48 个候选、每轮保留 12 个前沿节点、保留节点总数 160、检查边 1024、深度 6、遍历时间 1000 毫秒。内存图索引按版本端点预建邻接表，避免每轮扫描整个分区边表。最终排序先保留 8 条原始关键命中，其余按证据链得分选择。深度是上限，不保证每次都能走到六跳；节点、边、前沿或时间预算可能先耗尽。

回答前调用 `read.BuildEvidenceContext`：优先放入 6 条关键命中，再按链得分原子装入目标原文、必要中间节点和真实关系的类型／依据。整条链无法装入时跳过该链，继续尝试其他证据，不截断正文。当前示例最多 30 个实际上下文节点、12000 个 Unicode 字符；JSON 元数据及转义也计入字符预算，字符数不是 token 数。所有节点均回查权威正文、精确 Scope＋Layer、版本及可见性，并在打包完成时复核到期状态。派生的链文本不写回 `Memory`。

`TimeBudget` 只覆盖遍历阶段，包括链评分，不包含基础检索、规划、补查和最终回查；父 context 仍可限制整个调用。遍历子预算耗尽时返回已验证的部分结果并标记 `time_budget`，父 context 取消则返回错误。评测的检索耗时包含规划、补查、遍历、最终复核及上下文装包；总响应耗时还包括回答生成。

在 `gomemory/` 执行；本地 Ollama 模型和支持 `/score` 的 [BGE 服务](../adapters/rerank/README.md) 需提前就绪：

~~~sh
go run ./benchmarks/cmd/locomo \
  -retrieval hybrid-graph-rerank \
  -reranker crossencoder -rerank-model BAAI/bge-reranker-base \
  -chat-model qwen2.5:7b -embedding-model nomic-embed-text \
  -space-id nomic-embed-text:0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f:768:cosine:no-prefix \
  -dimensions 768 -conversations 1 -max-questions 20 \
  -candidate-limit 50 -top-k 30 -context-chars 12000 -timeout 5m \
  -output benchmarks/results/graph-current
python3 benchmarks/score_threeway.py --prefix benchmarks/results/graph-current
~~~

每次运行选择新的输出前缀，工具拒绝覆盖产物。报告绑定正文／图快照校验和、构图耗时、策略及实际模型。当前图模式要求 `rank.TextScorer`；BGE 的 `Client.Score` 使用全窗口 `/score`。只有 `rank.Reranker` 的旧 LLM 实现不能替代该能力，缺失时明确报错，不静默回退。应检查 `reranker=crossencoder`、无 `fallback_reason`，以及 `rerank_health.evidence_scoring` 中的完整覆盖策略。

库级接入组合 `graph.Build`、`Expansion`、`Walk` 和证据上下文构建器：

~~~go
// 函数体内，调用方处理 error；time 来自标准库。
// records 实现 Repository、GraphWriter、GraphReader，例如 *sqlite.Store。
// lexical 是 BM25；hybrid 是各路硬封顶 50、并集最多 100 且带 BGE 的 Hybrid。
// bge 是 *rerank.Client，同时实现 rank.Reranker 和 rank.TextScorer。
// followup 是宿主提供的混合+BGE 检索器：即使上游请求更多，也硬封顶 50 条。
// planMissing 只接收问题和前 3 条原文，返回最多 2 个缺失事实短查询。
edges, err := graph.Build(ctx, graph.BuildConfig{
    Repository: records, Related: lexical, RelatedLimit: 3,
}, partition, links)
if err != nil { return err }
if err := records.ReplaceGraph(ctx, partition, edges); err != nil { return err }
expanded, err := retrieve.NewExpansion(retrieve.ExpansionConfig{
    Base: hybrid, Search: followup, Reader: records, Plan: planMissing,
    CandidateLimit: 100, FollowupLimit: 50, SeedLimit: 3, MaxQueries: 2,
})
if err != nil { return err }
retriever, err := retrieve.NewWalk(retrieve.WalkConfig{
    Base: expanded, Reader: records, Index: records, Scorer: bge,
    CandidateLimit: 100, SeedLimit: 12, FrontierLimit: 12,
    NeighborCandidates: 24, NodeLimit: 160, EdgeLimit: 1024,
    Hops: 6, AnchorCount: 8, TimeBudget: 1500 * time.Millisecond,
})
if err != nil { return err }
req := memory.RetrieveRequest{
    Query: memory.Query{Scope: partition.Scope, Text: question, Limit: 30},
    Layer: partition.Layer,
}
result, err := retriever.RetrieveGraph(ctx, req)
if err != nil { return err }
evidence, err := read.BuildEvidenceContext(ctx, records, req, result,
    read.EvidenceContextConfig{MaxChars: 12000, MaxNodes: 30, AnchorCount: 6})
if err != nil { return err }
// 将 evidence.Text 作为数据上下文交给回答模型。
// evidence.Graph 是实际选入的完整原文、真实关系和路径；Chars 含 JSON 开销。
// retriever 也可注入 LayerSpec.Retriever，read.From 会自动传递其子图结果。
~~~

`CandidateLimit` 控制基础候选池；`NodeLimit` 包含已有候选／子图节点和新节点。`EdgeLimit` 限制实际检查边数，不等于最终返回的去重边数。`FrontierLimit` 是每轮全局上限，`NeighborCandidates` 是每个被扩展节点的扫描上限。`Walk.AnchorCount: 8` 是叶候选最终排序的保护锚点；当前回答上下文显式用 `EvidenceContext.AnchorCount: 20`，先保留前 20 个候选，再用余下节点预算装完整链。，零值可不保留排序锚点。`Expansion` 的 `SeedLimit` 控制规划输入，`MaxQueries` 限制补查次数；需要固定补查配额时仍须由 `Search` 硬封顶，不能只依赖 `FollowupLimit`。规划器不能修改授权范围或层，也不能提供记忆正文。

旧的 `retrieve.NewGraph` 接口仍可使用，其一跳默认及一／二跳配置属于旧检索策略；当前多跳流程使用 `NewWalk`。旧的可选 `Graph.Selector`／`rank.EvidenceSelector` 也保留为宿主显式选择的组件。`local` 默认配置不会自动开启图或证据链上下文。

检索器可额外实现 `memory.GraphRetriever`，旧的 `Retriever` 继续可用。`retrieve.Graph`、`retrieve.Expansion` 和 `retrieve.Walk` 均支持该能力；`read.From`、组合计划、Fallback 和 `Engine.Recall` 会传递、合并并过滤 `RecallResult.Subgraph`。

- `Nodes` 保留完整权威原文快照，包括必要起点和中间节点。
- `Edges` 保留精确端点版本、开放 `Type`、原始 `Basis` 和关联强度；From／To 保存索引中的方向，路径可反向经过它。
- `Paths` 的 `Nodes` 是有序版本引用，`Edges` 是当前子图边下标，`Query` 表示发现来源。`Rank` 非零时记录直接检索位置；`Scored` 为真时，`Score` 是整条路径按原问题的得分。直接检索可只有一个节点；补查不会被伪造成图边。
- `Traversals` 记录实际起点、检查／新增计数、评分数量、遍历耗时与预算。`Truncated / StopReasons` 区分起点、扫描、前沿、节点、边、深度及时间边界；触及边界表示不能宣称遍历完整连通分量。

最终投影保留候选所需的完整路径。返回前再次回查正文，失效中间节点及其关系／路径一起移除；最终原文仍有效时可作为孤立节点保留，并标记 `records_changed`。子图及模型得分不保证逻辑推理或答案正确性。不同调用独立持有结果，可自行序列化为 JSON。

v8 trace 中，`retrieved` 保存 Walker 最终叶候选，`subgraph` 保存检索解释，`context` 保存实际打包后的证据，`final` 按实际送入回答的节点顺序记录原文（含桥节点），`answer_user` 绑定真实提交消息。评分器回查全文、索引边、路径、范围／版本、预算及 JSON，并以实际上下文计算证据 @30 和严格 @10；没有送入回答的解释节点不算命中。相应的策略与规划提示词 SHA-256 写入 `graph_policy`，规划输入、执行查询及补查各阶段也写入 trace。

历史 v7 子图返回版本实测为 419 条原文、20 题：证据 @30 为 25/31、严格 @10 为 23/31、全证据 15/20、回答 Token F1 为 21.46%；平均检索 1.854 秒、生成 3.150 秒、总响应 5.004 秒，P95 为 6.064 秒，最长 9.352 秒。该轮回答只使用最终 Candidates，额外图节点用于解释；字符预算 12000，最多 8841 字符，没有正文截断。详见[历史 v7 评测报告](results/graph-subgraph-bge-20261128-141225-511ce623.md)、[产物核对](results/graph-subgraph-bge-20261128-141225-511ce623.audit.json)和[更早的 v6 结果](results/graph-context30-bge-20261128-123302-10d2e481.md)。v8 实测报告：419 条原文、20 题，按实际送入回答的上下文计证据 @30 为 24/31、严格 @10 为 21/31，全证据命中 15/20，Token F1 21.11%；平均检索 3.014 秒、生成 4.304 秒、总响应 7.318 秒，P95 8.389 秒，最长 8.435 秒。20/20 子图触达预算（起点、前沿及 1.5 秒遍历时间），最深实际路径 3 跳；平均上下文 30 个节点、最多 10630 字符。相对 v7 的 25/31、23/31、21.46% 和平均总响应 5.004 秒，@30 少 1 个证据，严格 @10 少 2 个，速度更慢；所以本轮代码虽已让关系链实际进入回答，质量尚未超过旧策略。另一轮把遍历提至 3 秒时走到 4～5 跳，但 @30 降至 19/31、平均总响应升至 9.332 秒，故未保留该更高时间限。详见[v8 当前评测报告](results/graph-chain-anchor20-bge-20261128-153457-46ff87be.md)、[严格产物审计](results/graph-chain-anchor20-bge-20261128-153457-46ff87be.audit.json)、[1.5秒首次尝试](results/graph-chain-walk-bge-20261128-152112-f0109048.md)和[3秒深度尝试](results/graph-chain-walk3s-bge-20261128-152914-62318b16.md)。比较跨轮按稳定原始来源 ID 对齐 419 条正文／来源和 1244 条关系；因写入使用新的内部 ID，不是相同物理快照。以上是开发集迭代，不是 held-out 或官方评估。之后在 v8 上采用 48 条完整路径评分候选预筛、内存图索引邻接表和 1 秒遍历预算的优化实测，20 题证据 @30 为 24/31、严格 @10 为 21/31，Token F1 为 20.31%；相对 anchor20 基线，两项证据命中持平，F1 低约 0.80 个百分点。平均检索 2.484 秒（快约 17.6%）、平均总响应 5.641 秒（快约 22.9%），P95 6.518 秒；图构建 80 ms。每题 48 条是整链评分上限，不是命中数；平均上下文低于 12000 字符。该折中减少了遍历时间和评分量，检索／端到端耗时下降，但回答质量指标略降；详见[速度优化评测](results/graph-prefilter48-walk1s-bge-20261128-172801-8f07c5b6.md)及[审计](results/graph-prefilter48-walk1s-bge-20261128-172801-8f07c5b6.audit.json)。

`links` 为宿主提供的 `[]graph.Link`，可表达明确实体、事件或其他业务关系并填写依据。未提供业务标识时，不会仅凭同名认定同一实体。内存使用 `graph.NewIndex()`；SQLite 保存关系，并在打开旧 schema v1 数据库时迁移到 v2。两端限定在同一 Scope＋Layer，不自动跨层扩展。图是派生索引，记忆变更后由宿主重建；旧边因版本不符无法召回，不会自动重写记忆或启动后台任务。当前全分区构图逐条扫描 BM25，面向本地小语料。
