# 层内处理与能力接口

这些接口不指定模型服务、数据库、驱动或物理表结构。使用者可以自行实现、包装现有 SDK 或业务服务；核心能力通过参数注入，无全局注册或隐式连接。需要默认本地持久化时，可显式使用 [gomemory/local](../local/README.md)，由其管理 SQLite 与模型组合；也可单独注入 [SQLite 适配器](../adapters/sqlite/README.md)。

接口实现必须支持并发调用、响应 context；输入只读，返回值由调用方持有，返回后实现不得继续修改。Scope 来源由宿主鉴权，接口不构成不可信代码沙箱。

## 能力清单

| 包 | 接口 | 职责 |
| --- | --- | --- |
| embedding | Embedder | 批量文档/查询向量化，固定模型空间 |
| extract | Extractor | 带角色和来源的消息转换为 Draft 候选 |
| consolidate | Summarizer | 摘要内容及支撑它的来源快照 |
| resolve | Resolver | 候选和已有记录转换为 ChangeSet，不直接写存储 |
| store | Reader / Repository | 权威记录读取 / 基础创建与列表 |
| store | Committer / AtomicCommitter | 可部分成功的 CAS 提交 / 可选原子提交 |
| store | OperationReader | 可选的持久操作结果查询 |
| store | Scanner / DependencyReader | 可选分页 / 派生记忆依赖查询 |
| store | Eraser | 可选物理擦除，区别于逻辑遗忘 |
| store | VectorSearcher / VectorWriter | 向量索引查询 / 版本单调更新 |
| store | TextSearcher / TextWriter | 独立全文／BM25 查询及版本化文档索引维护 |
| write | ContextLoader / Preparer | 加载上下文 / 提取、摘要等候选准备 |
| write | Processor / Indexer | 层内写入流程 / 提交后索引 |
| read | QueryPreparer / ContextReader | 查询改写扩展 / 召回到上下文的流程接口 |
| rank | Fuser / Reranker | 多路融合 / 重排，保留输入快照 |
| pack | TokenCounter / Builder | 模型兼容 Token 计数 / 结构化上下文组装 |

Repository 保持原来的 Create/Get/List 方法，不要求实现其他能力。更新、事务、向量索引可以由不同对象实现。模型接口也不要求所有层全部配置。

## 新的数据契约

- Draft：未提交的内容、类型、属性、时间和来源；不含可由模型指定的授权 Scope 或已提交版本。
- VersionedRef：MemoryRef + 非零 Version，固定使用的来源快照。
- ChangeSet：宿主操作 ID、单一目标 Partition、变更列表、来源版本前置条件。
- Change：create / replace / supersede / forget。create 要求目标不存在；其他变更要求 ExpectedVersion 精确匹配。
- CommitResult：逐项 applied / rejected / unknown；结果顺序与输入一致。ProcessingResult.CommitAttempted 明确区分“提交前失败”与“已尝试提交但确认未知”。
- IndexReceipt：not_requested / pending / searchable / failed / unknown，与提交回执分离。
- store.Hit：索引中的版本引用和原始分数，正文从 Reader 回查。
- rank.RankedCandidate：输入快照及当前结果集内部的排序分数。
- pack.Bundle：上下文条目、可选摘要、来源和完整输出 Token 数，不隐式指定模型指令角色。

Draft.Validate、VersionedRef.Validate、ChangeSet.Validate、CommitResult.ValidateFor 和 IndexReceipt.ValidateFor 提供结构校验；结构正确不证明模型语义准确或外部服务确实完成持久化。

## 写入如何接起来

~~~text
write.To / Route / Sequence / Parallel
    -> Writer（write.BindProcessor）
    -> Processor（write.NewProcessor）
         -> 可选 ContextLoader
         -> Preparer（write.Extracting / write.Summarizing / 自定义）
         -> Resolver
         -> ChangeSet 校验
         -> Committer
         -> 可选 Indexer（write.NewVectorIndexer / 自定义）
              -> Embedder（document）
              -> VectorWriter
~~~

write.NewProcessor 是阶段顺序执行的适配器，不包含事实提取算法、冲突策略或数据库实现。它与层间 Sequence 不同：前一阶段的结果会传给下一阶段。

~~~go
preparer, err := write.Extracting(myExtractor, "提取可复用事实并保留来源")
indexer, err := write.NewVectorIndexer(write.VectorIndexConfig{
    Embedder: myEmbedder,
    Space:    pinnedSpace,
    Writer:   myVectorWriter,
})
processor, err := write.NewProcessor(write.ProcessingConfig{
    Loader:    myContextLoader, // 可选
    Preparer:  preparer,
    Resolver:  myResolver,
    Committer: myCommitter,
    Indexer:   indexer, // 可选
})
writer, err := write.BindProcessor(processor, myOperationIDFunction)
// 将 writer 注入 LayerSpec.Writer；生产代码需处理每一步 err。
~~~

需要摘要层时，用 write.Summarizing(mySummarizer, budget, instructions) 替换 Preparer；不要求向量模型或向量存储。

来源允许集合来自请求 Sources、已加载记录本身的版本引用及其来源。提取或解析结果中不存在于此集合的来源会被拒绝。源记忆必须保留版本，并出现在 ChangeSet.Preconditions 中；目标分区和操作 ID 不能被 Resolver 改写。ContextLoader 的 Existing 仅包含目标分区；同 Scope 的跨层来源可以由宿主在请求 Sources 中明确提供，摘要模型接口也可独立用于跨层整理。

提交前做结构与范围校验，源版本及目标 CAS 必须由 Committer 原子检查，不能用 Get 后 Write 假装原子性。Committer 不保证跨变更事务；有此需求时单独使用 AtomicCommitter，当前默认流程不自动选择事务能力。

Resolver 没有变更时不调用 Committer。已有提交不会因后续索引失败而回滚。完整回执可直接通过 Processor.Process 获取；绑定为 Writer 后，成功记录放入 WriteResult.Memories，失败细节通过 errors.As(err, *ProcessingError) 获取。未知或畸形提交回执不能计作已确认的写入。

OperationID 是关联标识，不自动提供持久幂等。宿主决定如何生成、保存和核对；本库不隐式重试。

## 向量模型与索引匹配

Space 包含不可变 ID、Dimensions、Metric。模型版本、预处理或影响向量的配置变化都必须生成新的空间 ID；仅维度相同不代表兼容。宿主可以通过 Embedder.Space(ctx) 获取元信息，再把选定空间固定到读写配置。

- 写入使用 PurposeDocument，读取使用 PurposeQuery。
- Embed 必须返回与输入一一对应的完整批次。
- ValidateFor 检查空间、向量数量、维度、NaN/Inf。
- VectorWriter 的同版本重复投递必须幂等，低版本不能覆盖高版本；remove 保留版本水位，避免旧任务复活记录。
- searchable 回执必须覆盖所有提交快照，且详细回执不能同时报告 rejected/unknown。
- VectorWriter 的 applied 表示该索引已可查询。异步投递通过宿主 Indexer 返回 pending，但必须有可靠的投递责任，不能把内存中尚未处理的任务冒充持久接受。
- 模型或索引错误不意味着权威记忆写入失败，两类回执分别处理。索引未知确认使用 ErrIndexOutcomeUnknown，普通拒绝使用 ErrIndexRejected，只有明确的版本冲突才归类 ErrConflict。

## 读取如何接起来

~~~text
read.From / Parallel / Fallback
    -> Retriever（可选 retrieve.NewHybrid）
         -> 向量：retrieve.NewSemantic，固定空间并回查版本
         -> 文本：retrieve.NewBM25 或 retrieve.NewText
         -> Fuser：rank.NewRRF 或注入实现
         -> 可选 Reranker：cross-encoder / rank.NewLLM / 注入实现
         -> 最终输出 Limit
    -> Engine.Recall 最终过滤
    -> ContextReader / Builder / 可选 Summarizer / TokenCounter
    -> Bundle
~~~

retrieve.NewSemantic 是模型与索引的连接适配器；调用方仍提供所有实现。它按索引顺序召回，保留原始分数。余弦/点积相似度与欧氏距离方向不同，不能直接相加。SearchLimit 用于回查前多取候选；陈旧、缺失、失效记录被排除后，最终结果可能少于 Limit，不会无限翻页补足。

读取遇到外部服务错误时保留有效部分候选与原始错误；跨范围索引命中不会发起权威回查；索引版本和权威版本不同时跳过，不能用新正文替换旧向量参与的搜索结果。

ContextReader 是独立的可选处理接口，不改变现有 Engine.Recall 返回类型。多路融合和重排使用 retrieve.NewHybrid，在通道候选仍完整时执行，再由 Engine 过滤和截断。examples/capabilities/wiring.go 的后处理示例仅重排已召回结果，无法恢复组合器已丢弃的通道命中。库提供 rank.NewRRF、rank.NewLLM 和可选 cross-encoder HTTP 适配器；TokenCounter 和 Builder 仍可注入。可运行的四层组合和真实 tokenizer 接入见 [examples/layered](../examples/layered/README.md)。可选 [OpenAI](../adapters/openai/README.md) 和 [Ollama](../adapters/local/README.md) 适配器沿用现有模型接口。

## 联合记忆上下文

`read.NewLayeredContext` 实现现有 ContextReader，将多个明确绑定的 Scope/Layer 输入按配置顺序组装。支持近期消息、程序层条件选择、事实来源的一跳精确版本回查、来源 ID/Role 校验、重复原文合并，以及候选与证据成组的 token 预算。缺少支撑的严格事实不进入 Bundle；错误和其他有效部分结果一并返回。

`pack.Item.Metadata` 保留 Section、Kind、来源状态、时间与属性；`pack.RenderContext` 将 Bundle 输出为纯 JSON 数据，并用同一份完整文本计数。ContextResult.Omissions 仅用于诊断，不进入模型输入。时间和来源结构不会自动证明事实正确，也不提供跨服务事务快照。

具体授权、预算、部分结果处理和接入示例见 [联合上下文文档](context.md)。没有新增 interface；普通 Engine.Recall 与单层 Builder 的契约保持不变。

## 独立全文／BM25 API

全文召回通过 store.TextSearcher 注入，文档索引维护通过独立可选的 store.TextWriter 注入。两者可由同一对象或不同服务实现；不要求 Repository 或向量索引实现它们。分词器、BM25 k1/b、语料统计与后端配置由实现方决定，TextQuery 不隐式选择算法。另外提供 retrieve.NewBM25 扫描式参考算法，不隐式创建持久全文索引。

~~~go
// 独立构造；不自动注册层或选择组合方式。
textRetriever, err := retrieve.NewText(retrieve.TextConfig{
    Index:       myTextSearcher,
    Reader:      myRecords,
    SearchLimit: 50,
})
// 调用方处理 err，然后按需调用 Retrieve 或注入 LayerSpec.Retriever。
textIndexer, err := write.NewTextIndexer(write.TextIndexConfig{
    Writer: myTextWriter,
})
// 调用方处理 err，然后独立调用 Index 或注入 ProcessingConfig.Indexer。
~~~

- TextBatch.Validate 检查非空操作 ID、精确 Partition、非零版本、重复引用、upsert 原文和无正文的 remove；实现方必须在 I/O 前校验整个批次。
- TextWriter 按版本单调更新，同版本同操作同内容重放幂等；删除保留版本水位，旧任务不能复活已删除文档。逐项 IndexResult 的顺序与输入一致，applied 表示该索引已可查询。
- TextIndexer 将 active 快照映射为 upsert，将 deleted/superseded 快照映射为 remove；不调用模型。提交与索引分别报告，索引失败不回滚正文。过期内容由读取可见性校验过滤，不自动调度清理。
- TextRetriever 要求非空查询，保留后端 best-first 顺序与原始分数，Channel 为 text。它回查权威 Ref/Version 并过滤失效快照，跨 Scope/Layer 的命中不会发起 Get。SearchLimit 只控制回查前候选数，过滤后不自动补页。部分有效结果与原始错误、取消原因一并返回。
- 向量召回、全文召回、Fuser、Reranker、Builder 都是独立能力；宿主选择阶段和预算，不预设混合检索或修改现有默认组合。需要跨通道融合时，在各通道候选仍完整时调用 Fuser，再应用最终输出上限；现有 read 组合器按 Ref 去重，Engine.Recall 会按 Query.Limit 截断，事后分组无法恢复已丢失的通道排名。

## 复用现有接口的具体实现

本次扩展没有增加 interface 类型。所有实现可替换，Engine 和 LayerSpec 的构造方式保持不变。

- `retrieve.NewBM25(BM25Config{Repository: records})` 同时实现 Retriever 和 TextSearcher：按精确分区扫描可见正文，默认 k1=1.2、b=.75，Unicode 字母/数字分词，英语 Porter 词干化并过滤停用词，保留否定词。非 ASCII token 不套用英语词干化。DisableStemming / KeepStopWords 用于独立消融；B 零值表示默认 .75。它不是独立的持久全文索引。
- `rank.NewRRF(RRFConfig{Constant: 60, Weights: ...})` 实现 Fuser：只融合各通道的名次，不直接相加原始分数；同路重复引用只计一次，冲突快照被排除并返回错误。
- `retrieve.NewHybrid(HybridConfig{Vector: vector, Text: lexical, Fuser: fuser, Reranker: reranker, CandidateLimit: 50, FusionLimit: 50})` 实现 Retriever：每路独立预算、融合、可选重排，然后应用最终 Limit。输入输出校验精确 Scope/Layer、快照、版本和有限分数，保留部分结果和取消原因。取消前尚未融合的有效结果会标记 hybrid-unfused，不冒充融合分数。
- `rank.NewLLM(LLMConfig{Score: scoreFunc, BatchSize: 8})` 实现 Reranker：按 query-document 相关性分批打分，严格校验每个局部索引恰好一个 0..10 分数，稳定排序后截断。不同批次的模型分数可能校准不一致，必须用评测判断收益。
- `adapters/rerank.New(Config{BaseURL: localURL, Model: modelID})` 实现 Reranker，连接本地 cross-encoder。可选 Python 服务启动时仅加载已缓存权重，query-document pair 默认截断至 512 tokens。依赖、模型 revision、设备和截断策略见其 README。库不默默回退；评测在开始前显式固定 cross-encoder 或 LLM，并记录失败原因。

`resolve.NewModel(ModelConfig{Decide: modelCall})` 实现 Resolver，输入包含新候选和已有事实快照。模型返回每个候选的 ADD / UPDATE / DELETE / NOOP，使用输入索引选择目标；Go 分配新 ID、绑定原 Scope/Partition 和 ExpectedVersion。所有参与决策的已有版本进入前置条件，DELETE 为逻辑删除，NOOP 不提交。UPDATE 保留未显式替换的有效时间和属性，TTL 取新旧最早期限；保留真实来源，避免目标自引用。模型错误、非法结果和 CAS 冲突直接返回，不盲目重试。事件时间正确传入和语义判断仍需宿主与模型负责。

四层组合见 examples/layered：工作层使用注入 TokenCounter 对完整示例序列化格式计数，并通过 Summarizer 压缩旧消息；情景层保存原文和事件属性；语义层连接 Extractor、Model Resolver、Committer 与索引；程序层存取流程文本而不执行代码。各层可独立替换，user/session/agent 均为明确的精确 Scope，无隐式跨 Scope 读取。

## 摘要的两种用途

持久摘要经 Preparer -> Resolver -> Committer 写入，保留来源版本，并由宿主用 DependencyReader 等能力跟踪失效。上下文摘要由 Builder 使用 Summarizer 生成，默认仅服务当前请求，不自动回写。

Summarizer 输出只能引用输入提供的来源，不能替换为“最新版本”。结构契约无法证明事实正确。MaxOutputTokens 是摘要预算，最终 Bundle 的预算还必须包含引用、摘要、分隔符等全部格式开销；下游改动格式后需要重新计数。

ChangeForget 只产生逻辑删除；Eraser 的 Complete 仅表示该实现负责的擦除域已完成，不代表所有外部索引、缓存、派生摘要、备份都已清除。跨系统传播由宿主明确处理。

## 验证与边界

examples/capabilities 是依赖注入的可编译示例包，不使用虚假的模型/数据库成功实现，不是开箱即用的模型服务。另提供可选 OpenAI/兼容服务和 Ollama HTTP 适配器、内存 CAS/精确向量索引、只追加 Resolver 和本地组合；真实服务、模型与认证由宿主准备。可选 resolve.NewModel 提供四类事实维护决策；模型、业务策略、其他服务接入、持久幂等、后台任务和依赖失效传播由宿主按需提供。

~~~sh
go test ./...
go test -race ./...
go vet ./...
~~~
