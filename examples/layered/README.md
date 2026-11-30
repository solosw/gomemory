# 四种记忆层：仅组合已有接口

这个可运行示例用四个 `memory.LayerSpec` 组合工作、情景、语义和程序记忆，没有新增任何 interface，也没有改变 Engine 和 LayerSpec 的构造方式。全部正文、向量和工作状态保存在进程内，退出后不保留。模型、分词器和每个层的 Writer／Retriever 都由配置注入。

| 层 | 写入与读取 | 作用域 |
| --- | --- | --- |
| working | 具体 `workingMemory` 实现已有 Writer／Retriever；近期消息＋滚动摘要，完整格式计数，超过预算就压缩较早消息、保留最新消息并重新计数 | session：用户＋agent＋会话 ID |
| episodic | Raw Writer 保存完整原始文本；显式事件时间、speaker 属性、来源 ID；BM25 召回 | user |
| semantic | 精确分区 Loader → Extractor → Model Resolver → CAS 提交 → 向量索引；读取为向量＋BM25＋RRF，可注入现有 rank.Reranker | user |
| procedural | Raw Writer 保存 KindProcedure 流程文本，BM25 读取；不会执行代码或技能 | agent |

`demonstration.layers` 是四个普通 LayerSpec；`engine(layer)` 仅用现有 `write.To` 和 `read.From` 选择层。示例的 `configuration` 只引用已有的 Embedder／Extractor／Summarizer／Resolver／TokenCounter／Reranker 接口。想更换模型、存储或执行策略，可替换相应具体实现。

## 本地运行

在 gomemory 根目录执行。需要已有的 Ollama 服务及已安装的 `qwen2.5:7b`、`nomic-embed-text`；示例不会启动服务、安装依赖或下载模型。另需一个带 `tokenizers` Python 包的环境和匹配 Qwen 的本地 tokenizer.json。准备完成后的路径示例为：

~~~sh
export TOKENIZER_PYTHON="$PWD/benchmarks/results/rerank-env/bin/python"
export TOKENIZER_JSON="$PWD/.gomemory/models/qwen2.5-tokenizer/tokenizer.json"
export SPACE_ID='nomic-embed-text:0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f:768:cosine:no-prefix'

go run ./examples/layered \
  -tokenizer-python "$TOKENIZER_PYTHON" \
  -tokenizer-json "$TOKENIZER_JSON" \
  -space-id "$SPACE_ID" \
  -dimensions 768 -working-tokens 256 -context-tokens 2048
~~~

这些路径必须实际存在；示例不假定依赖已准备好。`SPACE_ID` 也必须与实际安装的向量模型版本一致，上面是本项目评测时固定的 nomic 版本，不适用于其他安装版本。`OLLAMA_HOST`、`CHAT_MODEL`、`EMBED_MODEL` 可配置服务与模型，也可用 `-host`、`-chat-model`、`-embedding-model` 指定。所有操作受 `-timeout` 控制。

示例先写两条关于 Alice 编程语言偏好的发言，再存一条 agent 的评审流程，最后读取联合记忆上下文，并单独展示会话工作状态和流程。联合上下文默认包含当前会话、相关语义事实及支撑原文；只有宿主明确传入 `-include-procedures` 才会在该上下文中检索 agent 流程。语义 Resolver 会看到以前的事实并返回 ADD／UPDATE／DELETE／NOOP 决策；输出受到实际模型影响，不宣称两条发言必然得到某个固定答案。单元测试使用严格模型响应验证更新确实保持引用并将版本从 1 改为 2。

默认 256 token 未必触发这两条短消息的压缩；可减小 `-working-tokens` 观察压缩。预算必须至少容纳最新消息及格式开销；若连最新消息也放不下，示例返回预算错误并保留先前工作状态。

## Token 预算与摘要

CLI 的 `pack.TokenCounterFunc` 通过 `exec.CommandContext` 调用本地 Python `tokenizers.Tokenizer.from_file`，对完整序列化文本执行 `encode(add_special_tokens=False)`，使用实际 token ID 数，不使用字符、单词或字节近似。路径、模型文本通过独立参数和 stdin 传递，不拼接 shell 命令。

工作状态格式为每项 `[kind] content\n`。新的联合 Bundle 使用 `pack.RenderContext` 输出规范 JSON，包含各项正文、Section、Kind、完整 Scope＋Layer＋ID 和版本、来源、记录时间、有效时间及原始属性；其中事实的证据状态单独标明，原文来源使用精确版本。`-context-tokens` 计数覆盖这份 JSON 的全部标签与结构，不包含 TokenCount 自身，避免计数循环。它与 `-working-tokens` 是两个独立预算，未包括宿主以后添加的系统消息、chat template、问题或回答预留；改变输出格式后必须重新计数。旧的单层 `contextReader` 与 `[record-id vN] content\n` 格式保留用于兼容示例测试。为使参考实现容易检查，每次计数启动独立 tokenizer 子进程，有性能开销，生产使用可注入常驻 TokenCounter。

工作层摘要仅压缩较早消息，保留最新消息原文和来源。摘要结果必须引用真实输入来源，重新计数后才能替换状态；最多两次生成摘要，避免无限压缩。模型错误、伪造来源或预算仍超限时保留旧状态。单条最新消息超预算不会被静默截断。情景原文先写入，工作压缩不会删除原文。

`jointContextReader` 通过库中的具体 `read.NewLayeredContext` 实现现有 `read.ContextReader`，不新增 interface。输入按工作 → 语义 → 情景 → 按需程序的顺序选择：工作层使用空查询取最近 4 条，保持时间顺序，在联合上下文中的独立上限为 512 token；语义与情景各取最多 5 条，流程最多 2 条。输入 Scope 由宿主固定绑定到 user／session／agent，根请求必须匹配绑定的 user Scope，不能将这个 reader 复用于另一个用户。程序开关表示宿主已选择任务相关流程，不是由记忆文本自行授权。

语义事实要求支撑证据。优先回查事实 Sources 中的 MemoryRef＋Version；外部来源 ID 通过示例 `resolveEventSources` 在精确的 user／episodic 分区中匹配原始 Source.ID＋Role。每个外部来源都必须找到唯一原文，缺失或多义会返回可检查的错误并跳过该事实，其他有效结果仍可保留；不会用相似度或关键词猜测来源。每条事实最多展开 8 条证据，只展开一跳，证据必须仍有效且版本一致。CLI 写入语义事实时还提供已确认情景记录的版本引用；写入 session 工作状态时只保留外部事件 ID，不携带用户 Scope 的跨域 MemoryRef。

事实及其必要原文按完整组进入预算；同一原文被证据回查和情景检索重复命中时去重。组超预算就跳过并继续考虑更短的候选及后续层，不只因一个长候选而停止；根查询 Limit 限制选择的根候选数，附加证据不占该名额。读取不会生成新事实、自动摘要回写或执行程序。联合 JSON 始终是模型上下文数据，宿主另行设置回答规则和系统消息。

## 隔离与一致性边界

Scope 的 OwnerType 明确为 user／session／agent，OwnerID 使用 JSON tuple 编码，避免斜线等分隔符造成身份碰撞。所有底层请求仍精确匹配 Scope＋Layer。没有空值通配、自动继承或跨 Scope 内存引用；宿主必须先鉴权。

情景和语义发言共享用户作用域；工作会话使用独立 session Scope。语义输入提供原始 Source.ID／Role 和已保存情景记录的版本引用，工作状态只传递原始 Source.ID 和 Role，不会把用户作用域中的 MemoryRef 改写成会话引用。原文事件时间也进入内容和 Attributes，避免仅使用写入接收时间推断事实发生时间。

语义 Loader 只读取目标语义分区的有效事实，现有 Model Resolver 将模型输出转换为版本校验变更。示例以具体 serialWriter 串行处理本进程的语义写入，底层仍校验 CAS；这不构成跨进程锁或持久幂等。读取使用库中的 BM25（停用词＋Porter）、RRF 和 Hybrid。可通过 configuration.Reranker 注入 cross-encoder 或 LLM 评分实现，CLI 默认不启用额外重排服务。

写入顺序由 main 显式安排：情景成功 → 语义维护 → 工作状态。后续失败不回滚已确认的情景或语义记录，不自动重试。程序层只把流程作为可检索数据保存，不调用工具或执行流程。

## LoCoMo 联合上下文数据集入口

增加数据集参数后，示例保存第一段语料对话的全部发言，再回答该对话在问题文件中的前 20 题。当前准备数据对应 conv-26 的 419 条发言。原文按文件顺序写入，不按答案或标注证据筛选；问题的 answer/evidence/category 只原样存入独立评测文件，不传入写入、检索或回答模型。

在 gomemory 根目录执行，输出前缀必须全新：

~~~sh
go run ./examples/layered \
  -host http://127.0.0.1:11434 -chat-model qwen2.5:7b -embedding-model nomic-embed-text \
  -tokenizer-python "$PWD/benchmarks/results/rerank-env/bin/python" \
  -tokenizer-json "$PWD/.gomemory/models/qwen2.5-tokenizer/tokenizer.json" \
  -space-id 'nomic-embed-text:0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f:768:cosine:no-prefix' \
  -dimensions 768 -timeout 2h \
  -dataset-corpus benchmarks/data/locomo.corpus.jsonl \
  -dataset-questions benchmarks/data/locomo.questions.jsonl \
  -dataset-output benchmarks/results/layered-dataset-NEW-PREFIX \
  -dataset-max-questions 20 -dataset-context-tokens 4096 -dataset-working-tokens 512 \
  -dataset-candidate-limit 50 -dataset-top-k 10 -dataset-existing-limit 10 \
  -dataset-evidence-limit 64 \
  -dataset-rerank-url http://127.0.0.1:8766 -dataset-rerank-model BAAI/bge-reranker-base
~~~

数据集 Resolver 的 schema 使用 action 对应的完整 anyOf object：ADD 为 null target 和非空正文，UPDATE 为已有 target 和非空正文，DELETE 为已有 target 和空正文，NOOP 为空正文及 null 或已有 target；无 Existing 时不允许 UPDATE/DELETE，无 incoming sources 时不允许 DELETE。每次恰好一个 draft_index=0，reason 长度 1..256，非空正文最多 2048 字符；逐 draft 决策和库内完整校验保留。该限制作用于模型生成，不会程序化截断、修复或重试输出。dataset HTTP transport 在响应不完整时只记录 done／done_reason／eval_count／content_bytes／prompt_bytes 元数据，不打印提示或响应正文，并将读取后的原始响应字节重新提供给严格适配器。ChatJSON 的零 budget 表示不传 num_predict，并非传 options.num_predict=0；摘要的显式 num_predict=2048 保持不变。

不使用 BGE 时省略两个 dataset-rerank 参数；指定后服务不可用直接失败，不回退为 LLM。这里只给语义层的 Hybrid 注入重排，情景层仍为 BM25。不会创建任务相关程序记忆，也不会将程序层加入模型上下文。

数据集模式独立限制 Resolver 的上下文：BM25 按当前发言从语义分区选取最多 dataset-existing-limit 条已有事实；Extractor 只接收当前消息，Resolver 仍通过 ADD/UPDATE/DELETE/NOOP 维护版本。普通两消息示例的行为不变。每条情景原文及其精确记录版本进入语义写入来源；每个 session 的工作状态独立，回答时只读取语料最后一个 session。

数据集工作摘要使用独立预算：传给既有严格 Ollama Summarize 的完整 JSON 生成预算为 2048 token，同时在提示中明确摘要正文只能使用原请求预算（工作预算 512 时为 170）。返回正文经配置的真实 tokenizer 计数，超过原预算立即失败，不截断、不重试。来源索引仍由既有适配器严格校验，最终工作状态仍必须满足完整 512-token 预算。report 的 working_summary policy 记录该策略。

可使用 `-dataset-resume <failed-prefix>` 从失败的写入阶段续跑，同时必须提供新的 `-dataset-output <new-prefix>`。其余数据、问题选择、配置、模型 digest、向量空间、tokenizer SHA 和已有策略必须一致；允许旧 decision schema 升级到上述 action-specific schema，并在新 report.resume.policy_revision 明确记录。仅支持尚未开始回答的 failed 写入快照，拒绝未知部分提交或不一致回执。

续跑用具体 `inmemory.Repository.Restore` 原样保留 RecordedAt、Version、Status、Sources 及有效期；按阶段回执恢复每个 session 最后工作状态及其顺序。派生向量由同一固定模型重新编码，不重新提取或决策。已确认阶段不重复执行；例如前 58 条完成、下一条仅 episodic 确认时，从该条 semantic 继续。旧 .writes.jsonl 的全部行（含失败行及原耗时）复制进新前缀；新 report 的 resume 记录旧 report/快照/回执 SHA、继承计数与耗时，new_write_ms 仅计本次执行阶段，write_ms 为旧累计加本次阶段。elapsed_ms 仅为本次进程耗时，旧 elapsed_ms 单独记录，索引重建包含在本次 elapsed_ms 中。

恢复逐项核验快照与确认回执、原始语料、Scope、版本及来源；已知但已更新或失效的语义来源不改写为当前版本，在 resume.stale_semantic_sources 计数，最终联合读取仍按精确版本和状态判断证据可用性。任何未出现在历史确认回执的来源版本都会拒绝。旧前缀始终只读。

LoCoMo 的 timestamp 是消息时间，数据集入口保留原字符串于 message_time 属性及原始正文，不猜时区或将其当成精确事件时间。模型回答的 system 文本沿用旧评测；新的 4096-token 完整 JSON 预算与旧的 12000 字符预算不同，不能声称其他条件完全相同。

每个新前缀输出：

- .report.json：完成/失败状态、模型 digest、分词器 SHA、源数据 SHA、配置、策略、数量及每题来源、token、耗时和省略信息。
- .memories.jsonl：所有情景与语义记录（含失效状态），以及各 session 最后保留的工作状态；报告含快照 SHA。
- .writes.jsonl：每条发言的情景、语义、工作阶段回执、耗时和错误，逐阶段刷盘，可审计语义版本演变。
- .questions.jsonl：所选完整评测题，只用于事后打分。
- .contexts.jsonl：每题最终 Bundle、完整渲染文本、token 数、省略原因与错误。
- .jsonl：question_id/hypothesis 答案，可由既有 compare.py 评分。

任一写入、来源核验、模型调用或预算计数错误都会停止，已确认记录保留为失败快照，report 标记 failed，不把中断当零分。预算省略可检查 Omissions，内容不静默截断。来源只展开一跳，默认单组最多 64 条证据；不像普通示例的默认 8 条，数据集运行显式记录这个配置。服务预检失败或已有输出前缀会在创建产物前拒绝执行。真实长任务由调用方管理，示例不启动后台服务。

## 验证

~~~sh
go test ./examples/layered
go test -race ./examples/layered
go vet ./examples/layered
~~~

测试使用 fake 模型和明确标为测试单位的计数函数，不调用真实服务；覆盖四层注册、Scope 隔离、原始事件元数据、完整序列化预算、摘要来源和最新消息保留、摘要失败后的状态及原文保留、语义更新与 CAS、深复制、并发写入和取消。新增联合上下文测试覆盖 user／session／agent 精确绑定、按需流程、支撑原文只保留一次、说话人与日期元数据、完整 JSON 计数、缺失证据时的部分结果、外部来源 ID／Role 精确匹配及多义拒绝，以及近期消息截取顺序。真实 tokenizer 与模型的运行验证由本地示例命令另行执行。
