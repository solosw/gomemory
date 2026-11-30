# gomemory

Go 原生、可嵌入的记忆编排库骨架。以 Mem0 为机制参考，但不是 Mem0 SDK、兼容实现或其 Go 移植版。

## 当前状态

这是可编译、可运行的最小闭环，尚不是生产版记忆系统。

已实现：

- 独立的 Layer、Kind、Scope、Repository 模型。
- 只读/只写/读写层注册与重名校验。
- 可注入 ReadPlan / WritePlan，以及函数适配器。
- 单层 write.To / read.From，读写 Sequence、Parallel、Route 组合器。
- Required/Optional 分支策略、部分成功报告，以及区分失败/不足的读取 Fallback。
- 不调用 LLM 的原文追加写入。
- 并发安全、精确范围隔离、深复制的 InMemory Repository。
- 大小写不敏感的子串扫描召回、最新优先、结果数量限制。
- 过期和非 active 记录过滤；引擎返回前再次检查范围与可见性。
- 可检查的错误类型及 context 取消传播。
- 模型接口：向量嵌入、事实提取、摘要、融合、重排、Token 计数和上下文组装。
- 层内写入适配器：准备候选 → 解析变更 → 提交 → 可选索引，并校验来源和回执。
- 向量读写连接适配器：区分 document/query 编码，固定空间并回查权威版本。
- 独立全文接入 API，以及库内 BM25（英语 Porter 词干化、停用词过滤）、可配置 RRF 与融合后重排的 Hybrid Retriever。
- 可选本地 BGE cross-encoder HTTP 适配器与 LLM 打分 Reranker；模型选择明确记录。
- [图关联检索](benchmarks/README.md#原文混合bge图关联)：内存／SQLite 关系索引保留精确端点版本及依据；`retrieve.NewWalk` 从重排和补查命中继续有界扩展，按完整证据链评分。`RecallResult.Subgraph` 返回原文、真实关系、路径和预算状态；`read.BuildEvidenceContext` 在字符与节点预算内原子装入关键命中、中间原文及关系依据，供回答模型读取。LoCoMo v8 开发集实测详见[报告](benchmarks/results/graph-chain-anchor20-bge-20261128-153457-46ff87be.md)：24/31 证据@30、21/31 严格@10，平均总响应 7.318 秒；尚低于历史一跳版本的证据命中，详见评测说明。
- 基于已有事实的模型 Resolver，支持 ADD / UPDATE / DELETE / NOOP，转换为版本受控的变更。
- [四类记忆层示例](examples/layered/README.md)：复用现有 LayerSpec 组合工作、情景、语义和程序记忆；工作层使用真实 tokenizer 按预算压缩。
- [联合上下文组装](docs/context.md)：复用 ContextReader 合并明确授权的各层候选，绑定事实与来源原文、去重并按完整 JSON 控制 token 预算。
- 可选存储接口：CAS 提交、原子提交、操作查询、物理擦除、分页、依赖查询和向量/全文索引。

**默认本地持久化入口**：[gomemory/local](local/README.md) 提供 `Open`、原文/事实写入、持久摘要、语义检索和逻辑遗忘，默认使用 `.gomemory/memory.db` SQLite 数据库及本地 Ollama。默认模型探测需要已运行的服务和已安装模型；不会下载模型。也可注入 OpenAI 等模型实现。图检索和证据链上下文需由宿主显式组合，`local` 默认不开启图。

**可选适配器**：[SQLite](adapters/sqlite/README.md) 提供持久记录、CAS/原子提交和精确向量索引；[OpenAI / 兼容服务](adapters/openai/README.md) 与 `adapters/ollama` 提供模型能力。`adapters/inmemory` 和 [adapters/local](adapters/local/README.md) 保留非持久化参考组合，构造不联网。

**仍由宿主按需提供**：其他模型与存储适配器、业务决策规则、持久幂等、物理擦除、模型权重、Tokenizer 和上下文 Builder。`resolve.Append()` 继续只新增；可选 `resolve.NewModel()` 根据注入的模型建议维护已有事实，结构校验不保证模型判断正确。

**尚未提供**：后台调度、自动依赖失效传播、自动写入回退。已有接口和连接适配器不代表这些能力已有默认实现。

**核心存储仍以接口为边界。** 使用 `gomemory/local` 时采用默认 SQLite 方案；自行编排 Engine 时仍可选择其他数据库或索引实现。InMemory 是非持久化参考实现，核心 Engine 不隐式创建后端。

原文扫描查询中的空 Text 表示最近可见记忆；其 RawScore=1 仅表示匹配。语义 Retriever 要求非空查询，使用向量空间定义的原始分数。Recall 返回结构化候选和可选子图；宿主可显式调用 `read.BuildEvidenceContext` 将完整证据链组装为 JSON 上下文，再传给回答模型。正文始终是权威记录，拼接后的链和模型输入仅为派生表示，不写回 `Memory`。

历史 [LoCoMo 同快照三组实测](benchmarks/results/paired.library-threeway-20261117-162329-65214144.md)：419 条原文、20 题；纯向量／混合／混合＋LLM 重排的 Token F1 为 24.17%／24.41%／21.96%，证据召回@10 为 18/31／18/31／22/31。该历史轮次未能准备 BGE 权重，重排实际为 Qwen 回退；不代表当前图版本的模型或成绩。

公共数据已接入 LoCoMo：10 段对话、5,882 条语料、1,540 道常规问题；另有 446 道对抗问题单独处理。数据来源、许可证和评分见 [评测说明](benchmarks/README.md)，本地 Ollama 与 Mem0 OSS 双端命令见 [运行指南](benchmarks/RUNNING.md)。

## 运行

Go 1.22+。核心和模型 HTTP 适配器使用标准库；SQLite 适配器引入纯 Go `modernc.org/sqlite` 驱动，无需 CGO。以下命令在 gomemory/ 目录执行：

~~~sh
go test ./...
go test -race ./...
go vet ./...
go run ./examples/basic
go run ./examples/orchestration
~~~

示例输出：

~~~text
[profile] 我偏好使用 Go 编写后端服务
~~~

模块名暂为本地名称 gomemory。正式发布前替换 go.mod 中的 module 路径及内部 import 路径；尚未选择发布地址。

## 默认本地持久化

~~~go
import "gomemory/local"

// 函数体内；模型必须已安装，本地 Ollama 服务需可用。
client, err := local.Open(ctx, local.Config{}) // 默认 .gomemory/memory.db
if err != nil { return err }
defer client.Close()
// client.Remember / RememberFacts / Summarize / Recall / Get / List / Forget
~~~

用 `Config.Path` 指定数据库；用 `Config.Ollama` 配置本地模型，或通过 `Config.Models` 注入 OpenAI 等实现。持久摘要的来源、版本和到期约束见 [本地 API 说明](local/README.md)，可运行示例见 [examples/local](examples/local/main.go)。同一数据库重开后恢复正文、摘要和向量；正文与索引仍是两个提交阶段。

## 自行编排的最小接入

~~~go
repository := inmemory.New()
writer, err := write.NewRaw(repository) // 调用方处理 err
retriever, err := retrieve.NewRepository(repository)
engine, err := memory.New(memory.Config{
    Layers: []memory.LayerSpec{
        {Name: "facts", Writer: writer, Retriever: retriever},
    },
    WritePlan: write.To("facts"),
    ReadPlan:  read.From("facts"),
})
~~~

完整 import、错误处理、范围设置和调用方式见 examples/basic/main.go。这里使用 InMemory 只是为了方便运行，实际应用可注入自己实现的 store.Repository。

## 存储扩展边界

- 内置 Raw Writer 和扫描 Retriever 依赖 store.Repository 接口，不依赖具体存储包。
- 同一个后端可以服务多个逻辑记忆层，各层也可以使用不同后端。
- 自定义 Writer / Retriever 可以直接接入业务现有存储，不必使用内置 Repository 抽象。
- 接口约定范围隔离、重复记录处理和结果所有权等行为，不规定数据库、物理 schema、索引技术或部署方式。
- 更新、遗忘、事务与索引能力采用独立能力接口，按需实现，不要求所有存储支持全部能力。
- 存储连接的创建、迁移、健康检查、备份及关闭由宿主负责。

## 可编排边界

- 自定义策略实现 memory.WritePlan / memory.ReadPlan，或使用对应的 Func 类型。
- 通过只读 Registry 查找层，再调用该层能力；不要修改请求的授权 Scope。
- Writer / Retriever 是层能力，Plan 是执行策略，Repository 是存储，三者分开。
- New 只校验注册配置；自定义计划依赖的层及能力在执行时检查。
- Parallel 提供组内并发上限和确定的结果顺序；Sequence 在必选失败后停止；都保留已完成结果。
- 读取组合会按 MemoryRef 去重；Fallback 区分运行错误与结果不足，详细报告保留所有尝试。
- 没有跨层事务或自动写入回退。失败前已完成的写入不会回滚，重试需要调用方判断。
- 有状态插件必须支持并发调用；调用时不得并发修改请求对象。

## 隔离与所有权

Scope 的四个字段都必须非空，精确匹配，不隐式继承、不把缺失字段当作通配符。所有层共享同一明确的请求 Scope；跨用户/项目/会话聚合不在当前范围内。

**Scope 不是鉴权凭证。** 服务端必须从可信会话和权限检查中构造 Scope，不应直接信任 HTTP 请求传入的租户或用户标识。插件是可信代码，不是安全沙箱。

Attributes 是业务 JSON，不参与身份解析。Repository.Get 必须传完整 MemoryRef（Scope + Layer + ID）。Repository 可以返回过期记录用于维护，正常召回会排除它们。ValidFrom / ValidUntil 目前仅保留时间信息，不进行时态查询推理。

Engine 不拥有注入依赖，不启动常驻工作线程、不开外部连接，也不自动关闭存储。Parallel 仅在当前调用期间创建有界并发任务并等待结束。连接的创建和关闭由宿主负责。内存适配器无需关闭，进程退出后数据丢失。

## 目录

~~~text
.                         核心类型、层、Engine、计划接口
local/                    默认 SQLite 持久化及本地模型 API
adapters/sqlite/          纯 Go SQLite 持久记录及精确向量索引
adapters/inmemory/        内存参考适配器
store/                    最小权威存储契约
write/                    原文/处理流程 Writer、模型准备和向量索引适配器、层间编排
read/                     层间召回编排、查询准备、完整证据链上下文组装
internal/compose/         共享的有界调度与错误聚合
retrieve/                 扫描、向量/混合检索、补查和有界图遍历 Retriever
embedding/                模型空间、嵌入接口与批次校验
extract/ resolve/ rank/   提取、变更解析、融合/重排接口
pack/ consolidate/        上下文组装、Token 计数与摘要模型接口
examples/basic/           可运行的双层分类路由示例
examples/orchestration/   顺序写入、条件路由、并行召回与回退
examples/capabilities/    可编译的模型、存储及上下文接口组合示例
docs/architecture.md      当前契约与后续边界
docs/orchestration.md     编排 API、部分成功和回退语义
docs/interfaces.md        层内处理、模型与存储接口接入契约
~~~

详细设计见 docs/architecture.md，层间编排见 docs/orchestration.md，层内模型与存储能力见 docs/interfaces.md。具体模型、存储和策略实现由使用者接入，不以某个服务或数据库为前提。
