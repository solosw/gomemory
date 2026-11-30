# 默认本地持久化 API

导入 `gomemory/local`，通过 `local.Open` 使用 SQLite 保存记忆。默认数据库为当前工作目录的 `.gomemory/memory.db`，使用纯 Go SQLite 驱动，无需 CGO、数据库服务或向量扩展。这是 Go 库接口。

原有 `gomemory/adapters/local.New` 仍是内存组合；需要重启后保留数据时使用本包。核心 Engine 继续依赖可注入接口。

## 最小接入

以下片段位于函数体内，完整 import 和错误处理见 [可运行示例](../examples/local/main.go)。

~~~go
client, err := local.Open(ctx, local.Config{})
if err != nil { return err }
defer client.Close()

scope := memory.Scope{Tenant: "app", Namespace: "chat", OwnerType: "user", OwnerID: "alice"}
saved, err := client.Remember(ctx, memory.RememberRequest{
    Scope: scope, Content: "我偏好使用 Go，项目使用 PostgreSQL。",
})
if err != nil { return err } // 仍须检查 saved，正文可能已提交
sources := make([]memory.VersionedRef, len(saved.Memories))
for i, record := range saved.Memories {
    sources[i] = memory.VersionedRef{Ref: record.Ref, Version: record.Version}
}
summary, err := client.Summarize(ctx, local.SummaryRequest{
    Scope: scope, Sources: sources, MaxOutputTokens: 512,
    Instructions: "概括用户偏好和项目决策，保留来源。",
})
if err != nil { return err }
_ = summary
recalled, err := client.Recall(ctx, memory.Query{
    Scope: scope, Text: "用户偏好什么语言？", Limit: 5,
})
if err != nil { return err }
_ = recalled
~~~

相同 Path 和模型空间再次 Open 后，正文、事实、摘要、属性、来源版本、状态、有效期、向量及删除水位都从 SQLite 恢复。所有类型保存到 `memories` 层，由 Kind 区分。

## 模型配置

未注入 Models 时使用本地 Ollama，默认模型为 `qwen2.5:7b` 和 `nomic-embed-text`，服务为 Ollama 的本机默认地址。模型必须已安装且服务可用；库不启动服务、不下载模型。

未提供 Space 时，Open 读取 `/api/tags` 检查模型，再调用一次 `/api/embed` 探测维度。空间 ID 固定 embedding digest、模型名称、维度、cosine 度量及 document/query 前缀。重开时不匹配则报错，保留原数据。宿主应保证运行期间模型标签不被替换；Open 的检查不能锁住外部模型服务。

~~~go
client, err := local.Open(ctx, local.Config{
    Path: "./data/memory.db",
    Ollama: ollama.Config{
        BaseURL: "http://127.0.0.1:11434",
        ChatModel: "your-installed-chat-model",
        EmbeddingModel: "your-installed-embedding-model",
        DocumentPrefix: "", QueryPrefix: "", // 按模型说明配置
    },
})
~~~

提供完整 `Ollama.Space` 可跳过 Open 的服务探测，实际模型空间一致性由宿主保证；写入、查询和摘要仍需要模型。也可将通过 `openai.New` 或 `ollama.New` 构造的客户端注入 `Config.Models`：

~~~go
client, err := local.Open(ctx, local.Config{Path: "./data/memory.db", Models: model})
~~~

同一数据库固定一个空间。替换模型、维度、度量或前处理需要明确迁移或使用新数据库。只有显式注入 OpenAI 适配器时才会调用对应服务。

## API 行为

| 方法 | 行为 |
| --- | --- |
| Remember | 保存原文并向量化，默认 Kind 为 raw |
| RememberFacts | 提取事实后保存并向量化，继承请求到期约束 |
| Summarize | 对明确选定的来源快照生成、保存并索引 summary |
| Recall | query embedding、SQLite 精确向量搜索、权威记录核验 |
| Get / List | 返回权威记录，包括逻辑遗忘和过期记录，用于维护 |
| Forget | 通过 VersionedRef 做 CAS 逻辑遗忘，更新索引删除水位 |
| Close | 停止接收新操作，等待在途操作后关闭数据库，可重复调用 |

摘要来源必须非空、属于同一 Scope 和本包层、可见且版本匹配。事务再次检查全部输入版本；即使模型只引用部分输入，其他输入并发变化也会导致提交失败。摘要到期不晚于请求及所有来源的最早到期时间。模型输出预算默认 512，不代表最终上下文的精确 Token 数。

默认策略只追加，不做语义去重和冲突合并。后续修改或遗忘来源不会自动级联删除、失效或重建已有摘要，依赖传播由宿主处理。Forget 是逻辑遗忘，不能替代物理擦除。

Scope 必须由宿主鉴权后构造。并发调用受支持，调用期间不要修改请求或配置中的引用对象。Close 等待的模型操作应由调用方 context 设置超时；关闭开始后的新调用返回 ErrClosed，不等待旧模型操作。

## 持久性与失败

SQLite 使用 WAL、FULL synchronous、事务和 CAS。正文与向量索引仍是两个阶段，模型失败不会回滚已提交正文。WriteResult 保留已确认记录，可用 errors.As 取得 `*write.ProcessingError` 中的提交与索引回执。再次 Remember 会创建新记录，不是幂等重试。修复索引时可通过底层 SQLite 适配器与向量 Indexer 显式重建，本包不启动后台补偿。

新目录 0700，新数据库 0600。向量搜索全量扫描精确分区，适合本地及较小规模，未提供 ANN。schema、固定空间和事务细节见 [SQLite 说明](../adapters/sqlite/README.md)。

## 示例与验证

~~~sh
go run ./examples/local -db ./data/memory.db -content "我偏好使用 Go，项目使用 PostgreSQL。" -summarize
go run ./examples/local -db ./data/memory.db -query "用户偏好什么语言？"
go test ./local ./adapters/sqlite
go test -race ./local ./adapters/sqlite
go vet ./local ./adapters/sqlite
~~~

测试使用真实临时 SQLite 文件、fake Models 和 HTTP 模拟 Ollama，覆盖重开恢复、摘要来源 CAS/TTL、遗忘、部分失败和并发关闭。未把模拟结果当作真实模型摘要质量成绩。
