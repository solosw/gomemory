# Ollama 参考适配器

本包实现 `embedding.Embedder`、`extract.Extractor` 和 `consolidate.Summarizer`，另提供普通文本 `Chat` 供应用或双方共用的评测回答器使用。只使用 Go 标准库，不创建存储，不拉取模型。构造函数不联网。

```go
client, err := ollama.New(ollama.Config{
    BaseURL:        "http://127.0.0.1:11434", // 留空同此默认值
    ChatModel:      chatModel,                // 宿主已安装的模型
    EmbeddingModel: embeddingModel,
    Space: embedding.Space{
        ID:         pinnedRevisionAndPrefixes,
        Dimensions: dimensions,
        Metric:     embedding.MetricCosine,
    },
    DocumentPrefix: documentPrefix,
    QueryPrefix:    queryPrefix,
})
// 处理 err，然后把 client 注入需要它的组件。
```

`ChatModel`、`EmbeddingModel` 和完整 `Space` 必须显式配置。Space ID 应包含模型不可变 revision 以及影响编码的前处理（包括 document/query 前缀）；替换本地模型标签指向的权重时必须换 ID。客户端只报告宿主固定的空间，不查询或证明服务端模型摘要。文档/查询的前缀应按所选模型说明配置，不为任意模型强加默认指令。

向量请求使用 `/api/embed`，批量输入按序对应，`truncate:false` 防止服务器静默截断；返回数量、维度和有限值均验证。Chat 使用 `/api/chat`、`stream:false`、`temperature:0`。构造时可注入 HTTPClient；否则每次请求默认超时两分钟。所有请求支持 context，不重试；非 2xx、服务错误、非法 JSON、不完整批次、截断输出都返回错误，响应体上限为 16 MiB。

提取和摘要通过 JSON schema 请求结构化输出。Schema 根据每次请求去重后的来源表生成：有来源时 `source_indices` 至少一项，索引范围为 `0..N-1` 且条数不超过 N；无来源时仅允许空数组。该生成约束与返回后的来源校验一致，各请求不共享可变 schema。消息角色、ID 和正文作为 JSON 数据发送；授权 Scope、目标 ID 和真实记忆引用不由模型生成。模型只能返回内容、类型及输入来源表的整数索引。适配器从原始输入映射来源并保留层和版本，拒绝越界、重复、缺失及无依据的空来源；当输入没有来源时允许空来源数组。`drafts: []` 是合法的“没有值得记忆的事实”，缺失/null drafts 或调用失败不是。结构校验无法证明模型的事实和来源选择在语义上正确。

摘要 `MaxOutputTokens` 传给 Ollama `num_predict`，预算保守地包含整个 JSON 生成结果；输出因长度截断或服务报告超预算会失败。该实现不提供 tokenizer，不把字符数冒充 Token 数；最终上下文的渲染与精确 Token 计数由宿主负责。

```sh
go test ./adapters/ollama
go test -race ./adapters/ollama
go vet ./adapters/ollama
```

测试使用 `httptest`，覆盖真实协议字段、来源映射、预算参数、错误与取消，不依赖运行中的 Ollama。
