# OpenAI 模型适配器

使用标准库调用 OpenAI 的 Embeddings 和 Chat Completions API，并支持实现相同协议的兼容服务。Client 实现 `embedding.Embedder`、`extract.Extractor`、`consolidate.Summarizer`，另提供独立的 `Chat`。不引入 SDK，不读取环境变量，不创建存储或后台任务；构造不发起请求。

## 创建客户端

```go
import (
    "os"

    "gomemory/adapters/openai"
    "gomemory/embedding"
)

client, err := openai.New(openai.Config{
    BaseURL:        os.Getenv("OPENAI_BASE_URL"), // 空值使用 https://api.openai.com/v1
    APIKey:         os.Getenv("OPENAI_API_KEY"),
    ChatModel:      "gpt-4o-mini",
    EmbeddingModel: "text-embedding-3-small",
    Space: embedding.Space{
        ID:         "your-pinned-embedding-revision:1536:cosine:no-prefix",
        Dimensions: 1536,
        Metric:     embedding.MetricCosine,
    },
    MaxOutputTokens: 1024,
})
if err != nil { return err }
_ = client
```

这是函数体内的配置片段。APIKey 由宿主读取与管理；为空时不发送 Authorization，适用于无需认证的本地兼容服务，托管 OpenAI 则需要有效密钥。可通过 Organization、Project 添加对应 OpenAI 请求头。错误字符串不包含请求、响应正文或密钥。

BaseURL 是完整 API 根路径，需包含服务要求的版本前缀。客户端直接追加 `/embeddings` 与 `/chat/completions`，不会替兼容服务猜测路径或切换协议。

提取与摘要同时在 system 提示词中提供完整输出 JSON Schema，并保留配置选定的 `response_format`。这让只提供 JSON 模式、或接受 schema 参数却未严格执行的兼容服务也能看到字段结构和允许值；返回后仍严格校验，不自动修复非法类型、补造来源或重试降级。

## 接入已有读写层

- 向量化：将 client 注入 `write.NewVectorIndexer` 和 `retrieve.NewSemantic`，两边固定同一 Space。
- 事实提取：`write.Extracting(client, instructions)`，然后接 Resolver、Committer 和可选 Indexer。
- 持久摘要：`write.Summarizing(client, budget, instructions)`；单独调用 Summarize 也可以生成临时摘要。
- 聊天：`client.Chat(ctx, []openai.Message{{Role: "user", Content: "..."}})` 返回文本，可用作评测的答案生成器。

完整的“提取 → 提交 → 向量索引 → 查询”接入见 [examples/openai/main.go](../../examples/openai/main.go)。示例使用非持久化内存记录、精确向量索引及 `resolve.Append()`；不自动去重或更新冲突事实。

```sh
# 先在自己的运行环境中配置 OPENAI_API_KEY；不要把密钥写进源码。
go run ./examples/openai \
  -chat-model gpt-4o-mini \
  -embedding-model text-embedding-3-small \
  -dimensions 1536 \
  -space-id your-pinned-embedding-revision:1536:cosine:no-prefix
```

运行此示例会调用真实模型；普通测试只使用 HTTP 模拟服务。兼容服务可通过 `-base-url` 或 `OPENAI_BASE_URL` 选择。示例采用默认 strict JSON Schema；需要其他模式时按下节自行配置 Client。

## 兼容服务的显式配置

| 配置 | 默认行为 | 可选行为 |
| --- | --- | --- |
| StructuredOutput | `StructuredJSONSchema`：strict `json_schema` | `StructuredJSONObject`：`json_object`，仍做完整本地校验 |
| TokenLimitField | `TokenLimitCompletion`：`max_completion_tokens` | `TokenLimitLegacy`：`max_tokens`，用于明确支持旧字段的服务 |
| Temperature | nil，省略该参数 | 设置 `*float64`，客户端复制该值；模型必须支持该参数 |
| SendDimensions | false，省略 embedding 的 dimensions 参数 | true，发送 Space.Dimensions；模型必须支持维度缩减 |
| DocumentPrefix / QueryPrefix | 空前缀 | 用于需要不同检索指令前缀的模型，必须计入 Space ID |
| HTTPClient | 两分钟请求超时 | 宿主提供自己的 transport/timeout；客户端不修改传入对象 |

模型必须支持选定的协议、结构化输出模式和参数。若不支持，调用返回错误；不自动降级格式、不改模型、不自动重试。Temperature=0 也不保证跨运行完全确定。仅支持非流式纯文本 Chat Completions，不实现 Responses、工具调用、图像或 Azure 专用认证协议。

## 校验与错误语义

Embedding 明确请求 float 数组，按返回的 index 恢复输入顺序；拒绝缺失、重复、越界索引、错误数量/维度、null 或无效数值。Space.ID 由宿主固定模型版本、维度、距离和前处理；客户端不声称能从返回的模型别名证明后端 revision 未变化。

提取与摘要使用 system 指令和独立 JSON data。模型只能返回内容、类型与输入来源索引；授权 Scope、引用和版本由宿主输入映射。拒绝虚构、null、重复或越界来源；没有来源的输入允许显式空数组；`drafts: []` 是有效的零候选结果，缺失或 null 不是。结构校验不证明事实准确。

Chat 必须完整返回一个文本结果；拒答、截断、工具调用和其他不支持的完成状态均报错。摘要预算与全局 MaxOutputTokens 取较小值；该预算包含结构化 JSON 开销及模型 reasoning token。服务提供 completion_tokens 时检查是否超预算；本适配器不实现 tokenizer，最终上下文的精确 Token 计数仍由宿主负责。

网络错误保留原始错误链，可用 errors.Is 检查取消和超时。服务失败使用 `*openai.HTTPError`，保留 StatusCode、Code、Type 和 RequestID，可通过 errors.As 读取；HTTP 200 中的错误信封也视为失败。客户端拒绝 HTTP 重定向，避免转发密钥或输入。响应正文上限为 16 MiB。

## 验证

```sh
go test ./adapters/openai
go test -race ./adapters/openai
go vet ./adapters/openai
```

测试覆盖认证和兼容路径、文档/查询前缀、乱序批次、结构化来源、预算、拒答/截断、服务错误、不重试、重定向及取消。未使用真实密钥或调用外部付费服务。
