# 可选本地参考组合

`local.New` 将 Ollama、内存权威记录、同步向量索引和现有读写计划接在一起。它只是一组可替换的参考实现，不改变核心 Engine 的依赖注入方式。本包仅使用标准库；需要默认 SQLite 持久化、持久摘要与统一 API 时，使用独立的 [gomemory/local](../../local/README.md)。

## 接入

```go
import (
    "context"

    memory "gomemory"
    "gomemory/adapters/local"
    "gomemory/adapters/ollama"
    "gomemory/embedding"
)

// 使用自己已经安装的模型；space ID 固定 embedding revision、维度和前处理。
runtime, err := local.New(local.Config{
    Models: ollama.Config{
        BaseURL:        "http://127.0.0.1:11434",
        ChatModel:      "your-installed-chat-model",
        EmbeddingModel: "your-installed-embedding-model",
        Space: embedding.Space{
            ID:         "your-embedding-digest:768:cosine:no-prefix",
            Dimensions: 768, // 必须与所选模型实际输出一致
            Metric:     embedding.MetricCosine,
        },
    },
    ExtractFacts: false, // true：先提取事实；两种模式均只新增记录
})
if err != nil { return err }

scope := memory.Scope{Tenant: "app", Namespace: "chat", OwnerType: "user", OwnerID: "alice"}
saved, err := runtime.Engine.Remember(context.Background(), memory.RememberRequest{
    Scope: scope, Content: "我偏好使用 Go 开发后端",
    Sources: []memory.SourceRef{{ID: "message-1", Role: "user"}},
})
// err != nil 时仍检查 saved：正文可能已提交，但向量索引失败。
if err != nil { return err }
_ = saved
recalled, err := runtime.Engine.Recall(context.Background(), memory.Query{
    Scope: scope, Text: "用户喜欢使用什么编程语言？", Limit: 5,
})
if err != nil { return err }
_ = recalled
```

以上是函数体内的接入片段；完整命令行入口见 [LoCoMo 运行器](../../benchmarks/RUNNING.md)。构造只校验配置，不连接服务、不启动后台任务、不下载模型。第一次写入或查询时才发起模型请求。

## 实际行为

- 默认存原文并进行 document embedding；查询使用 query embedding，固定同一 Space。事实模式先调用 chat 提取，再对每条事实写入和向量化。请求的到期时间会约束派生事实。
- `resolve.Append()` 给每个候选分配本地随机 ID，并把引用的记忆版本列入提交前置条件；不做语义去重、冲突更新、合并或自动遗忘。OperationID 是关联标识，重试不保证持久幂等。
- Repository 支持单条 CAS、部分提交，以及显式的原子提交接口。组合流程使用普通 Committer；多个记录可能部分成功。
- 向量索引使用全量精确扫描，支持 cosine、dot、euclidean；结果按对应方向排序，精确隔离 Scope/Layer/Space，回查权威记录版本。空间不匹配、非有限值和 cosine 零向量均拒绝。
- 相同版本和 payload 重放幂等；同版本不同 payload 拒绝；删除保留版本水位，旧任务不能复活索引记录。
- 正文提交与向量索引是两个阶段。索引失败不回滚正文，可通过 Runtime.Processor 的完整回执或 Writer 返回的 ProcessingError 检查状态。
- Runtime 暴露 Engine、Models、Records、Vectors、Processor，宿主可以直接使用各个适配器自行组装多层流程。模型适配器还实现摘要及独立 Chat，可作为公共评测的共享答案生成器。

## 边界与验证

记录和向量均只存在当前进程内，重启后丢失；不是持久数据库或 ANN 实现。模型输出的结构与来源会校验，但事实正确性仍需要实际评测。客户端信任宿主提供的模型 revision/Space ID；正式评测运行器另行读取 Ollama tags/digest，模型发生变化后应创建新空间并重建索引。

已用 HTTP 模拟服务验证原文与事实模式、来源/到期传播、语义排序、Scope 隔离和索引失败后的部分提交。没有用模拟结果冒充真实 Ollama 的质量成绩。

```sh
go test ./adapters/... ./resolve
go test -race ./adapters/... ./resolve
go vet ./adapters/... ./resolve
```
