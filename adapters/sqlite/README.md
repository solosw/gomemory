# SQLite 本地存储适配器

`sqlite.Open` 提供本地文件形式的权威记录、CAS/原子提交和精确向量索引。它是可选适配器，核心 Engine 仍依赖接口。使用纯 Go 驱动 `modernc.org/sqlite v1.34.5`（模块要求 Go 1.21，主项目保持 Go 1.22），无需 CGO、独立服务或向量扩展。

```go
records, err := sqlite.Open(ctx, sqlite.Config{
    Path: ".gomemory/memory.db", // 空值也使用 sqlite.DefaultPath
    Space: embedding.Space{
        ID: "your-pinned-embedding-revision:1536:cosine:no-prefix",
        Dimensions: 1536,
        Metric: embedding.MetricCosine,
    },
})
if err != nil { return err }
defer records.Close()
// 同一 records 对象可注入 Repository、Committer、Reader、
// VectorWriter、VectorSearcher；模型客户端由宿主另外注入。
```

## 保存内容

同一个 SQLite 文件保存原文、事实、摘要等所有 Memory 类型。完整 JSON 保留正文、属性、来源引用及版本、状态、有效期、到期时间和替代引用；精确 Scope/Layer/ID 作为独立复合主键约束与查询条件。向量另表保存 float32 JSON、记录版本和 upsert/remove 状态；remove 的版本水位持久保留，旧任务不能在重启后复活被删除的索引条目。

数据库固定一个完整 embedding.Space。再次打开时即使 ID 相同，维度或 Metric 不同也会拒绝；模型/前处理升级需要明确的新空间和数据库迁移方案，不会隐式混合旧向量。schema 使用受控版本，拒绝未知版本及已有非 gomemory 表的数据库，不删除、重置或自动接管已有数据。

## 提交与持久性

- 新建目录权限为 0700，新建数据库为 0600，不修改已有文件权限。Path 是普通文件路径，不是 SQLite URI。
- 启用 WAL、FULL synchronous 和五秒 busy timeout。每个 Store 使用一个数据库连接；多 Store 可打开同一文件，并依靠 SQLite 的事务锁协调。
- `Commit` 与 `CommitAtomic` 均使用 all-or-nothing 事务。`BEGIN IMMEDIATE` 在来源/目标检查前取得写锁，全部前置条件从同一写入前快照检查；其中一个冲突会整批拒绝。
- SQLite 版本列使用正 signed 64-bit。超出范围的输入或使新版本溢出的变更在写入前拒绝，不会截断 uint64。
- 回执与输入顺序一致。确认提交失败且无法证明回滚时返回 unknown，保留底层错误链；OperationID 仅用于关联，没有持久幂等账本。
- 记录提交与随后向量化/索引仍是两个阶段，模型失败不回滚已提交正文。需要检查流程的提交及索引回执，并由宿主决定恢复方式。

## 查询与边界

`SearchVector` 按精确 Scope、Layer 和 Space 从数据库读取该分区的向量后做全量精确计算，支持 cosine、dot、euclidean，分数保留对应方向，同分按 ID 排序。它不是 ANN、HNSW 或 sqlite-vec；适合本地和较小规模数据。命中后仍由语义 Retriever 回查权威记录的版本、状态及到期时间。

此包不负责摘要模型调用、自动依赖失效传播、后台重建、物理擦除、操作历史或数据库连接以外的资源。Close 后可使用相同配置重新 Open 恢复记录、向量及删除水位。

## 验证

```sh
go test ./adapters/sqlite
go test -race ./adapters/sqlite
go vet ./adapters/sqlite
```

测试使用真实 SQLite 临时文件，覆盖关闭重开、摘要和来源/TTL 恢复、复合分区隔离、跨 Store CAS 竞争、源版本冲突、原子提交、向量版本及删除水位、排序、非法批次无副作用、取消和未知 schema/space 拒绝。不调用模型服务。
