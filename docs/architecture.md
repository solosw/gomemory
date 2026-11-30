# 架构骨架与约束

## 概念与依赖

~~~text
Application -> Engine -> ReadPlan / WritePlan -> Layer capabilities
                                             -> Retriever / Writer
                                             -> store.Repository
                                             <- adapters/inmemory
~~~

- Layer 是逻辑组织，不等于物理存储。
- Kind 是内容类别，可使用自定义字符串，不限制为内置常量。
- Scope 是确切归属；不负责认证、不隐式继承。
- MemoryRef 包含 Scope、Layer 和 ID。
- Repository 是权威记录接口；后续索引只作为可重建的派生数据。
- 存储以接口契约为边界，不指定数据库、schema、驱动或部署；InMemory 记录、CAS 提交与向量索引仅为可选参考实现，内核没有默认存储。
- `adapters/local` 是显式选择的 Ollama + 内存组合，不改变 Engine 的依赖注入；支持原文语义检索和提取后追加，不包含语义冲突合并。
- 自定义层能力可以直接使用业务存储；内置 Writer/Retriever 使用 Repository 不意味着所有扩展都必须采用它。
- 核心包不导入适配器或具体计划；依赖在宿主中显式组装。
- read/write 组合器共享 internal/compose 的调度，读写请求与结果仍分别强类型约束。

## 当前执行路径

~~~text
Remember
  -> 取消检查、请求校验、深复制
  -> WritePlan 选择层
  -> Writer 原文追加
  -> Repository.Create

Recall
  -> 取消检查、Scope/Limit 校验
  -> ReadPlan 选择层
  -> Retriever 精确分区查询 + 子串匹配 + 最新优先
  -> 引擎再次过滤范围/状态/到期时间，并限制数量
~~~

空查询读取最近记录。Limit=0 默认 20，负数报错。过期边界为 now >= ExpiresAt。
计划返回错误及部分结果时，引擎仍过滤这些候选，同时保留原错误；调用方必须处理错误。
RecordedAt 是记录时间；ValidFrom / ValidUntil 是待后续时态策略使用的事实有效时间。

## Repository 最小协议

- 内置 Raw Writer 生成 Version=1、Status=active 的新记录；InMemory 对此进行校验。
- 接口规定调用行为而非物理存储方式，不要求使用者采用特定数据库。
- MemoryRef 唯一；并发重复创建至多一个成功。
- Get/List 返回独立快照；修改输入、返回值不能影响已保存记录。
- List 强制精确 Scope+Layer；排序由召回器保证，适配器不必提供排序。
- InMemory 使用互斥锁保证单次操作安全，不提供跨调用事务。
- 每次 Raw.Write 产生新的随机 ID；重复 Remember 会产生多条记录。
- List 是未分页扫描，只适用于参考实现和小规模数据。

基础内存适配器不会丢弃过期权威记录，也未实现新的 Committer/Eraser 能力。逻辑遗忘通过 ChangeForget 提案、物理擦除通过可选 Eraser 接口表达，执行由宿主提供；不要把接口定义视为已完成隐私删除或长期持久化。

## 扩展协议顺序

1. **执行结果协议（已实现）**：Branches 执行树、Required/Optional、部分成功、有界并行、顺序执行、路由和读取回退，见 orchestration.md。自动写入回退留待幂等协议。
2. **变更协议（接口与校验已实现）**：提取器产生 Draft，Resolver 产生 ChangeSet；提交前检查范围、来源与预期版本，Committer 检查 CAS。策略与存储实现由宿主提供。
3. **存储能力接口（已定义）**：Committer、AtomicCommitter、OperationReader、Eraser、Scanner、DependencyReader 独立于最小 Repository；使用者按需实现，不要求 SQLite 或其他具体适配器。
4. **索引能力接口（已定义）**：VectorSearcher/VectorWriter/TextSearcher 区分查询和版本单调更新。连接适配器调用宿主模型/索引并核验回执，外部索引及 Outbox 的具体存储和运行方式由宿主实现，不得把双写当作原子事务。
5. **记忆演化**：摘要/晋升保留来源版本；来源被更新或遗忘时，对派生记忆执行失效传播。
6. **上下文组装（接口已定义）**：Fuser/Reranker、ContextReader、TokenCounter/Builder 表达融合、重排和预算；具体策略由宿主实现。记忆内容是数据，不自动提升为 system 指令。

embedding、extract、resolve、rank、pack、consolidate 已定义能力接口。write.NewProcessor/Extracting/Summarizing/NewVectorIndexer 与 retrieve.NewSemantic 负责接口连接，不内置模型、冲突策略、索引后端或摘要算法。接入方式见 interfaces.md 和 examples/capabilities。

## 当前不承诺

- 持久化、跨后端事务、请求幂等和全局去重。
- 数据库级行权限，或对不可信插件的隔离。
- 跨 Scope 自动聚合、历史有效时间查询。
- LLM 提取准确率、向量检索性能或 Mem0 API 兼容。
- 配置热更新、工作队列和后台生命周期。
