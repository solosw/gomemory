# 读写编排

读写计划使用各自的类型，组合器可以嵌套。所有分支接收同一授权 Scope；路由函数只返回计划名称，不改变归属。

## API

| API | 读取 | 写入 | 行为 |
| --- | --- | --- | --- |
| From / To | read.From(layer) | write.To(layer) | 调用单层能力 |
| Required(name, plan) | 支持 | 支持 | 子计划失败使组合计划返回错误 |
| Optional(name, plan) | 支持 | 支持 | 记录子计划错误，允许继续 |
| Sequence(branches...) | 支持 | 支持 | 顺序执行，必选失败后跳过剩余分支 |
| Parallel(maxConcurrent, branches...) | 支持 | 支持 | 有界并行，按声明顺序返回结果 |
| Route(selector, routes) | 支持 | 支持 | 按名称选择一个计划 |
| Fallback(primary, backup, minResults) | 支持 | 暂不支持自动写入回退 | 失败或不足时查询备用路径 |

组合器返回计划，立即分组配置在执行时校验：分支非空、名称唯一且非空、计划非 nil、并发数为正。它们不会递归预执行嵌套计划，也不能静态检查自定义函数引用的层。

## 构建示例

~~~go
writePlan := write.Sequence(
    write.Required("raw", write.To("session")),
    write.Optional("profile", write.To("profile")),
)

readPlan := read.Parallel(2,
    read.Optional("recent", read.From("session")),
    read.Required("facts", read.Fallback(
        read.From("profile"),
        read.From("decisions"),
        1,
    )),
)
~~~

完整示例运行：

~~~sh
go run ./examples/orchestration
~~~

Sequence 是同一请求的顺序扇出，不是把上一步输出作为下一步输入的处理流水线。多个写入分支会分别写入内容；需要提取、变换内容时使用自定义 WritePlan。

## 部分成功与错误

WriteResult / RecallResult 增加 Branches，形成执行树：

- Name：分组中的唯一名称；叶子 To/From 使用层名称。
- Required：这个分支对当前组合是否必选。
- Status：succeeded / failed / partial / skipped。
- Count：子计划返回的条数；父计划去重和最终引擎截断之前统计。
- Err：该分支的原始错误，可以用 errors.Is / errors.As 检查。
- Reason：回退原因或跳过原因。
- Children：子计划的执行报告。

错误并且有结果时，分支状态为 partial。没有执行的分支为 skipped。Count 是原始执行结果数量，不是事务提交证明，也不能把父子计数相加。

Required/Optional 只影响当前组合的错误传播。一个可选组合内的必选分支失败，外层可选策略仍可保留结果并继续，但执行树保留其错误。恢复成功的 Fallback 也会保留 primary 的失败记录，因此顶层错误为 nil 并不意味着每个尝试都成功。

所有必选错误通过 errors.Join 聚合，保留原始错误链。必选失败后已完成的写入不会回滚；禁止把完整请求直接当作可安全重试的操作。此版本没有幂等键或跨层事务。

父 context 的取消或超时始终返回错误，即使触发取消的分支被标记为可选。某个子计划自身的超时，而父 context 仍有效，按普通分支错误处理。

## 并行与顺序

- Parallel 的并发上限只约束当前组，嵌套组各有上限，不是全局限流。
- 每个写入分支收到请求的深复制，避免业务 metadata 在分支间共享。
- Parallel 的任一必选错误不会取消兄弟分支；所有已启动任务结束后才返回。
- 返回顺序为声明顺序，与完成先后无关。
- 请求取消后不启动新的子任务；已经启动的任务需要自行响应 context。
- 不创建跨请求存活的工作线程；若自定义插件忽略 context，调用仍会等待它结束。
- 并行写入完成的物理时序不保证有序，只有结果列表顺序确定。

读取组做 MemoryRef 并集去重，保留首次命中的候选及其分数。它没有做 RRF、语义去重或多信号融合。相同内容位于不同层仍是不同记录。最终 Query.Limit 由 Engine 应用；每路子查询仍可能按自身 Limit 截断。

## 条件路由

~~~go
plan := write.Route(
    func(ctx context.Context, req memory.RememberRequest) (string, error) {
        if req.Kind == memory.KindPreference { return "profile", nil }
        return "session", nil
    },
    map[string]memory.WritePlan{
        "profile": write.To("profile"),
        "session": write.To("session"),
    },
)
~~~

构建时复制 routes map，外部之后修改 map 不改变计划。报告按路由名排序，未选路由标记 skipped。选择器报错直接返回；选择不存在的名称返回 ErrNotFound，没有隐式默认目标。需要默认目标时由选择器明确返回。

## 读取回退

Fallback 有两种触发原因：

- error：primary 返回错误。
- insufficient_results：primary 返回的不同、可见、同 Scope 记忆数量小于 minResults。

minResults 必须大于零且不超过查询的有效 Limit；Limit=0 使用引擎默认值 20。计数前排除错误范围、过期/失效、未知层和重复 MemoryRef，避免无效候选阻止回退。

备用路径无错误且结果足够时，使用备用候选替换 primary 候选，顶层错误清除；失败记录仍保留在执行树。若备用失败或仍不足，则合并两次的有效候选，保留两次错误。单纯结果不足不会制造运行错误，调用方通过 Reason/Count 判断是否满足业务需要。

父 context 已取消时跳过备用路径。回退不代表重试，也不会扩大 Scope。自定义 ReadPlan 应遵守只读语义；库无法阻止可信插件的任意副作用。

本轮不提供 write.Fallback：写入返回错误时可能已有记录提交，自动切换后端容易重复写入。需要先建立幂等与提交确认协议。
