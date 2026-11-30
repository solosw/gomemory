# 联合记忆上下文

`read.NewLayeredContext` 实现已有 `read.ContextReader`，将多个精确作用域中的工作状态、语义事实、情景原文和程序记忆组装为一个 `pack.Bundle`。没有增加 interface，也不改变 Engine、LayerSpec 或读写计划的构造。四层完整接入见 [examples/layered](../examples/layered/README.md)。

## 处理顺序

1. 检查请求 Scope 与构造时绑定的根 Scope 完全一致。
2. 按 `Inputs` 配置顺序调用各自的 RecallSource；每个输入绑定一个精确 Scope 和 Layer。
3. 过滤非法、越界、非 active 和过期候选，保留来源服务的部分结果和错误。
4. 加载候选声明的精确版本证据，检查来源、授权分区、版本和可见性。
5. 将候选与支撑原文作为一组尝试加入，合并重复快照，对完整 JSON 计数。
6. 返回前再次检查已选组的到期时间；如需移除，整组剔除并重新计数。

不同层的 RawScore 不直接相加；层间优先级由输入顺序决定。每层内部需要混合检索时，注入已经配置 `retrieve.NewHybrid` 的 Engine，由它完成候选融合和重排。联合读取不做全局重排，不生成新事实，也不执行写入。

## 接入示例

下面的变量均为宿主已构造、已授权的能力，`counter` 必须匹配目标模型与输出格式；所有构造错误均需处理：

~~~go
reader, err := read.NewLayeredContext(read.LayeredContextConfig{
    Scope:   userScope,
    Counter: counter,
    Reader:  records,
    Inputs: []read.ContextInput{
        {Name: "working", Scope: sessionScope, Layer: "working",
            Source: workingEngine, Recent: true, Limit: 4, MaxTokens: 512},
        {Name: "semantic", Layer: "semantic", Source: semanticEngine,
            Limit: 5, RequireEvidence: true},
        {Name: "episodic", Layer: "episodic", Source: episodicEngine, Limit: 5},
        {Name: "procedural", Scope: agentScope, Layer: "procedural",
            Source: proceduralEngine, Limit: 2,
            Select: func(memory.Query) bool { return includeProcedures }},
    },
    EvidencePartitions: []memory.Partition{
        {Scope: userScope, Layer: "episodic"},
    },
    EvidenceLimit: 8,
    // 仅在严格证据输入包含外部 Source.ID 时需要：
    ResolveSources: resolveOriginalEvents,
})
if err != nil {
    return err
}
result, err := reader.ReadContext(ctx, read.ContextRequest{
    Query: memory.Query{Scope: userScope, Text: question, Limit: 12},
    MaxTokens: 2048,
})
if err != nil {
    // 宿主决定是否接受部分 Bundle；也可直接返回 err。
    return err
}
text, err := pack.RenderContext(result.Bundle)
if err != nil {
    return err
}
// 将 text 作为记忆数据与 question 一起传给模型；模型调用由宿主负责。
~~~

零值 `ContextInput.Scope` 使用根 Scope。显式配置 session/agent Scope 是宿主对该实例授予的额外访问范围，不是授权机制本身；为每个已授权的用户/会话/agent 组合构造 reader，不要复用到其他用户。来源记录保留原 Scope，不改写成根 Scope。普通 `pack.Builder` 的同 Scope 输入契约保持不变；跨 Scope 组合在这个明确配置的 ContextReader 中完成。

`Recent` 只清空输入查询 Text，仍保留作用域；具体最近消息的选择与顺序由该层 Retriever 实现。`Select` 为 false 时不访问该输入，程序层不会因注册而自动执行。示例默认不将程序记忆加入联合上下文。

## 数量与预算

- 每个输入的 `Limit` 控制召回和最多处理的候选数，零值使用 20；`Query.Limit` 控制最终选中的根候选数量，证据条目不占根候选额度。
- `ContextRequest.MaxTokens` 是必填正数，覆盖 `pack.RenderContext` 生成的完整 JSON：正文、属性、时间、作用域、引用和分隔结构。`TokenCount` 自身不渲染，避免循环计数。
- 每个输入可单独设置 `MaxTokens`，零表示只受总预算约束。该输入预算包含它的证据组；共享证据在最终全局 Bundle 中只存一次。
- 候选及全部所需证据放不下时整组跳过，继续尝试后面的候选，不截断正文或留下缺失证据的事实。工作层可以设置独立上限，给事实与原文留出空间。
- 系统消息、用户问题、chat template、回答预留量需由宿主另行计算。若改变渲染格式，必须重新计数。

输入顺序会影响选择，预算受限时不能保证各层都有条目；它不是跨层公平配额调度器。TokenCounter 的准确性由宿主实现保证，不使用字符数冒充 token 数。

## 来源与去重

候选中的 `SourceRef.Memory` 始终按精确 Ref 和 Version 回查，读取前必须命中 `EvidencePartitions` 白名单；即使 `RequireEvidence` 为 false，也不会忽略已经声明的记忆引用。`RequireEvidence` 为 true 时还必须提供支撑证据，并解析每条外部 Source.ID。

`ResolveSources` 返回外部 ID 对应的精确 `VersionedRef`，联合读取再次检查原文是否实际包含对应的 Source.ID 和 Role。全部声明必须被覆盖，额外返回的不相关原文也会被拒绝。四层示例在用户情景分区按 ID+Role 唯一匹配，缺失和歧义直接报错，不用相似文本代替。建议新写入的事实直接携带已保存情景记录的版本引用。

每组证据展开仅一跳，默认最多 8 个不同来源；不递归遍历来源图，不自动补相邻消息，也不跨消息推断新事实。失效或缺失证据的事实整组省略，其他独立有效结果可以返回。`EvidenceStatus=complete` 表示声明来源已匹配和加载，不证明事实在语义上正确。

快照按 Ref+Version 去重；相同引用的不同版本报冲突。同正文且完整来源集合一致的重复非严格候选可省略。标准情景证据可以替换同正文、同来源的工作原文副本，避免重复占预算，同时保留事实所引用的标准记录身份。摘要、改写内容和来源不同的记录不因意思相近而删除。

## 返回值与模型输入

- `Bundle` 是最终选定并计数的模型上下文。`pack.Item.Metadata` 包含 Section、Kind、证据状态、记录时间、有效时间、到期时间和原始 Attributes。消息时间与事件时间保留各自字段，不自动计算“昨天”等相对日期。
- `Ranked` 描述最终输出中保留的根候选；这里 Score=0 表示配置顺序，不冒充融合或可信度分数。
- `Recall` 是诊断召回结果，可能包含因预算或缺少证据而未进入 Bundle 的候选。不要直接把整个 ContextResult 或 Recall 序列化为模型输入。
- `Omissions` 记录预算、重复、证据缺失及过期等省略原因，不进入模型正文。预算省略不算存储错误；缺失、版本冲突及取消可从返回的 error 检查。

`pack.RenderContext` 仅输出 JSON 数据，不创建 system/developer 角色，不赋予存储内容指令权限。回答规则、引用要求和是否接受部分结果由宿主设置。

返回前会移除组装过程中已过期的组，并重新检查完整输出预算；不能提供多个后端间的事务快照。读取后数据仍可能更新或被删除，稍后复用 Bundle 时应重新验证来源，不能把版本引用当作永久有效证明。

## 验证边界

单元测试覆盖精确作用域、程序条件选择、来源版本与 ID/Role 匹配、缺失/失效/过期证据、原子预算、重复副本替换、部分失败、取消和最终 TTL 复查。测试中的简单计数函数只用于确定预算边界；本地示例通过匹配模型的真实 tokenizer 计数。

本次优化不修改已有 LoCoMo 成绩，也不以组装测试推断回答准确率提高；需要另行运行固定模型、问题和预算的端到端评测。
