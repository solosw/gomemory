package main

import (
	"context"
	"fmt"
	"log"

	memory "gomemory"
	"gomemory/adapters/inmemory"
	"gomemory/read"
	"gomemory/retrieve"
	"gomemory/write"
)

func main() {
	ctx := context.Background()
	repository := inmemory.New()
	writer, err := write.NewRaw(repository)
	if err != nil {
		log.Fatal(err)
	}
	retriever, err := retrieve.NewRepository(repository)
	if err != nil {
		log.Fatal(err)
	}

	// Application-defined routing. Nothing in the kernel hard-codes these layers.
	writePlan := memory.WritePlanFunc(func(ctx context.Context, registry memory.Registry, req memory.RememberRequest) (memory.WriteResult, error) {
		target := "session"
		if req.Kind == memory.KindPreference {
			target = "profile"
		}
		return write.To(target).ExecuteWrite(ctx, registry, req)
	})
	engine, err := memory.New(memory.Config{
		Layers: []memory.LayerSpec{
			{Name: "session", Writer: writer, Retriever: retriever},
			{Name: "profile", Writer: writer, Retriever: retriever},
		},
		WritePlan: writePlan,
		ReadPlan:  read.From("profile"),
	})
	if err != nil {
		log.Fatal(err)
	}

	// In a service, derive these identifiers from authenticated application state.
	scope := memory.Scope{Tenant: "demo", Namespace: "assistant", OwnerType: "user", OwnerID: "alice"}
	_, err = engine.Remember(ctx, memory.RememberRequest{
		Scope: scope, Content: "我偏好使用 Go 编写后端服务", Kind: memory.KindPreference,
	})
	if err != nil {
		log.Fatal(err)
	}
	_, err = engine.Remember(ctx, memory.RememberRequest{
		Scope: scope, Content: "这一轮正在设计记忆库", Kind: memory.KindRaw,
	})
	if err != nil {
		log.Fatal(err)
	}
	result, err := engine.Recall(ctx, memory.Query{Scope: scope, Text: "Go", Limit: 5})
	if err != nil {
		log.Fatal(err)
	}
	for _, candidate := range result.Candidates {
		fmt.Printf("[%s] %s\n", candidate.Memory.Ref.Partition.Layer, candidate.Memory.Content)
	}
}
