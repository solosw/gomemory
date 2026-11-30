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
	repository := inmemory.New()
	writer, err := write.NewRaw(repository)
	if err != nil {
		log.Fatal(err)
	}
	retriever, err := retrieve.NewRepository(repository)
	if err != nil {
		log.Fatal(err)
	}

	// Preserve the original message, then route a second copy by explicit Kind.
	// This demonstrates orchestration; it does not infer or extract facts.
	writePlan := write.Sequence(
		write.Required("conversation", write.To("session")),
		write.Required("classified", write.Route(
			func(_ context.Context, req memory.RememberRequest) (string, error) {
				if req.Kind == memory.KindPreference {
					return "preference", nil
				}
				return "decision", nil
			},
			map[string]memory.WritePlan{
				"preference": write.To("profile"),
				"decision":   write.To("decisions"),
			},
		)),
	)
	readPlan := read.Parallel(2,
		read.Optional("recent", read.From("session")),
		read.Required("knowledge", read.Fallback(read.From("profile"), read.From("decisions"), 1)),
	)
	engine, err := memory.New(memory.Config{
		Layers: []memory.LayerSpec{
			{Name: "session", Writer: writer, Retriever: retriever},
			{Name: "profile", Writer: writer, Retriever: retriever},
			{Name: "decisions", Writer: writer, Retriever: retriever},
		},
		WritePlan: writePlan,
		ReadPlan:  readPlan,
	})
	if err != nil {
		log.Fatal(err)
	}
	ctx := context.Background()
	scope := memory.Scope{Tenant: "demo", Namespace: "assistant", OwnerType: "user", OwnerID: "alice"}
	for _, input := range []struct {
		content string
		kind    memory.Kind
	}{
		{"我偏好使用 Go", memory.KindPreference},
		{"项目决定使用 PostgreSQL", memory.KindFact},
	} {
		result, err := engine.Remember(ctx, memory.RememberRequest{Scope: scope, Content: input.content, Kind: input.kind})
		if err != nil {
			log.Fatalf("write failed after %d recorded memories: %v", len(result.Memories), err)
		}
	}
	result, err := engine.Recall(ctx, memory.Query{Scope: scope, Text: "PostgreSQL", Limit: 5})
	if err != nil {
		log.Fatal(err)
	}
	for _, candidate := range result.Candidates {
		fmt.Printf("[%s] %s\n", candidate.Memory.Ref.Partition.Layer, candidate.Memory.Content)
	}
	fmt.Println("Execution:")
	printBranches(result.Branches, "  ")
}

func printBranches(branches []memory.BranchResult, indent string) {
	for _, branch := range branches {
		fmt.Printf("%s%s: %s count=%d", indent, branch.Name, branch.Status, branch.Count)
		if branch.Reason != "" {
			fmt.Printf(" reason=%s", branch.Reason)
		}
		if branch.Err != nil {
			fmt.Printf(" error=%v", branch.Err)
		}
		fmt.Println()
		printBranches(branch.Children, indent+"  ")
	}
}
