// This example performs real API calls only when explicitly run. Supply model
// credentials via the environment; tests only compile this command.
package main

import (
	"context"
	"crypto/rand"
	"flag"
	"fmt"
	"os"
	"time"

	memory "gomemory"
	"gomemory/adapters/inmemory"
	"gomemory/adapters/openai"
	"gomemory/embedding"
	"gomemory/examples/capabilities"
	"gomemory/read"
	"gomemory/resolve"
	"gomemory/write"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func run() error {
	base := flag.String("base-url", os.Getenv("OPENAI_BASE_URL"), "API root including version prefix; empty uses OpenAI /v1")
	chat := flag.String("chat-model", "gpt-4o-mini", "Chat Completions model supporting strict structured output")
	embed := flag.String("embedding-model", "text-embedding-3-small", "embedding model")
	spaceID := flag.String("space-id", "", "required pinned model/configuration space identifier")
	dims := flag.Int("dimensions", 1536, "expected embedding dimensions")
	sendDims := flag.Bool("send-dimensions", false, "send dimensions parameter; model must support it")
	content := flag.String("content", "我偏好使用 Go 开发后端服务", "text to extract and remember")
	query := flag.String("query", "用户喜欢用什么语言开发后端？", "semantic query")
	flag.Parse()
	if *spaceID == "" {
		return fmt.Errorf("-space-id is required; pin the embedding model revision, dimensions and preprocessing")
	}
	space := embedding.Space{ID: *spaceID, Dimensions: *dims, Metric: embedding.MetricCosine}
	client, err := openai.New(openai.Config{BaseURL: *base, APIKey: os.Getenv("OPENAI_API_KEY"), ChatModel: *chat, EmbeddingModel: *embed, Space: space, SendDimensions: *sendDims, MaxOutputTokens: 1024})
	if err != nil {
		return err
	}
	records := inmemory.New()
	vectors, err := inmemory.NewVectorIndex(space)
	if err != nil {
		return err
	}
	layer, err := capabilities.SemanticLayer("facts", capabilities.SemanticDependencies{
		Embedder: client, Space: space, Extractor: client, Resolver: resolve.Append(), Records: records, Committer: records, VectorReader: vectors, VectorWriter: vectors,
		OperationID: func(ctx context.Context, _ memory.WriteRequest) (string, error) {
			if err := ctx.Err(); err != nil {
				return "", err
			}
			var id [16]byte
			if _, err := rand.Read(id[:]); err != nil {
				return "", err
			}
			return fmt.Sprintf("%x", id), nil
		},
	})
	if err != nil {
		return err
	}
	engine, err := memory.New(memory.Config{Layers: []memory.LayerSpec{layer}, WritePlan: write.To("facts"), ReadPlan: read.From("facts")})
	if err != nil {
		return err
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	scope := memory.Scope{Tenant: "example", Namespace: "openai", OwnerType: "user", OwnerID: "alice"}
	saved, err := engine.Remember(ctx, memory.RememberRequest{Scope: scope, Content: *content, Sources: []memory.SourceRef{{ID: "message-1", Role: "user"}}})
	if err != nil {
		return fmt.Errorf("remember (%d confirmed records; inspect partial commit before retry): %w", len(saved.Memories), err)
	}
	recalled, err := engine.Recall(ctx, memory.Query{Scope: scope, Text: *query, Limit: 5})
	if err != nil {
		return err
	}
	fmt.Printf("saved=%d recalled=%d\n", len(saved.Memories), len(recalled.Candidates))
	for _, candidate := range recalled.Candidates {
		fmt.Printf("[%s] %s\n", candidate.Memory.Kind, candidate.Memory.Content)
	}
	return nil
}
