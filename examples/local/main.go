package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"time"

	memory "gomemory"
	"gomemory/adapters/ollama"
	"gomemory/local"
)

func main() {
	if err := run(); err != nil {
		log.Fatal(err)
	}
}

func run() (err error) {
	path := flag.String("db", "", "SQLite file; default .gomemory/memory.db")
	host := flag.String("host", "", "Ollama service URL; default local Ollama")
	chat := flag.String("chat-model", local.DefaultChatModel, "already installed chat model")
	embedding := flag.String("embedding-model", local.DefaultEmbeddingModel, "already installed embedding model")
	content := flag.String("content", "", "content to save; empty performs only recall")
	query := flag.String("query", "用户偏好什么编程语言？", "semantic query")
	facts := flag.Bool("facts", false, "extract facts before storing supplied content")
	summarize := flag.Bool("summarize", false, "persist a summary of memories saved by this invocation")
	timeout := flag.Duration("timeout", 5*time.Minute, "total operation timeout")
	flag.Parse()
	if *summarize && *content == "" {
		return fmt.Errorf("-summarize requires -content")
	}
	ctx, cancel := context.WithTimeout(context.Background(), *timeout)
	defer cancel()
	client, err := local.Open(ctx, local.Config{Path: *path, Ollama: ollama.Config{BaseURL: *host, ChatModel: *chat, EmbeddingModel: *embedding}})
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, client.Close()) }()
	scope := memory.Scope{Tenant: "example", Namespace: "local", OwnerType: "user", OwnerID: "alice"}
	var saved memory.WriteResult
	if *content != "" {
		request := memory.RememberRequest{Scope: scope, Content: *content, Sources: []memory.SourceRef{{ID: "cli-input", Role: "user"}}}
		if *facts {
			saved, err = client.RememberFacts(ctx, request)
		} else {
			saved, err = client.Remember(ctx, request)
		}
		for _, record := range saved.Memories {
			fmt.Printf("saved [%s] %s v%d: %s\n", record.Kind, record.Ref.ID, record.Version, record.Content)
		}
		if err != nil {
			return err
		}
	}
	if *summarize {
		if len(saved.Memories) == 0 {
			return fmt.Errorf("no saved source memories to summarize")
		}
		sources := make([]memory.VersionedRef, len(saved.Memories))
		for i, record := range saved.Memories {
			sources[i] = memory.VersionedRef{Ref: record.Ref, Version: record.Version}
		}
		summary, summaryErr := client.Summarize(ctx, local.SummaryRequest{Scope: scope, Sources: sources, MaxOutputTokens: 512, Instructions: "概括用户偏好和项目决策，保留来源。"})
		for _, record := range summary.Memories {
			fmt.Printf("saved [%s] %s v%d: %s\n", record.Kind, record.Ref.ID, record.Version, record.Content)
		}
		if summaryErr != nil {
			return summaryErr
		}
	}
	if *query != "" {
		result, recallErr := client.Recall(ctx, memory.Query{Scope: scope, Text: *query, Limit: 5})
		for _, candidate := range result.Candidates {
			fmt.Printf("recalled [%s] %s: %s\n", candidate.Memory.Kind, candidate.Memory.Ref.ID, candidate.Memory.Content)
		}
		if recallErr != nil {
			return recallErr
		}
	}
	return nil
}
