package main

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"fmt"

	memory "gomemory"
	"gomemory/adapters/local"
	"gomemory/rank"
	"gomemory/read"
	"gomemory/retrieve"
	"gomemory/store"
	"gomemory/write"
)

func normalizeRetrievalConfig(c *config) error {
	if c.Retrieval == "" {
		c.Retrieval = "semantic"
	}
	if c.Retrieval != "semantic" && c.Retrieval != "hybrid" && c.Retrieval != "hybrid-rerank" && c.Retrieval != "hybrid-graph-rerank" && c.Retrieval != "compare" {
		return fmt.Errorf("retrieval must be semantic, hybrid, hybrid-rerank, hybrid-graph-rerank or compare")
	}
	if (c.Retrieval == "compare" || c.Retrieval == "hybrid-graph-rerank") && (c.Facts || c.Offline || (c.ChatProvider != "" && c.ChatProvider != "ollama")) {
		return fmt.Errorf("compare requires local Ollama raw mode; facts, offline and remote chat are not supported")
	}
	if c.Retrieval == "hybrid-graph-rerank" {
		c.Graph = true
	}
	if c.Graph && c.Retrieval != "compare" && c.Retrieval != "hybrid-graph-rerank" {
		return fmt.Errorf("graph requires compare or hybrid-graph-rerank retrieval")
	}
	if c.Reranker == "" {
		c.Reranker = "crossencoder"
	}
	if c.RerankURL == "" {
		c.RerankURL = "http://127.0.0.1:8766"
	}
	if c.RerankModel == "" {
		c.RerankModel = "BAAI/bge-reranker-base"
	}
	if c.Reranker != "crossencoder" && c.Reranker != "llm" {
		return fmt.Errorf("reranker must be crossencoder or llm")
	}
	if c.CandidateLimit < 0 {
		return fmt.Errorf("candidate-limit must be non-negative")
	}
	if c.CandidateLimit == 0 {
		c.CandidateLimit = 50
	}
	if c.Offline && c.Retrieval != "semantic" {
		return fmt.Errorf("offline substring smoke cannot stand in for BM25 + vector hybrid retrieval")
	}
	return nil
}

// The composition lives in the benchmark, leaving core APIs and local defaults
// unchanged. BM25 scans the same authoritative memories used by vector recall.
func benchmarkRetriever(c config, records store.Repository, vector memory.Retriever) (memory.Retriever, error) {
	if c.Retrieval == "" || c.Retrieval == "semantic" {
		return vector, nil
	}
	if c.Retrieval != "hybrid" && c.Retrieval != "hybrid-rerank" {
		return nil, fmt.Errorf("unsupported retrieval %q", c.Retrieval)
	}
	text, err := retrieve.NewBM25(retrieve.BM25Config{Repository: records, K1: 1.2, B: .75})
	if err != nil {
		return nil, err
	}
	fuser, err := rank.NewRRF(rank.RRFConfig{Constant: 60, Weights: map[string]float64{"vector": 1, "text": 1}})
	if err != nil {
		return nil, err
	}
	var reranker rank.Reranker
	if c.Retrieval == "hybrid-rerank" {
		reranker = c.rerankImplementation
		if reranker == nil {
			return nil, fmt.Errorf("reranker must be selected before building hybrid-rerank")
		}
	}
	return retrieve.NewHybrid(retrieve.HybridConfig{Vector: vector, Text: text, Fuser: fuser, Reranker: reranker, CandidateLimit: max(c.TopK, c.CandidateLimit), FusionLimit: max(c.TopK, c.CandidateLimit)})
}

func localRetrievalEngine(ctx context.Context, c config, runtime *local.Runtime) (*memory.Engine, error) {
	if c.Retrieval == "" || c.Retrieval == "semantic" {
		return runtime.Engine, nil
	}
	space, err := runtime.Models.Space(ctx)
	if err != nil {
		return nil, err
	}
	vector, err := retrieve.NewSemantic(retrieve.SemanticConfig{Embedder: runtime.Models, Space: space, Reader: runtime.Records, Index: runtime.Vectors, SearchLimit: c.TopK})
	if err != nil {
		return nil, err
	}
	selected, err := benchmarkRetriever(c, runtime.Records, vector)
	if err != nil {
		return nil, err
	}
	writer, err := write.BindProcessor(runtime.Processor, func(ctx context.Context, _ memory.WriteRequest) (string, error) {
		if err := ctx.Err(); err != nil {
			return "", err
		}
		var id [16]byte
		if _, err := rand.Read(id[:]); err != nil {
			return "", err
		}
		return hex.EncodeToString(id[:]), nil
	})
	if err != nil {
		return nil, err
	}
	return memory.New(memory.Config{Layers: []memory.LayerSpec{{Name: "locomo", Writer: writer, Retriever: selected}}, WritePlan: write.To("locomo"), ReadPlan: read.From("locomo")})
}
