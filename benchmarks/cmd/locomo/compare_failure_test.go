package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestCompareRerankFailurePreservesSnapshotAndDoesNotSwitchModels(t *testing.T) {
	c := fixture(t)
	c.Offline = false
	c.ChatModel = "chat"
	c.EmbeddingModel = "embed"
	c.SpaceID = "embed:fixed"
	c.Dimensions = 2
	c.Retrieval = "compare"
	c.Reranker = "crossencoder"
	c.RerankModel = "test-cross"
	c.CandidateLimit = 50
	c.TopK = 2
	c.ContextChars = 12000
	c.Timeout = time.Second
	var embeddings, answers, reranks atomic.Int32
	model := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Path == "/api/tags" {
			fmt.Fprint(w, `{"models":[{"name":"chat:latest","digest":"chat-sha"},{"name":"embed:latest","digest":"embed-sha"}]}`)
			return
		}
		payload, ok := retrievalPayload(t, r)
		if !ok {
			http.Error(w, "bad", 400)
			return
		}
		switch r.URL.Path {
		case "/api/embed":
			embeddings.Add(1)
			inputs := payload["input"].([]any)
			vectors := make([][]float64, len(inputs))
			for i := range vectors {
				vectors[i] = []float64{1, 0}
			}
			json.NewEncoder(w).Encode(map[string]any{"embeddings": vectors})
		case "/api/chat":
			answers.Add(1)
			json.NewEncoder(w).Encode(map[string]any{"message": map[string]string{"role": "assistant", "content": "Go"}, "done": true, "done_reason": "stop"})
		default:
			http.Error(w, "bad", 404)
		}
	}))
	defer model.Close()
	c.Host = model.URL
	cross := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			w.Header().Set("Content-Type", "application/json")
			fmt.Fprint(w, `{"model":"test-cross","revision":"frozen-model"}`)
			return
		}
		reranks.Add(1)
		http.Error(w, "inference unavailable", 503)
	}))
	defer cross.Close()
	c.RerankURL = cross.URL
	err := run(context.Background(), c)
	if err == nil || !strings.Contains(err.Error(), "hybrid-rerank recall") {
		t.Fatalf("rerank failure was hidden: %v", err)
	}
	if embeddings.Load() != 5 || answers.Load() != 2 || reranks.Load() != 1 {
		t.Fatalf("runtime silently changed strategy or repeated writes: embeds=%d answers=%d reranks=%d", embeddings.Load(), answers.Load(), reranks.Load())
	}
	data, err := os.ReadFile(c.Output + ".report.json")
	if err != nil {
		t.Fatal(err)
	}
	var r compareReport
	if err := json.Unmarshal(data, &r); err != nil {
		t.Fatal(err)
	}
	if r.Status != "failed" || r.WritesConfirmed != 2 || r.MemoriesConfirmed != 2 || r.SnapshotSHA == "" {
		t.Fatalf("lost shared write outcome: %+v", r)
	}
	if r.Runs["semantic"].Status != "completed" || r.Runs["hybrid"].Status != "completed" || r.Runs["hybrid-rerank"].Status != "failed" {
		t.Fatalf("partial completion not preserved: %+v", r)
	}
	if r.Runs["hybrid-rerank"].Reranker != "crossencoder" || r.Runs["hybrid-rerank"].FallbackReason != "" {
		t.Fatalf("in-flight failure silently fell back: %+v", r.Runs["hybrid-rerank"])
	}
	output, err := os.ReadFile(c.Output + ".hybrid-rerank.jsonl")
	if err != nil || len(output) != 0 {
		t.Fatalf("failure manufactured an answer: %s %v", output, err)
	}
	if _, err := os.Stat(r.SnapshotPath); err != nil {
		t.Fatal("failed rerank removed committed snapshot")
	}
}
