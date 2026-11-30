package main

import (
	"bufio"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	memory "gomemory"
	"gomemory/rank"
	"gomemory/retrieve"
)

func TestCompareWritesOnceAndCapturesFullStages(t *testing.T)      { testCompareStages(t, false, false) }
func TestCompareGraphWritesOnceAndCapturesFullStages(t *testing.T) { testCompareStages(t, true, false) }
func TestGraphOnlyWritesOnceAndCapturesStages(t *testing.T)        { testCompareStages(t, true, true) }
func testCompareStages(t *testing.T, withGraph, graphOnly bool) {
	c := fixture(t)
	c.Graph = withGraph
	modes := []string{"semantic", "hybrid", "hybrid-rerank"}
	if withGraph {
		modes = append(modes, "hybrid-graph-rerank")
	}
	c.Offline = false
	c.ChatModel = "chat"
	c.EmbeddingModel = "embed"
	c.SpaceID = "embed:fixed"
	c.Dimensions = 2
	c.Retrieval = "compare"
	rerankCount := len(modes) - 2
	if graphOnly {
		c.Retrieval = "hybrid-graph-rerank"
		c.Graph = false
		modes = []string{"hybrid-graph-rerank"}
		rerankCount = 1
	}
	c.Reranker = "crossencoder"
	c.RerankModel = "test-cross"
	c.CandidateLimit = 50
	c.TopK = 10
	c.ContextChars = 12000
	c.Timeout = time.Second
	corpus, err := os.Create(c.Corpus)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 60; i++ {
		if err := json.NewEncoder(corpus).Encode(turn{ConversationID: "c1", SessionID: "session_1", TurnID: fmt.Sprintf("D1:%d", i), Timestamp: "2023-01-01", Speaker: "A", Content: fmt.Sprintf("A went camping near meadow number %d", i)}); err != nil {
			t.Fatal(err)
		}
	}
	corpus.Close()
	if err := os.WriteFile(c.Questions, []byte(`{"conversation_id":"c1","question_id":"q1","question":"Where has A camped?","answer":"GOLD_SECRET_NEVER_SEND","category":4,"evidence":["EVIDENCE_SECRET_NEVER_SEND"]}`+"\n"), 0644); err != nil {
		t.Fatal(err)
	}
	var embeddings, answers, reranks, selects atomic.Int32
	model := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Path == "/api/tags" {
			fmt.Fprint(w, `{"models":[{"name":"chat:latest","digest":"chat-sha"},{"name":"embed:latest","digest":"embed-sha"}]}`)
			return
		}
		payload, ok := retrievalPayload(t, r)
		if !ok {
			http.Error(w, "invalid", 400)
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
			if format, ok := payload["format"].(map[string]any); ok {
				if properties, ok := format["properties"].(map[string]any); ok && properties["searches"] != nil {
					if _, ok := payload["options"].(map[string]any)["num_ctx"]; ok {
						t.Error("planner requested a long context window")
					}
					schema := properties["searches"].(map[string]any)
					fields := schema["items"].(map[string]any)["properties"].(map[string]any)
					if schema["maxItems"] != float64(2) || fields["entity"].(map[string]any)["maxLength"] != float64(63) || fields["attribute"].(map[string]any)["maxLength"] != float64(96) {
						t.Error("planner search budget missing")
					}
					selects.Add(1)
					content := `{"searches":[]}`
					if graphOnly {
						content = `{"searches":[{"entity":"meadow","attribute":"complementary memories"}]}`
					}
					json.NewEncoder(w).Encode(map[string]any{"message": map[string]string{"role": "assistant", "content": content}, "done": true, "done_reason": "stop"})
					return
				}
			}
			answers.Add(1)
			json.NewEncoder(w).Encode(map[string]any{"message": map[string]string{"role": "assistant", "content": "meadow"}, "done": true, "done_reason": "stop"})
		default:
			http.Error(w, "unexpected", 404)
		}
	}))
	defer model.Close()
	c.Host = model.URL
	cross := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Path == "/health" {
			fmt.Fprint(w, `{"model":"test-cross","revision":"test-revision","device":"cpu","max_length":512}`)
			return
		}
		if r.URL.Path != "/rerank" && r.URL.Path != "/score" {
			http.Error(w, "unexpected", 404)
			return
		}
		reranks.Add(1)
		payload, ok := retrievalPayload(t, r)
		if !ok {
			http.Error(w, "invalid", 400)
			return
		}
		documents := payload["documents"].([]any)
		if len(documents) == 0 || len(documents) > 125 || (!withGraph && len(documents) != 50) || int(payload["top_n"].(float64)) != len(documents) {
			t.Errorf("rerank did not receive full fusion pool: %+v", payload)
		}
		results := make([]map[string]any, len(documents))
		for i := range results {
			results[i] = map[string]any{"index": i, "score": float64(i)}
		}
		json.NewEncoder(w).Encode(map[string]any{"results": results})
	}))
	defer cross.Close()
	c.RerankURL = cross.URL
	if err := run(context.Background(), c); err != nil {
		t.Fatal(err)
	}
	expectedEmbeddings := 60 + len(modes)
	if graphOnly {
		expectedEmbeddings++
	}
	if embeddings.Load() != int32(expectedEmbeddings) || answers.Load() != int32(len(modes)) || reranks.Load() < int32(rerankCount) {
		t.Fatalf("writes repeated or unexpected calls: embeds=%d answers=%d reranks=%d", embeddings.Load(), answers.Load(), reranks.Load())
	}
	expectedSelects := int32(0)
	if withGraph {
		expectedSelects = 1
	}
	if selects.Load() != expectedSelects {
		t.Fatal("wrong missing-fact planner calls")
	}
	data, err := os.ReadFile(c.Output + ".report.json")
	if err != nil {
		t.Fatal(err)
	}
	var r compareReport
	if err := json.Unmarshal(data, &r); err != nil {
		t.Fatal(err)
	}
	if r.Status != "completed" || r.WritesAttempted != 60 || r.WritesConfirmed != 60 || r.MemoriesConfirmed != 60 || len(r.Runs) != len(modes) {
		t.Fatalf("bad common report: %+v", r)
	}
	snapshot, err := os.ReadFile(r.SnapshotPath)
	if err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(snapshot)
	if r.SnapshotSHA != hex.EncodeToString(sum[:]) {
		t.Fatal("snapshot hash differs from actual frozen records")
	}
	snapshotRefs := map[memory.MemoryRef]uint64{}
	for _, line := range strings.Split(strings.TrimSpace(string(snapshot)), "\n") {
		var m memory.Memory
		if err := json.Unmarshal([]byte(line), &m); err != nil {
			t.Fatal(err)
		}
		snapshotRefs[m.Ref] = m.Version
	}
	if withGraph {
		gr := r.Runs["hybrid-graph-rerank"]
		data, err := os.ReadFile(c.Output + ".graph.json")
		if err != nil {
			t.Fatal(err)
		}
		sum := sha256.Sum256(data)
		if gr.GraphSHA != hex.EncodeToString(sum[:]) || gr.GraphEdges < 59 || gr.GraphPolicy == "" {
			t.Fatal("graph audit metadata missing")
		}
	}
	for _, mode := range modes {
		report := r.Runs[mode]
		if report.Status != "completed" || report.SnapshotSHA != r.SnapshotSHA || report.Answered != 1 || report.WritesConfirmed != 60 || len(report.Queries) != 1 {
			t.Fatalf("bad mode %s: %+v", mode, report)
		}
		if mode != "semantic" && (!strings.Contains(report.LexicalConfiguration, "Porter") || report.PerChannelCandidates != 50) {
			t.Fatalf("wrong library analyzer metadata: %+v", report)
		}
		if mode == "hybrid-rerank" && (report.Reranker != "crossencoder" || report.RerankModel != "test-cross" || report.FallbackReason != "" || !strings.Contains(string(report.RerankHealth), "test-revision")) {
			t.Fatalf("wrong actual model metadata: %+v", report)
		}
		output, err := os.ReadFile(c.Output + "." + mode + ".jsonl")
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(string(output), "meadow") || strings.Contains(string(output), "GOLD_SECRET") {
			t.Fatalf("bad predictions %s", output)
		}
	}
	traceFile, err := os.Open(r.TracePath)
	if err != nil {
		t.Fatal(err)
	}
	defer traceFile.Close()
	scanner := bufio.NewScanner(traceFile)
	scanner.Buffer(make([]byte, 4096), 1<<20)
	n := 0
	for scanner.Scan() {
		var trace queryTrace
		if err := json.Unmarshal(scanner.Bytes(), &trace); err != nil {
			t.Fatal(err)
		}
		n++
		if trace.Mode == "hybrid-graph-rerank" {
			if trace.Subgraph == nil || len(trace.Subgraph.Nodes) < len(trace.Stages["final"]) || len(trace.Subgraph.Traversals) != 1 || !trace.Subgraph.Truncated {
				t.Fatal("structured subgraph trace missing")
			}
			for _, node := range trace.Subgraph.Nodes {
				if snapshotRefs[node.Ref] != node.Version {
					t.Fatal("non-authoritative subgraph node")
				}
			}
		}
		if graphOnly && (len(trace.ExecutedQueries) != 1 || len(trace.Stages["query-1-reranked"]) != 50) {
			t.Fatal("followup trace missing")
		}
		if len(trace.Stages["vector"]) != 50 || len(trace.Stages["final"]) != 10 {
			t.Fatalf("candidate/final budgets incorrect: %+v", trace)
		}
		expectedFusion := 50
		if trace.Mode == "hybrid-graph-rerank" {
			union := map[memory.MemoryRef]bool{}
			for _, name := range []string{"vector", "bm25"} {
				for _, item := range trace.Stages[name] {
					union[item.Ref] = true
				}
			}
			expectedFusion = len(union)
			if len(trace.Stages["reranked"]) != expectedFusion {
				t.Fatal("initial BGE rerank lost fusion candidates")
			}
			if trace.Context == nil || len(trace.Context.Graph.Nodes) != len(trace.Stages["final"]) || trace.Context.Chars > c.ContextChars || trace.AnswerUser != graphAnswerMessages("Where has A camped?", trace.Context.Text)[1].Content {
				t.Fatal("actual evidence context not bound to model request")
			}
			for i, node := range trace.Context.Graph.Nodes {
				if node.Ref != trace.Stages["final"][i].Ref || snapshotRefs[node.Ref] != node.Version {
					t.Fatal("actual final context differs from frozen source")
				}
			}
		}
		if trace.Mode != "semantic" && (len(trace.Stages["bm25"]) != 50 || len(trace.Stages["fused"]) != expectedFusion) {
			t.Fatalf("fusion stages not captured in full: %+v", trace)
		}
		if trace.Mode == "hybrid-rerank" && len(trace.Stages["reranked"]) != 50 {
			t.Fatal("reranked trace truncated before final top-k")
		}
		for _, stage := range trace.Stages {
			for _, item := range stage {
				if snapshotRefs[item.Ref] != item.Version {
					t.Fatalf("trace did not use shared snapshot: %+v", item)
				}
			}
		}
	}
	if err := scanner.Err(); err != nil {
		t.Fatal(err)
	}
	if graphOnly {
		for _, mode := range []string{"semantic", "hybrid", "hybrid-rerank"} {
			if _, err := os.Stat(c.Output + "." + mode + ".jsonl"); !os.IsNotExist(err) {
				t.Fatal("graph-only emitted baseline artifacts")
			}
		}
	}
	if n != len(modes) {
		t.Fatalf("trace count=%d", n)
	}
	if err := run(context.Background(), c); err == nil {
		t.Fatal("compare overwrote existing artifacts")
	}
}

type quotaTestRetriever func(context.Context, memory.RetrieveRequest) ([]memory.Candidate, error)

func (f quotaTestRetriever) Retrieve(ctx context.Context, r memory.RetrieveRequest) ([]memory.Candidate, error) {
	return f(ctx, r)
}
func TestDecodeMissingFactPlan(t *testing.T) {
	out, err := decodeMissingFactPlan(`{"searches":[{"entity":" Mira ","attribute":" origin country "}]}`)
	if err != nil || len(out) != 1 || out[0] != "Mira origin country" {
		t.Fatalf("bad query: %v %v", out, err)
	}
	out, err = decodeMissingFactPlan(`{"searches":[]}`)
	if err != nil || len(out) != 0 {
		t.Fatal("empty plan rejected")
	}
	invalid := []string{`{}`, `null`, `{"searches":null}`, `{"searches":[],"answer":"invented"}`, `{"searches":[{"entity":"Mira","attribute":7}]}`, `{"searches":[{"entity":"Mira","attribute":" "}]}`, `{"searches":[{"entity":"Mira","attribute":"country","scope":"foreign"}]}`, strings.Repeat(" ", 4097), fmt.Sprintf(`{"searches":[{"entity":%q,"attribute":"country"}]}`, strings.Repeat("x", 64)), fmt.Sprintf(`{"searches":[{"entity":"Mira","attribute":%q}]}`, strings.Repeat("x", 97)), `{"searches":[{"entity":"a","attribute":"x"},{"entity":"b","attribute":"y"},{"entity":"c","attribute":"z"}]}`}
	for i, raw := range invalid {
		if _, err := decodeMissingFactPlan(raw); err == nil {
			t.Fatalf("accepted invalid plan %d", i)
		}
	}
}

func TestGraphFusionRetainsSingleChannelTails(t *testing.T) {
	p := memory.Partition{Scope: scope("c1"), Layer: "locomo"}
	channel := func(prefix string) memory.Retriever {
		return cappedRetriever{limit: 50, base: quotaTestRetriever(func(_ context.Context, r memory.RetrieveRequest) ([]memory.Candidate, error) {
			if r.Limit != 50 {
				t.Fatalf("per-channel quota changed to %d", r.Limit)
			}
			out := []memory.Candidate{}
			for i := 0; i < 50; i++ {
				out = append(out, memory.Candidate{Memory: memory.Memory{Ref: memory.MemoryRef{Partition: p, ID: fmt.Sprintf("%s-%02d", prefix, i)}, Version: 1, Status: memory.StatusActive, Content: prefix}, RawScore: 1})
			}
			return out, nil
		})}
	}
	fuser, err := rank.NewRRF(rank.RRFConfig{Constant: 60})
	if err != nil {
		t.Fatal(err)
	}
	base, err := retrieve.NewHybrid(retrieve.HybridConfig{Vector: channel("vector"), Text: channel("text"), Fuser: fuser, CandidateLimit: 50, FusionLimit: 100})
	if err != nil {
		t.Fatal(err)
	}
	got, err := base.Retrieve(context.Background(), memory.RetrieveRequest{Query: memory.Query{Scope: p.Scope, Text: "query", Limit: 100}, Layer: p.Layer})
	if err != nil || len(got) != 100 {
		t.Fatalf("channel tails lost before graph: %d %v", len(got), err)
	}
	seen := map[string]bool{}
	for _, c := range got {
		seen[c.Memory.Ref.ID] = true
	}
	if !seen["vector-49"] || !seen["text-49"] {
		t.Fatal("one-channel tail dropped")
	}
}

func TestCompareRejectsUnsupportedModesBeforeOutputs(t *testing.T) {
	for _, mutate := range []func(*config){func(c *config) { c.Facts = true }, func(c *config) { c.Offline = true }, func(c *config) { c.ChatProvider = "openai" }} {
		c := fixture(t)
		c.Offline = false
		c.Retrieval = "compare"
		mutate(&c)
		if err := run(context.Background(), c); err == nil {
			t.Fatal("unsupported compare accepted")
		}
		if _, err := os.Stat(c.Output + ".report.json"); !os.IsNotExist(err) {
			t.Fatalf("invalid compare created report: %v", err)
		}
	}
}

func TestRerankerPreflightFallbackIsExplicitAndStable(t *testing.T) {
	down := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { http.Error(w, "missing", 503) }))
	defer down.Close()
	c := config{Reranker: "crossencoder", RerankURL: down.URL, RerankModel: "bge", ChatModel: "qwen"}
	selection, err := selectReranker(context.Background(), c, down.Client(), func(context.Context, string) (string, error) { return `{"scores":[]}`, nil })
	if err != nil || selection.Strategy != "llm" || selection.Model != "qwen" || !strings.Contains(selection.FallbackReason, "HTTP 503") || selection.Implementation == nil {
		t.Fatalf("fallback not explicit: %+v %v", selection, err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := selectReranker(ctx, c, down.Client(), func(context.Context, string) (string, error) { t.Fatal("cancelled call used LLM"); return "", nil }); err == nil {
		t.Fatal("cancelled preflight treated as model unavailability")
	}
}
