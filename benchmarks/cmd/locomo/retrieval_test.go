package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"

	memory "gomemory"
	"gomemory/adapters/inmemory"
)

type retrievalVector struct {
	run func(context.Context, memory.RetrieveRequest) ([]memory.Candidate, error)
}

func (v *retrievalVector) Retrieve(ctx context.Context, req memory.RetrieveRequest) ([]memory.Candidate, error) {
	return v.run(ctx, req)
}

func TestBenchmarkRetrieverLexicalAddsCandidatesBeforeFinalLimit(t *testing.T) {
	ctx := context.Background()
	records := inmemory.New()
	partition := memory.Partition{Scope: scope("c1"), Layer: "locomo"}
	record := func(id, content string) memory.Memory {
		return memory.Memory{Ref: memory.MemoryRef{Partition: partition, ID: id}, Version: 1, Status: memory.StatusActive,
			Kind: memory.KindRaw, Content: content, Sources: []memory.SourceRef{{ID: id}}}
	}
	a := record("A", "unrelated concept")
	shared := record("B", "quasar")
	lexicalOnly := record("C", "quasar quasar")
	foreign := record("FOREIGN", "quasar quasar quasar")
	foreign.Ref.Partition.Scope = scope("c2")
	for _, record := range []memory.Memory{a, shared, lexicalOnly, foreign} {
		if _, err := records.Create(ctx, record); err != nil {
			t.Fatal(err)
		}
	}
	calls := 0
	vector := &retrievalVector{run: func(_ context.Context, req memory.RetrieveRequest) ([]memory.Candidate, error) {
		calls++
		if req.Scope != partition.Scope || req.Layer != partition.Layer || req.Text != "quasar" || req.Limit != 5 {
			t.Fatalf("vector path did not receive independent candidate quota/scope: %+v", req)
		}
		return []memory.Candidate{{Memory: a.Clone(), Channel: "vector", RawScore: 0.99}, {Memory: shared.Clone(), Channel: "vector", RawScore: 0.5}}, nil
	}}
	retriever, err := benchmarkRetriever(config{Retrieval: "hybrid", TopK: 3, CandidateLimit: 5}, records, vector)
	if err != nil {
		t.Fatal(err)
	}
	req := memory.RetrieveRequest{Query: memory.Query{Scope: partition.Scope, Text: "quasar", Limit: 3}, Layer: partition.Layer}
	candidates, err := retriever.Retrieve(ctx, req)
	if err != nil || len(candidates) != 3 {
		t.Fatalf("hybrid candidates: %+v %v", candidates, err)
	}
	foundLexical := false
	for _, candidate := range candidates {
		if candidate.Memory.Ref.Partition != partition || candidate.Channel != "hybrid-rrf" {
			t.Fatalf("bad boundary/channel: %+v", candidate)
		}
		if candidate.Memory.Ref == lexicalOnly.Ref {
			foundLexical = true
		}
	}
	if !foundLexical {
		t.Fatal("BM25 did not add the document absent from vector results")
	}
	if candidates[0].Memory.Ref != shared.Ref || math.Abs(candidates[0].RawScore-2.0/62) > 1e-15 {
		t.Fatalf("shared rank-two result was not boosted by both paths: %+v", candidates)
	}
	req.Limit = 1
	limited, err := retriever.Retrieve(ctx, req)
	if err != nil || len(limited) != 1 || limited[0].Memory.Ref != shared.Ref || calls != 2 {
		t.Fatalf("output limit applied before fusion: %+v %v calls=%d", limited, err, calls)
	}
	for _, mode := range []string{"", "semantic"} {
		got, err := benchmarkRetriever(config{Retrieval: mode}, records, vector)
		if err != nil || got != vector {
			t.Fatalf("semantic default no longer preserves original retriever: %T %v", got, err)
		}
	}
}

func TestNormalizeRetrievalAndInvalidRunsDoNotCreateOutputs(t *testing.T) {
	defaults := config{}
	if err := normalizeRetrievalConfig(&defaults); err != nil || defaults.Retrieval != "semantic" || defaults.CandidateLimit != 50 {
		t.Fatalf("default normalization: %+v %v", defaults, err)
	}
	explicit := config{Retrieval: "hybrid", CandidateLimit: 7}
	if err := normalizeRetrievalConfig(&explicit); err != nil || explicit.CandidateLimit != 7 {
		t.Fatalf("explicit quota changed: %+v %v", explicit, err)
	}
	for _, tc := range []struct {
		name   string
		mutate func(*config)
	}{
		{"unknown retrieval", func(c *config) { c.Retrieval = "unknown" }},
		{"negative quota", func(c *config) { c.CandidateLimit = -1 }},
		{"offline hybrid", func(c *config) { c.Retrieval = "hybrid" }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := fixture(t)
			tc.mutate(&c)
			if err := run(context.Background(), c); err == nil {
				t.Fatal("invalid retrieval configuration accepted")
			}
			for _, path := range []string{c.Output, c.Output + ".report.json", c.Output + ".questions.jsonl"} {
				if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
					t.Fatalf("invalid configuration created %s: %v", path, err)
				}
			}
		})
	}
}

func retrievalPayload(t *testing.T, r *http.Request) (map[string]any, bool) {
	t.Helper()
	var payload map[string]any
	if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
		t.Error(err)
		return nil, false
	}
	data, err := json.Marshal(payload)
	if err != nil {
		t.Error(err)
		return nil, false
	}
	for _, forbidden := range []string{"GOLD_SECRET_NEVER_SEND", "EVIDENCE_SECRET_NEVER_SEND", "private second conversation"} {
		if strings.Contains(string(data), forbidden) {
			t.Errorf("model request leaked evaluation/private content: %s", forbidden)
		}
	}
	return payload, true
}

func TestRunHybridRetrievalLocalAndOpenAIComposition(t *testing.T) {
	for _, tc := range []struct {
		provider, mode string
		facts          bool
	}{
		{"ollama", "", false},
		{"ollama", "hybrid", false},
		{"ollama", "hybrid", true},
		{"openai", "hybrid", false},
		{"openai", "hybrid", true},
	} {
		t.Run(fmt.Sprintf("%s/%s/facts=%t", tc.provider, tc.mode, tc.facts), func(t *testing.T) {
			c := fixture(t)
			c.Offline, c.Facts, c.Retrieval, c.CandidateLimit = false, tc.facts, tc.mode, 2
			c.ChatProvider, c.ChatModel, c.EmbeddingModel, c.SpaceID, c.Dimensions = tc.provider, "chat", "embed", "embed-sha:no-prefix", 2
			c.TopK, c.ContextChars = 1, 1000
			const key = "hybrid-test-only-key"
			if tc.provider == "openai" {
				c.ChatModel, c.ChatAPIKeyEnv = "auto", "LOCOMO_HYBRID_TEST_KEY"
				t.Setenv(c.ChatAPIKeyEnv, key)
			}
			var embeddings, extractions, answers atomic.Int32
			chat := func(w http.ResponseWriter, payload map[string]any, remote bool) {
				messages, ok := payload["messages"].([]any)
				if !ok || len(messages) < 2 {
					t.Error("chat messages missing")
					http.Error(w, "invalid", 400)
					return
				}
				first, _ := messages[0].(map[string]any)
				last, _ := messages[len(messages)-1].(map[string]any)
				userText, _ := last["content"].(string)
				_, extractingLocal := payload["format"]
				_, extractingRemote := payload["response_format"]
				content := "Go"
				if extractingLocal || extractingRemote {
					extractions.Add(1)
					if !tc.facts {
						t.Error("raw mode unexpectedly extracted facts")
					}
					text := "A says hello"
					if strings.Contains(userText, "B likes Go") {
						text = "B likes Go"
					}
					data, err := json.Marshal(map[string]any{"drafts": []any{map[string]any{"kind": "fact", "content": text, "source_indices": []int{0}}}})
					if err != nil {
						t.Error(err)
						http.Error(w, "invalid", 500)
						return
					}
					content = string(data)
				} else {
					answers.Add(1)
					if first["role"] != "system" || first["content"] != answerSystem {
						t.Error("answer prompt changed")
					}
					want, absent := "B likes Go", "A says hello"
					if tc.mode == "" {
						want, absent = absent, want
					}
					if !strings.Contains(userText, want) || strings.Contains(userText, absent) {
						t.Errorf("wrong top-one memory for %s: %s", tc.mode, userText)
					}
				}
				if remote {
					_ = json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{"index": 0, "finish_reason": "stop", "message": map[string]any{"role": "assistant", "content": content}}}})
				} else {
					_ = json.NewEncoder(w).Encode(map[string]any{"message": map[string]any{"role": "assistant", "content": content}, "done": true, "done_reason": "stop"})
				}
			}
			local := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				if r.Header.Get("Authorization") != "" {
					t.Error("remote credential reached local model service")
				}
				if r.URL.Path == "/api/tags" {
					models := []map[string]string{{"name": "embed:latest", "digest": "embed-sha"}}
					if tc.provider == "ollama" {
						models = append(models, map[string]string{"name": "chat:latest", "digest": "chat-sha"})
					}
					_ = json.NewEncoder(w).Encode(map[string]any{"models": models})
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
					if payload["model"] != "embed" || payload["truncate"] != false {
						t.Error("embedding settings changed")
					}
					inputs, _ := payload["input"].([]any)
					if len(inputs) != 1 {
						t.Errorf("unexpected embedding inputs: %+v", inputs)
						http.Error(w, "invalid", 400)
						return
					}
					text, _ := inputs[0].(string)
					vector := []float64{1, 0}
					if strings.Contains(text, "B likes Go") {
						vector = []float64{0.8, 0.6}
					}
					_ = json.NewEncoder(w).Encode(map[string]any{"embeddings": [][]float64{vector}})
				case "/api/chat":
					if tc.provider != "ollama" {
						t.Error("remote chat incorrectly routed to Ollama")
						http.Error(w, "unexpected", 400)
						return
					}
					chat(w, payload, false)
				default:
					t.Errorf("unexpected local route: %s", r.URL.Path)
					http.Error(w, "unexpected", 404)
				}
			}))
			defer local.Close()
			c.Host = local.URL
			if tc.provider == "openai" {
				remote := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					if r.URL.Path != "/v1/chat/completions" || r.Header.Get("Authorization") != "Bearer "+key {
						t.Error("invalid remote route/authorization")
						http.Error(w, "invalid", 400)
						return
					}
					payload, ok := retrievalPayload(t, r)
					if !ok {
						http.Error(w, "invalid", 400)
						return
					}
					if payload["model"] != "auto" {
						t.Error("remote model changed")
					}
					chat(w, payload, true)
				}))
				defer remote.Close()
				c.ChatBaseURL = remote.URL + "/v1"
			}
			if err := run(context.Background(), c); err != nil {
				t.Fatal(err)
			}
			if embeddings.Load() != 3 || answers.Load() != 1 {
				t.Fatalf("wrong model routes: embeds=%d answers=%d", embeddings.Load(), answers.Load())
			}
			wantExtract := int32(0)
			if tc.facts {
				wantExtract = 2
			}
			if extractions.Load() != wantExtract {
				t.Fatalf("wrong extraction count: %d", extractions.Load())
			}
			output, err := os.ReadFile(c.Output)
			if err != nil {
				t.Fatal(err)
			}
			var prediction struct {
				QuestionID string
				Hypothesis string
			}
			var raw map[string]string
			if err := json.Unmarshal(output, &raw); err != nil {
				t.Fatal(err)
			}
			prediction.QuestionID, prediction.Hypothesis = raw["question_id"], raw["hypothesis"]
			if prediction.QuestionID != "q1" || prediction.Hypothesis != "Go" {
				t.Fatalf("bad predictions: %s", output)
			}
			data, err := os.ReadFile(c.Output + ".report.json")
			if err != nil {
				t.Fatal(err)
			}
			if strings.Contains(string(data), key) {
				t.Fatal("credential leaked into report")
			}
			var summary report
			if err := json.Unmarshal(data, &summary); err != nil {
				t.Fatal(err)
			}
			if summary.Status != "completed" || summary.WritesAttempted != 2 || summary.WritesConfirmed != 2 || summary.MemoriesConfirmed != 2 || summary.Answered != 1 || len(summary.Queries) != 1 || summary.ChatProvider != tc.provider {
				t.Fatalf("bad hybrid run summary: %+v", summary)
			}
			wantSource := "D2:1"
			if tc.mode == "" {
				wantSource = "D1:1"
				if summary.Retrieval != "semantic" || summary.Mode != "raw-semantic" || summary.PerChannelCandidates != 0 || summary.LexicalConfiguration != "" || summary.FusionConfiguration != "" {
					t.Fatalf("semantic metadata changed: %+v", summary)
				}
			} else if summary.Retrieval != "hybrid" || summary.PerChannelCandidates != 2 || !strings.Contains(summary.LexicalConfiguration, "BM25 k1=1.2 b=0.75") || !strings.Contains(summary.FusionConfiguration, "RRF k=60") || !strings.Contains(summary.Ranking, "RRF") {
				t.Fatalf("missing hybrid metadata: %+v", summary)
			}
			if summary.Queries[0].Retrieved != 1 || !reflect.DeepEqual(summary.Queries[0].SourceIDs, []string{wantSource}) {
				t.Fatalf("actual top-one provenance wrong: %+v", summary.Queries[0])
			}
			if tc.provider == "openai" && (len(summary.ModelDigests) != 1 || summary.ModelDigests["embed"] != "embed-sha") {
				t.Fatalf("remote model falsely reported as local: %+v", summary.ModelDigests)
			}
		})
	}
}
