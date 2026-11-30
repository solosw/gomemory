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
)

func TestOpenAIChatKeepsEmbeddingLocal(t *testing.T) {
	for _, facts := range []bool{false, true} {
		for _, mode := range []string{"json_schema", "json_object"} {
			t.Run(fmt.Sprintf("facts=%t/%s", facts, mode), func(t *testing.T) {
				c := fixture(t)
				c.Offline = false
				c.Facts = facts
				c.ChatProvider = "openai"
				c.ChatModel = "auto"
				c.EmbeddingModel = "embed"
				c.SpaceID = "embed-sha:no-prefix"
				c.Dimensions = 2
				c.ChatAPIKeyEnv = "LOCOMO_TEST_API_KEY"
				c.ChatStructuredOutput = mode
				const key = "test-only-key-do-not-report"
				t.Setenv(c.ChatAPIKeyEnv, key)
				var embeds, extractions, answers atomic.Int32
				local := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					if r.Header.Get("Authorization") != "" {
						t.Error("remote credential sent to local embedding service")
					}
					switch r.URL.Path {
					case "/api/tags":
						fmt.Fprint(w, `{"models":[{"name":"embed:latest","digest":"embed-sha"}]}`)
					case "/api/embed":
						embeds.Add(1)
						var payload map[string]any
						if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
							t.Error(err)
						}
						if payload["model"] != "embed" || payload["truncate"] != false {
							t.Errorf("embedding configuration changed: %+v", payload)
						}
						fmt.Fprint(w, `{"embeddings":[[1,0]]}`)
					default:
						t.Errorf("unexpected local endpoint %s", r.URL.Path)
						http.Error(w, "unexpected", 404)
					}
				}))
				defer local.Close()
				remote := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					if r.URL.Path != "/v1/chat/completions" || r.Method != "POST" {
						t.Errorf("unexpected remote endpoint %s", r.URL.Path)
						http.Error(w, "unexpected", 404)
						return
					}
					if r.Header.Get("Authorization") != "Bearer "+key {
						t.Error("missing remote authorization")
					}
					var payload struct {
						Model    string
						Messages []struct {
							Role    string
							Content string
						}
						ResponseFormat map[string]any `json:"response_format"`
						Temperature    *float64
						Stream         bool
					}
					if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
						t.Error(err)
					}
					if payload.Model != "auto" || payload.Stream || payload.Temperature == nil || *payload.Temperature != 0 {
						t.Errorf("unexpected chat parameters %+v", payload)
					}
					data, _ := json.Marshal(payload)
					for _, secret := range []string{"GOLD_SECRET_NEVER_SEND", "EVIDENCE_SECRET_NEVER_SEND", "private second conversation"} {
						if strings.Contains(string(data), secret) {
							t.Error("evaluation/private data sent to remote")
						}
					}
					content := "Go"
					if payload.ResponseFormat != nil {
						extractions.Add(1)
						if !facts || payload.ResponseFormat["type"] != mode {
							t.Errorf("wrong structured mode %+v", payload.ResponseFormat)
						}
						if (payload.ResponseFormat["json_schema"] != nil) != (mode == "json_schema") {
							t.Error("implicit structured-mode fallback")
						}
						if !strings.Contains(payload.Messages[0].Content, "Retain names, dates and supplied sources.") {
							t.Error("extraction instructions changed")
						}
						content = `{"drafts":[{"kind":"fact","content":"B likes Go","source_indices":[0]}]}`
					} else {
						answers.Add(1)
						if len(payload.Messages) != 2 || payload.Messages[0].Role != "system" || payload.Messages[0].Content != answerSystem {
							t.Error("answer prompt changed")
						}
					}
					_ = json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{"index": 0, "finish_reason": "stop", "message": map[string]any{"role": "assistant", "content": content}}}})
				}))
				defer remote.Close()
				c.Host = local.URL
				c.ChatBaseURL = remote.URL + "/v1"
				if err := run(context.Background(), c); err != nil {
					t.Fatal(err)
				}
				if embeds.Load() != 3 || answers.Load() != 1 {
					t.Fatalf("unexpected routes: embed=%d answer=%d", embeds.Load(), answers.Load())
				}
				wantExtract := int32(0)
				if facts {
					wantExtract = 2
				}
				if extractions.Load() != wantExtract {
					t.Fatalf("extraction calls %d want %d", extractions.Load(), wantExtract)
				}
				output, err := os.ReadFile(c.Output)
				if err != nil {
					t.Fatal(err)
				}
				if string(output) != "{\"question_id\":\"q1\",\"hypothesis\":\"Go\"}\n" {
					t.Fatalf("unexpected answers %s", output)
				}
				data, err := os.ReadFile(c.Output + ".report.json")
				if err != nil {
					t.Fatal(err)
				}
				if strings.Contains(string(data), key) {
					t.Fatal("key leaked into report")
				}
				var report report
				if err := json.Unmarshal(data, &report); err != nil {
					t.Fatal(err)
				}
				if report.ChatProvider != "openai" || report.ChatBaseURL != c.ChatBaseURL || report.ChatStructuredOutput != mode || report.Host != c.Host || len(report.ModelDigests) != 1 || report.ModelDigests["embed"] != "embed-sha" || report.Status != "completed" || report.MemoriesConfirmed != 2 {
					t.Fatalf("incorrect mixed-provider report %+v", report)
				}
			})
		}
	}
}

func TestInvalidChatConfigDoesNotCreateOutputs(t *testing.T) {
	for _, tc := range []struct {
		name   string
		mutate func(*config)
	}{
		{"unknown-provider", func(c *config) { c.ChatProvider = "unknown" }},
		{"offline-remote", func(c *config) { c.ChatProvider = "openai"; c.ChatBaseURL = "http://example.invalid/v1" }},
		{"ollama-remote-url", func(c *config) { c.ChatBaseURL = "http://example.invalid/v1" }},
		{"missing-key", func(c *config) {
			c.Offline = false
			c.ChatProvider = "openai"
			c.ChatBaseURL = "http://example.invalid/v1"
			c.ChatAPIKeyEnv = "LOCOMO_MISSING_TEST_KEY"
		}},
		{"invalid-structured-mode", func(c *config) {
			c.Offline = false
			c.ChatProvider = "openai"
			c.ChatBaseURL = "http://example.invalid/v1"
			c.ChatStructuredOutput = "automatic"
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("LOCOMO_MISSING_TEST_KEY", "")
			c := fixture(t)
			tc.mutate(&c)
			if err := run(context.Background(), c); err == nil {
				t.Fatal("invalid config accepted")
			}
			if _, err := os.Stat(c.Output); !os.IsNotExist(err) {
				t.Fatal("invalid config created output")
			}
		})
	}
}
