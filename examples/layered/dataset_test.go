package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	memory "gomemory"
	"gomemory/adapters/ollama"
	"gomemory/consolidate"
	"gomemory/extract"
	"gomemory/pack"
	"gomemory/resolve"
)

func TestDatasetSummarizerSeparatesContentAndJSONBudget(t *testing.T) {
	calls := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		defer r.Body.Close()
		var input struct {
			Options  map[string]any
			Messages []ollama.Message
		}
		if err := json.NewDecoder(r.Body).Decode(&input); err != nil {
			t.Error(err)
			w.WriteHeader(500)
			return
		}
		if input.Options["num_predict"] != float64(2048) || input.Options["num_ctx"] != float64(8192) {
			t.Errorf("JSON/options budget: %+v", input.Options)
		}
		if len(input.Messages) != 2 || !strings.Contains(input.Messages[0].Content, "at most 170 tokenizer tokens") {
			t.Error("content budget not explicitly instructed")
		}
		json.NewEncoder(w).Encode(map[string]any{"done": true, "eval_count": 210, "message": map[string]string{"role": "assistant", "content": `{"content":"Earlier Go preference.","source_indices":[0]}`}})
	}))
	defer server.Close()
	client, err := ollama.New(ollama.Config{BaseURL: server.URL, ChatModel: "fake", EmbeddingModel: "fake-embed", Space: demoSpace(), HTTPClient: datasetHTTPClient()})
	if err != nil {
		t.Fatal(err)
	}
	req := consolidate.SummaryRequest{Partition: memory.Partition{Scope: ownerScope("session", "test"), Layer: "working"}, Items: []consolidate.SummaryItem{{Content: "Earlier Go preference.", Sources: []memory.SourceRef{{ID: "source", Role: "user"}}}}, MaxOutputTokens: 170}
	counted := false
	counter := pack.TokenCounterFunc(func(_ context.Context, text string) (int, error) {
		counted = true
		if text != "Earlier Go preference." {
			t.Fatalf("counting JSON instead of content: %q", text)
		}
		return 170, nil
	})
	got, err := datasetSummarizer(client, counter).Summarize(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}
	if !counted || calls != 1 || got.Content != "Earlier Go preference." || !reflect.DeepEqual(got.Sources, req.Items[0].Sources) {
		t.Fatalf("incorrect summary: %+v calls=%d", got, calls)
	}
	if req.MaxOutputTokens != 170 {
		t.Fatal("mutated caller budget")
	}
}

func TestDatasetSummarizerRejectsOversizedContentAndInvalidSourceWithoutRetry(t *testing.T) {
	for _, invalidSource := range []bool{false, true} {
		calls := 0
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			calls++
			defer r.Body.Close()
			io.Copy(io.Discard, r.Body)
			sourceIndex := 0
			if invalidSource {
				sourceIndex = 99
			}
			output, _ := json.Marshal(map[string]any{"content": "supported summary", "source_indices": []int{sourceIndex}})
			json.NewEncoder(w).Encode(map[string]any{"done": true, "eval_count": 20, "message": map[string]string{"role": "assistant", "content": string(output)}})
		}))
		client, err := ollama.New(ollama.Config{BaseURL: server.URL, ChatModel: "fake", EmbeddingModel: "fake-embed", Space: demoSpace(), HTTPClient: datasetHTTPClient()})
		if err != nil {
			t.Fatal(err)
		}
		counterCalls := 0
		counter := pack.TokenCounterFunc(func(context.Context, string) (int, error) { counterCalls++; return 171, nil })
		req := consolidate.SummaryRequest{Partition: memory.Partition{Scope: ownerScope("session", "test"), Layer: "working"}, Items: []consolidate.SummaryItem{{Content: "supported input", Sources: []memory.SourceRef{{ID: "source", Role: "user"}}}}, MaxOutputTokens: 170}
		got, err := datasetSummarizer(client, counter).Summarize(context.Background(), req)
		server.Close()
		if err == nil || calls != 1 || got.Content != "" {
			t.Fatalf("invalid summary accepted or retried: %+v %v calls=%d", got, err, calls)
		}
		if invalidSource && counterCalls != 0 {
			t.Fatal("invalid source passed strict base adapter validation")
		}
		if !invalidSource && !strings.Contains(err.Error(), "171 tokens, budget 170") {
			t.Fatal(err)
		}
	}
}

func TestDatasetSummaryFailureRetainsWorkingStateAndFullOriginals(t *testing.T) {
	o := datasetFixture(t, 1)
	o.WorkingTokens = 12
	cfg := testConfig()
	cfg.Counter = pack.TokenCounterFunc(func(_ context.Context, text string) (int, error) {
		if text == "too large" {
			return 5, nil
		}
		if strings.Contains(text, "second incoming") {
			return 30, nil
		}
		return 8, nil
	})
	summaryCalls := 0
	cfg.Summarizer = consolidate.SummarizerFunc(func(_ context.Context, req consolidate.SummaryRequest) (consolidate.SummaryResult, error) {
		summaryCalls++
		if req.MaxOutputTokens != 2048 {
			t.Fatal(req.MaxOutputTokens)
		}
		return consolidate.SummaryResult{Content: "too large", Sources: req.Items[0].Sources}, nil
	})
	d, err := newDatasetDemonstration(cfg, o)
	if err != nil {
		t.Fatal(err)
	}
	ep := testEngine(t, d, "episodic")
	work := testEngine(t, d, "working")
	user := ownerScope("user", "summary")
	session := ownerScope("session", "summary")
	for i, text := range []string{"first incoming", "second incoming"} {
		req := request(user, text, fmt.Sprintf("turn-%d", i))
		if _, err := ep.Remember(context.Background(), req); err != nil {
			t.Fatal(err)
		}
		req.Scope = session
		_, err := work.Remember(context.Background(), req)
		if i == 0 && err != nil {
			t.Fatal(err)
		}
		if i == 1 && (err == nil || !strings.Contains(err.Error(), "content uses 5 tokens, budget 4")) {
			t.Fatal(err)
		}
	}
	if summaryCalls != 1 {
		t.Fatalf("summary was retried: %d", summaryCalls)
	}
	state := d.working.states[session]
	if len(state) != 1 || state[0].Content != "first incoming" {
		t.Fatalf("failed summary replaced state: %+v", state)
	}
	original, err := d.records.List(context.Background(), memory.Partition{Scope: user, Layer: "episodic"})
	if err != nil || len(original) != 2 {
		t.Fatalf("lost originals: %+v %v", original, err)
	}
}

func datasetSerialRequest() resolve.Request {
	partition := memory.Partition{Scope: ownerScope("user", "serial"), Layer: "semantic"}
	episode := memory.MemoryRef{Partition: memory.Partition{Scope: partition.Scope, Layer: "episodic"}, ID: "original"}
	source := memory.SourceRef{Memory: &episode, Version: 1}
	return resolve.Request{OperationID: "serial-test", Partition: partition,
		Drafts: []memory.Draft{
			{Kind: memory.KindFact, Content: "incoming one", Sources: []memory.SourceRef{source}},
			{Kind: memory.KindFact, Content: "incoming two", Sources: []memory.SourceRef{source}},
		},
		Existing: []memory.Memory{
			{Ref: memory.MemoryRef{Partition: partition, ID: "target"}, Kind: memory.KindFact, Content: "old fact", Version: 1, Status: memory.StatusActive, RecordedAt: time.Now(), Sources: []memory.SourceRef{source}},
			{Ref: memory.MemoryRef{Partition: partition, ID: "other"}, Kind: memory.KindFact, Content: "other fact", Version: 1, Status: memory.StatusActive, RecordedAt: time.Now(), Sources: []memory.SourceRef{source}},
		},
	}
}

func TestDatasetSerialResolverReservesMutationsButNotNOOP(t *testing.T) {
	for _, firstAction := range []string{"UPDATE", "DELETE", "NOOP"} {
		t.Run(firstAction, func(t *testing.T) {
			req := datasetSerialRequest()
			calls := 0
			model, err := resolve.NewModel(resolve.ModelConfig{Decide: func(_ context.Context, prompt string) (string, error) {
				calls++
				if _, err := datasetDecisionSchema(prompt); err != nil {
					t.Fatal(err)
				}
				_, input, ok := strings.Cut(prompt, "\nInput data:\n")
				if !ok {
					t.Fatal("missing input")
				}
				var payload struct {
					Drafts   []json.RawMessage
					Existing []struct{ Content string }
				}
				if err := json.Unmarshal([]byte(input), &payload); err != nil {
					t.Fatal(err)
				}
				if len(payload.Drafts) != 1 {
					t.Fatalf("batched model call: %s", input)
				}
				expected := 2
				if calls == 2 && firstAction != "NOOP" {
					expected = 1
				}
				if len(payload.Existing) != expected {
					t.Fatalf("existing targets: %s", input)
				}
				if calls == 2 && firstAction != "NOOP" && payload.Existing[0].Content != "other fact" {
					t.Fatal("mutated target still available or other target excluded")
				}
				action := firstAction
				content := "updated fact"
				if calls == 2 {
					action = "NOOP"
				}
				if action == "NOOP" || action == "DELETE" {
					content = ""
				}
				raw, err := json.Marshal(map[string]any{"decisions": []any{map[string]any{"action": action, "draft_index": 0, "target_index": 0, "content": content, "reason": "test decision"}}})
				return string(raw), err
			}})
			if err != nil {
				t.Fatal(err)
			}
			got, err := datasetSerialResolver(model).Resolve(context.Background(), req)
			if err != nil {
				t.Fatal(err)
			}
			if calls != 2 || got.Changes.OperationID != req.OperationID || got.Changes.Partition != req.Partition {
				t.Fatalf("aggregation: %+v", got)
			}
			if firstAction == "NOOP" {
				if len(got.Changes.Changes) != 0 || len(got.Skipped) != 2 || got.Skipped[0].Index != 0 || got.Skipped[1].Index != 1 {
					t.Fatalf("NOOP remapping: %+v", got)
				}
			} else {
				if len(got.Changes.Changes) != 1 || got.Changes.Changes[0].Ref != req.Existing[0].Ref || len(got.Skipped) != 1 || got.Skipped[0].Index != 1 {
					t.Fatalf("mutation remapping: %+v", got)
				}
				if err := got.Changes.Validate(); err != nil {
					t.Fatal(err)
				}
			}
			seen := map[memory.MemoryRef]uint64{}
			for _, dep := range got.Changes.Preconditions {
				if _, ok := seen[dep.Ref]; ok {
					t.Fatal("duplicate dependency")
				}
				seen[dep.Ref] = dep.Version
			}
			if len(seen) != 3 {
				t.Fatalf("source/loaded preconditions not unioned: %+v", got.Changes.Preconditions)
			}
		})
	}
}

func TestDatasetSerialResolverSecondDraftCanAddAfterTargetReservation(t *testing.T) {
	req := datasetSerialRequest()
	req.Existing = req.Existing[:1]
	calls := 0
	model, err := resolve.NewModel(resolve.ModelConfig{Decide: func(_ context.Context, prompt string) (string, error) {
		calls++
		_, input, _ := strings.Cut(prompt, "\nInput data:\n")
		var data struct{ Existing []json.RawMessage }
		if err := json.Unmarshal([]byte(input), &data); err != nil {
			t.Fatal(err)
		}
		action := "UPDATE"
		var target any = 0
		if calls == 2 {
			if len(data.Existing) != 0 {
				t.Fatal("target not reserved")
			}
			action = "ADD"
			target = nil
		}
		raw, err := json.Marshal(map[string]any{"decisions": []any{map[string]any{"action": action, "draft_index": 0, "target_index": target, "content": "supported fact", "reason": "model decision"}}})
		return string(raw), err
	}})
	if err != nil {
		t.Fatal(err)
	}
	got, err := datasetSerialResolver(model).Resolve(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}
	if len(got.Changes.Changes) != 2 || got.Changes.Changes[0].Kind != memory.ChangeReplace || got.Changes.Changes[1].Kind != memory.ChangeCreate {
		t.Fatalf("not independent model decisions: %+v", got)
	}
	if err := got.Changes.Validate(); err != nil {
		t.Fatal(err)
	}
}

func TestDatasetSerialResolverRejectsDependencyVersionConflict(t *testing.T) {
	req := datasetSerialRequest()
	dep := *req.Drafts[0].Sources[0].Memory
	calls := 0
	base := resolve.ResolverFunc(func(_ context.Context, single resolve.Request) (resolve.Result, error) {
		calls++
		return resolve.Result{Changes: memory.ChangeSet{OperationID: single.OperationID, Partition: single.Partition, Preconditions: []memory.VersionedRef{{Ref: dep, Version: uint64(calls)}}}, Skipped: []resolve.SkippedDraft{{Index: 0, Reason: "no change"}}}, nil
	})
	got, err := datasetSerialResolver(base).Resolve(context.Background(), req)
	if !errors.Is(err, memory.ErrInvalid) || !strings.Contains(err.Error(), "version conflict") || len(got.Changes.Changes) != 0 || len(got.Skipped) != 0 {
		t.Fatalf("conflict accepted or partial proposals leaked: %+v %v", got, err)
	}
}

func TestDatasetSerialResolverCancellationAndModelErrorFailFast(t *testing.T) {
	for _, cancelInside := range []bool{false, true} {
		ctx, cancel := context.WithCancel(context.Background())
		calls := 0
		boom := errors.New("model failed")
		base := resolve.ResolverFunc(func(_ context.Context, req resolve.Request) (resolve.Result, error) {
			calls++
			if cancelInside {
				cancel()
				return resolve.Result{Changes: memory.ChangeSet{OperationID: req.OperationID, Partition: req.Partition}}, nil
			}
			return resolve.Result{}, boom
		})
		got, err := datasetSerialResolver(base).Resolve(ctx, datasetSerialRequest())
		cancel()
		want := boom
		if cancelInside {
			want = context.Canceled
		}
		if !errors.Is(err, want) || calls != 1 || len(got.Changes.Changes) != 0 {
			t.Fatalf("failed to stop: calls=%d result=%+v err=%v", calls, got, err)
		}
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err := datasetSerialResolver(resolve.ResolverFunc(func(context.Context, resolve.Request) (resolve.Result, error) {
		t.Fatal("called model after cancellation")
		return resolve.Result{}, nil
	})).Resolve(ctx, datasetSerialRequest())
	if !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}

func TestDatasetDecisionSchemaBoundsTextAndTargetIndexes(t *testing.T) {
	req := datasetSerialRequest()
	for _, existingCount := range []int{0, 2} {
		for _, hasSource := range []bool{false, true} {
			var captured json.RawMessage
			model, err := resolve.NewModel(resolve.ModelConfig{Decide: func(_ context.Context, prompt string) (string, error) {
				var e error
				captured, e = datasetDecisionSchema(prompt)
				return `{"decisions":[{"action":"NOOP","draft_index":0,"target_index":null,"content":"","reason":"test"}]}`, e
			}})
			if err != nil {
				t.Fatal(err)
			}
			single := req
			single.Drafts = cloneDraftsForSchema(req.Drafts[:1])
			single.Existing = single.Existing[:existingCount]
			single.Drafts[0].Sources = nil
			if hasSource {
				single.Drafts[0].Sources = []memory.SourceRef{{ID: "incoming", Role: "user"}}
			}
			if _, err := model.Resolve(context.Background(), single); err != nil {
				t.Fatal(err)
			}
			var schema map[string]any
			if err := json.Unmarshal(captured, &schema); err != nil {
				t.Fatal(err)
			}
			decisions := schema["properties"].(map[string]any)["decisions"].(map[string]any)
			variants := decisions["items"].(map[string]any)["anyOf"].([]any)
			found := map[string]bool{}
			for _, v := range variants {
				variant := v.(map[string]any)
				fields := variant["properties"].(map[string]any)
				action := fields["action"].(map[string]any)["const"].(string)
				found[action] = true
				if variant["additionalProperties"] != false || len(variant["required"].([]any)) != 5 {
					t.Fatal(variant)
				}
				reason := fields["reason"].(map[string]any)
				if reason["minLength"] != float64(1) || reason["maxLength"] != float64(256) || fields["draft_index"].(map[string]any)["const"] != float64(0) {
					t.Fatal(fields)
				}
				content := fields["content"].(map[string]any)
				target := fields["target_index"].(map[string]any)
				switch action {
				case "ADD", "UPDATE":
					if content["minLength"] != float64(1) || content["maxLength"] != float64(2048) || content["pattern"] != `\S` {
						t.Fatal(content)
					}
				case "DELETE", "NOOP":
					if content["const"] != "" {
						t.Fatal(content)
					}
				default:
					t.Fatal(action)
				}
				if action == "ADD" && target["type"] != "null" {
					t.Fatal(target)
				}
				if action == "UPDATE" || action == "DELETE" {
					values := target["enum"].([]any)
					if target["type"] != "integer" || len(values) != existingCount {
						t.Fatal(target)
					}
					for i, value := range values {
						if value != float64(i) {
							t.Fatal(values)
						}
					}
				}
				if action == "NOOP" {
					values := target["enum"].([]any)
					if len(values) != existingCount+1 || values[0] != nil {
						t.Fatal(target)
					}
				}
			}
			if !found["ADD"] || !found["NOOP"] || found["UPDATE"] != (existingCount > 0) || found["DELETE"] != (existingCount > 0 && hasSource) {
				t.Fatal(found)
			}
		}
	}
}
func cloneDraftsForSchema(in []memory.Draft) []memory.Draft {
	out := make([]memory.Draft, len(in))
	for i, d := range in {
		out[i] = d.Clone()
	}
	return out
}

func datasetResolverPromptForTest(t *testing.T, instructions string, count int) string {
	t.Helper()
	var prompt string
	resolver, err := resolve.NewModel(resolve.ModelConfig{Instructions: instructions, Decide: func(_ context.Context, input string) (string, error) {
		prompt = input
		decisions := make([]map[string]any, count)
		for i := range decisions {
			decisions[i] = map[string]any{"action": "NOOP", "draft_index": i, "target_index": nil, "content": "", "reason": "test schema only"}
		}
		data, err := json.Marshal(map[string]any{"decisions": decisions})
		return string(data), err
	}})
	if err != nil {
		t.Fatal(err)
	}
	drafts := make([]memory.Draft, count)
	for i := range drafts {
		drafts[i] = memory.Draft{Kind: memory.KindFact, Content: fmt.Sprintf("fact %d", i)}
	}
	_, err = resolver.Resolve(context.Background(), resolve.Request{OperationID: "schema-test", Partition: memory.Partition{Scope: ownerScope("user", "schema"), Layer: "semantic"}, Drafts: drafts})
	if err != nil {
		t.Fatal(err)
	}
	return prompt
}

func TestDatasetDecisionSchemaUsesResolverSchemaAndExactDraftCount(t *testing.T) {
	for _, instructions := range []string{"", "host rules"} {
		raw, err := datasetDecisionSchema(datasetResolverPromptForTest(t, instructions, 1))
		if err != nil {
			t.Fatal(err)
		}
		var schema map[string]any
		if err := json.Unmarshal(raw, &schema); err != nil {
			t.Fatal(err)
		}
		decisions := schema["properties"].(map[string]any)["decisions"].(map[string]any)
		if decisions["minItems"] != float64(1) || decisions["maxItems"] != float64(1) || schema["additionalProperties"] != false {
			t.Fatal(schema)
		}
		if _, err := datasetDecisionSchema(datasetResolverPromptForTest(t, instructions, 3)); err == nil {
			t.Fatal("accepted non-serial draft batch")
		}
	}
}

func TestDatasetDecisionSchemaRejectsMissingMarkersAndMalformedJSON(t *testing.T) {
	prompt := datasetResolverPromptForTest(t, "host rules", 1)
	beforeInput, _, _ := strings.Cut(prompt, "\nInput data:\n")
	cases := []string{
		"no schema marker",
		strings.Replace(prompt, "\nInput data:\n", "\nNot input:\n", 1),
		strings.Replace(prompt, `"type":"object"`, `"type":`, 1),
		beforeInput + "\nInput data:\n" + `{"drafts":null}`,
		beforeInput + "\nInput data:\n" + "invalid JSON",
	}
	for i, prompt := range cases {
		if _, err := datasetDecisionSchema(prompt); err == nil {
			t.Fatalf("case %d accepted invalid prompt", i)
		}
	}
}

type datasetTrackedBody struct {
	io.Reader
	closed chan struct{}
	once   sync.Once
}

func (b *datasetTrackedBody) Close() error { b.once.Do(func() { close(b.closed) }); return nil }

func TestDatasetHTTPClientDiagnosticsPreserveResponseAndHideContent(t *testing.T) {
	responseBody := `{"done":true,"done_reason":"length","eval_count":8192,"message":{"role":"assistant","content":"PRIVATE-RESPONSE"}}`
	closed := make(chan struct{})
	originalTransport := http.DefaultTransport
	http.DefaultTransport = datasetRoundTripper(func(req *http.Request) (*http.Response, error) {
		defer req.Body.Close()
		io.Copy(io.Discard, req.Body)
		return &http.Response{StatusCode: 200, Header: make(http.Header), Body: &datasetTrackedBody{Reader: strings.NewReader(responseBody), closed: closed}, ContentLength: int64(len(responseBody)), Request: req}, nil
	})
	defer func() { http.DefaultTransport = originalTransport }()
	reader, writer, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	originalStderr := os.Stderr
	os.Stderr = writer
	defer func() { os.Stderr = originalStderr; reader.Close(); writer.Close() }()
	raw := `{"messages":[{"role":"user","content":"PRIVATE-PROMPT"}],"options":{"temperature":0}}`
	req, err := http.NewRequest(http.MethodPost, "http://127.0.0.1/api/chat", strings.NewReader(raw))
	if err != nil {
		t.Fatal(err)
	}
	response, err := datasetHTTPClient().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	actual, err := io.ReadAll(response.Body)
	if err != nil {
		t.Fatal(err)
	}
	response.Body.Close()
	if string(actual) != responseBody {
		t.Fatal("response changed by diagnostics")
	}
	select {
	case <-closed:
	default:
		t.Fatal("original response body not closed")
	}
	writer.Close()
	os.Stderr = originalStderr
	diagnostic, err := io.ReadAll(reader)
	if err != nil {
		t.Fatal(err)
	}
	text := string(diagnostic)
	for _, field := range []string{"done=true", `done_reason="length"`, "eval_count=8192", "content_bytes=16", "prompt_bytes=14"} {
		if !strings.Contains(text, field) {
			t.Fatalf("missing %q in %q", field, text)
		}
	}
	if strings.Contains(text, "PRIVATE-") {
		t.Fatal("diagnostic leaked response or prompt content")
	}
}

func TestDatasetHTTPClientInjectsChatOptionsAndPassesEmbedThrough(t *testing.T) {
	type received struct {
		path, body, header string
		length             int64
	}
	observed := make(chan received, 2)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		data, err := io.ReadAll(r.Body)
		if err != nil {
			t.Error(err)
			w.WriteHeader(500)
			return
		}
		observed <- received{r.URL.Path, string(data), r.Header.Get("X-Benchmark"), r.ContentLength}
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, "{}")
	}))
	defer server.Close()
	client := datasetHTTPClient()
	defer client.CloseIdleConnections()
	for _, path := range []string{"/api/chat", "/api/embed"} {
		t.Run(path, func(t *testing.T) {
			raw := `{ "model":"test", "input":["hello"], "format":{"type":"object"}, "stream":false, "options":{"temperature":0,"num_predict":123,"num_ctx":4096,"other":{"nested":true}} }`
			tracked := &datasetTrackedBody{Reader: strings.NewReader(raw), closed: make(chan struct{})}
			req, err := http.NewRequest(http.MethodPost, server.URL+path, tracked)
			if err != nil {
				t.Fatal(err)
			}
			req.ContentLength = int64(len(raw))
			req.Header.Set("X-Benchmark", "preserve")
			response, err := client.Do(req)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := io.Copy(io.Discard, response.Body); err != nil {
				t.Fatal(err)
			}
			if err := response.Body.Close(); err != nil {
				t.Fatal(err)
			}
			select {
			case <-tracked.closed:
			case <-time.After(time.Second):
				t.Fatal("request body was not closed")
			}
			actual := <-observed
			if actual.path != path || actual.header != "preserve" {
				t.Fatalf("request metadata changed: %+v", actual)
			}
			if actual.length != int64(len(actual.body)) {
				t.Fatalf("incorrect rewritten Content-Length: %+v", actual)
			}
			if path == "/api/embed" {
				if actual.body != raw {
					t.Fatal("embed payload was changed")
				}
				return
			}
			var body struct {
				Format  map[string]string
				Stream  bool
				Options map[string]any
			}
			if err := json.Unmarshal([]byte(actual.body), &body); err != nil {
				t.Fatal(err)
			}
			if body.Options["num_ctx"] != float64(8192) || body.Options["temperature"] != float64(0) || body.Options["num_predict"] != float64(123) {
				t.Fatalf("chat options: %+v", body.Options)
			}
			if _, ok := body.Options["seed"]; ok {
				t.Fatal("injected unrequested seed")
			}
			nested, ok := body.Options["other"].(map[string]any)
			if !ok || nested["nested"] != true || body.Format["type"] != "object" || body.Stream {
				t.Fatalf("lost other chat fields: %+v", body)
			}
		})
	}
}

func TestDatasetHTTPClientClosesMalformedChatBodyWithoutSending(t *testing.T) {
	calls := make(chan struct{}, 1)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { calls <- struct{}{}; w.WriteHeader(500) }))
	defer server.Close()
	client := datasetHTTPClient()
	for _, raw := range []string{"invalid JSON", "null", `{"options":42}`} {
		tracked := &datasetTrackedBody{Reader: strings.NewReader(raw), closed: make(chan struct{})}
		req, err := http.NewRequest(http.MethodPost, server.URL+"/api/chat", tracked)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := client.Do(req); err == nil {
			t.Fatal("sent malformed chat payload")
		}
		select {
		case <-tracked.closed:
		default:
			t.Fatal("malformed request body leaked")
		}
	}
	select {
	case <-calls:
		t.Fatal("transport sent/retried malformed chat request")
	default:
	}
}

func datasetFixture(t *testing.T, turns int) datasetOptions {
	t.Helper()
	dir := t.TempDir()
	c := datasetOptions{Corpus: filepath.Join(dir, "corpus.jsonl"), Questions: filepath.Join(dir, "questions.jsonl"), Output: filepath.Join(dir, "out"), MaxQuestions: 20, ContextTokens: 100000, WorkingTokens: 10000, CandidateLimit: 50, TopK: 10, ExistingLimit: 10, EvidenceLimit: 64}
	var corpus, questions strings.Builder
	for i := 0; i < turns; i++ {
		session := "one"
		if i > 0 {
			session = "two"
		}
		raw, err := json.Marshal(datasetTurn{ConversationID: "first", SessionID: session, TurnID: fmt.Sprintf("D1:%d", i+1), Timestamp: "1:56 pm on 8 May, 2023", Speaker: "Alice", Content: fmt.Sprintf("Alice Go preference turn %d", i+1)})
		if err != nil {
			t.Fatal(err)
		}
		corpus.Write(raw)
		corpus.WriteByte(10)
	}
	other, _ := json.Marshal(datasetTurn{ConversationID: "second", SessionID: "other", TurnID: "FOREIGN", Timestamp: "ignored", Speaker: "Bob", Content: "foreign data"})
	corpus.Write(other)
	corpus.WriteByte(10)
	// Questions may appear in a different conversation order. Selection is
	// driven by the corpus, never by labels or the first question row.
	foreign, _ := json.Marshal(map[string]any{"conversation_id": "second", "question_id": "other", "question": "Other?", "answer": "FOREIGN-GOLD"})
	questions.Write(foreign)
	questions.WriteByte(10)
	for i := 0; i < 22; i++ {
		raw, _ := json.Marshal(map[string]any{"conversation_id": "first", "question_id": fmt.Sprintf("q%d", i), "question": "What does Alice prefer?", "answer": "SECRET-GOLD", "evidence": []string{"SECRET-EVIDENCE"}, "category": 999})
		questions.Write(raw)
		questions.WriteByte(10)
	}
	if err := os.WriteFile(c.Corpus, []byte(corpus.String()), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(c.Questions, []byte(questions.String()), 0600); err != nil {
		t.Fatal(err)
	}
	return c
}
func readDatasetJSON(t *testing.T, path string, target any) {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, target); err != nil {
		t.Fatal(err)
	}
}
func readDatasetLines(t *testing.T, path string) []json.RawMessage {
	t.Helper()
	var out []json.RawMessage
	_, err := datasetReadJSONL(path, func(raw json.RawMessage) error { out = append(out, raw); return nil })
	if err != nil {
		t.Fatal(err)
	}
	return out
}
func rejectDatasetLabelLeak(t *testing.T, value any) {
	t.Helper()
	data, err := json.Marshal(value)
	if err != nil {
		t.Fatal(err)
	}
	for _, label := range []string{"SECRET-GOLD", "SECRET-EVIDENCE", "FOREIGN-GOLD"} {
		if strings.Contains(string(data), label) {
			t.Fatalf("evaluation leaked to capability: %s", data)
		}
	}
}

func TestDatasetSelectsEntireFirstConversationAndOnlyFirst20Questions(t *testing.T) {
	c := datasetFixture(t, 23)
	in, err := loadDataset(c)
	if err != nil {
		t.Fatal(err)
	}
	if in.conversation != "first" || len(in.turns) != 23 || len(in.questions) != 20 || in.questions[19].question.ID != "q19" {
		t.Fatalf("selection: %+v", in)
	}
	for _, q := range in.questions {
		rejectDatasetLabelLeak(t, q.question)
		if !strings.Contains(string(q.evaluation), "SECRET-GOLD") {
			t.Fatal("evaluation labels not preserved separately")
		}
	}
	if in.corpusSHA == "" || in.questionsSHA == "" {
		t.Fatal("missing hashes")
	}
}

func TestDatasetRunUsesRealResolverContractAndPreservesOriginalSources(t *testing.T) {
	c := datasetFixture(t, 2)
	c.MaxQuestions = 1
	cfg := testConfig()
	cfg.WorkingBudget = c.WorkingTokens
	extracted, decisions := 0, 0
	cfg.Extractor = extract.ExtractorFunc(func(_ context.Context, req extract.Request) (extract.Result, error) {
		rejectDatasetLabelLeak(t, req)
		if len(req.Existing) != 0 {
			t.Fatal("extractor was given existing facts instead of only current message")
		}
		extracted++
		return extract.Result{Drafts: []memory.Draft{{Kind: memory.KindPreference, Content: "Alice prefers Go", Sources: req.Messages[0].Sources}}}, nil
	})
	resolver, err := resolve.NewModel(resolve.ModelConfig{Decide: func(_ context.Context, prompt string) (string, error) {
		rejectDatasetLabelLeak(t, prompt)
		decisions++
		if decisions == 1 {
			return `{"decisions":[{"action":"ADD","draft_index":0,"target_index":null,"content":"Alice prefers Go","reason":"new"}]}`, nil
		}
		return `{"decisions":[{"action":"UPDATE","draft_index":0,"target_index":0,"content":"Alice still prefers Go","reason":"same preference reaffirmed"}]}`, nil
	}})
	if err != nil {
		t.Fatal(err)
	}
	cfg.Resolver = resolver
	calls := 0
	chat := func(_ context.Context, messages []ollama.Message) (string, error) {
		rejectDatasetLabelLeak(t, messages)
		calls++
		if len(messages) != 2 || messages[0].Content != datasetAnswerSystem {
			t.Fatalf("answer messages: %+v", messages)
		}
		if !strings.Contains(messages[1].Content, "memory_context") {
			t.Fatal("answer did not receive canonical JSON")
		}
		return "Go", nil
	}
	if err := runDataset(context.Background(), c, cfg, chat, datasetModelMetadata{ChatModel: "fake"}); err != nil {
		t.Fatal(err)
	}
	if extracted != 2 || decisions != 2 || calls != 1 {
		t.Fatalf("calls: %d %d %d", extracted, decisions, calls)
	}
	var report datasetReport
	readDatasetJSON(t, c.Output+".report.json", &report)
	if report.Status != "completed" || report.WritesConfirmed != 2 || report.EpisodeCount != 2 || report.Answered != 1 || report.SnapshotSHA == "" {
		t.Fatalf("report: %+v", report)
	}
	records := readDatasetLines(t, c.Output+".memories.jsonl")
	episodes := map[memory.MemoryRef]memory.Memory{}
	facts := []memory.Memory{}
	workingOwners := map[string]bool{}
	for _, raw := range records {
		var m memory.Memory
		if err := json.Unmarshal(raw, &m); err != nil {
			t.Fatal(err)
		}
		switch m.Ref.Partition.Layer {
		case "episodic":
			episodes[m.Ref] = m
		case "semantic":
			facts = append(facts, m)
		case "working":
			workingOwners[m.Ref.Partition.Scope.OwnerID] = true
		}
	}
	if len(workingOwners) != 2 {
		t.Fatalf("session states merged: %v", workingOwners)
	}
	if len(facts) != 1 || facts[0].Version != 2 {
		t.Fatalf("facts not updated by model resolver: %+v", facts)
	}
	refs := 0
	for _, source := range facts[0].Sources {
		if source.Memory != nil {
			episode, ok := episodes[*source.Memory]
			if !ok || episode.Version != source.Version {
				t.Fatalf("unmatched source: %+v", source)
			}
			refs++
		}
	}
	if refs != 2 {
		t.Fatalf("old and new original references not preserved: %+v", facts[0].Sources)
	}
	for _, episode := range episodes {
		if _, ok := episode.Attributes["event_time"]; ok {
			t.Fatal("message time falsely promoted to event time")
		}
		if string(episode.Attributes["message_time"]) != `"1:56 pm on 8 May, 2023"` {
			t.Fatalf("lost message time: %v", episode.Attributes)
		}
	}
	writes := readDatasetLines(t, c.Output+".writes.jsonl")
	if len(writes) != 6 {
		t.Fatalf("expected per-phase checkpoints: %d", len(writes))
	}
	contexts := readDatasetLines(t, c.Output+".contexts.jsonl")
	if len(contexts) != 1 {
		t.Fatal(len(contexts))
	}
	var saved struct {
		Bundle pack.Bundle `json:"bundle"`
		Text   string      `json:"rendered_text"`
		Tokens int         `json:"token_count"`
	}
	if err := json.Unmarshal(contexts[0], &saved); err != nil {
		t.Fatal(err)
	}
	count, err := cfg.Counter.Count(context.Background(), saved.Text)
	if err != nil {
		t.Fatal(err)
	}
	if count != saved.Tokens || count != saved.Bundle.TokenCount || count > c.ContextTokens {
		t.Fatal("invalid complete JSON budget")
	}
	seen := map[memory.VersionedRef]bool{}
	for _, item := range saved.Bundle.Items {
		if seen[item.Snapshot] {
			t.Fatal("duplicate snapshot")
		}
		seen[item.Snapshot] = true
		rejectDatasetLabelLeak(t, item)
	}
	if !strings.Contains(string(readDatasetLines(t, c.Output+".questions.jsonl")[0]), "SECRET-GOLD") {
		t.Fatal("evaluation file lost gold")
	}
}

func TestDatasetFailsWithoutOverwritingArtifacts(t *testing.T) {
	c := datasetFixture(t, 1)
	c.MaxQuestions = 1
	sentinel := []byte("keep-existing-output")
	if err := os.WriteFile(c.Output+".contexts.jsonl", sentinel, 0600); err != nil {
		t.Fatal(err)
	}
	err := runDataset(context.Background(), c, testConfig(), func(context.Context, []ollama.Message) (string, error) {
		t.Fatal("model called after collision")
		return "", nil
	}, datasetModelMetadata{})
	if err == nil {
		t.Fatal("accepted existing prefix")
	}
	actual, _ := os.ReadFile(c.Output + ".contexts.jsonl")
	if string(actual) != string(sentinel) {
		t.Fatal("overwrote prior output")
	}
	if _, err := os.Stat(c.Output + ".report.json"); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("created artifacts before complete preflight")
	}
}
func TestDatasetModelFailureRecordsFailedStateAndAcknowledgedOriginal(t *testing.T) {
	c := datasetFixture(t, 1)
	c.MaxQuestions = 1
	cfg := testConfig()
	cfg.Extractor = extract.ExtractorFunc(func(context.Context, extract.Request) (extract.Result, error) {
		return extract.Result{}, errors.New("extraction failed")
	})
	err := runDataset(context.Background(), c, cfg, func(context.Context, []ollama.Message) (string, error) {
		t.Fatal("answered after write failure")
		return "", nil
	}, datasetModelMetadata{})
	if err == nil || !strings.Contains(err.Error(), "extraction failed") {
		t.Fatal(err)
	}
	var report datasetReport
	readDatasetJSON(t, c.Output+".report.json", &report)
	if report.Status != "failed" || report.WritesAttempted != 1 || report.WritesConfirmed != 0 || report.EpisodeCount != 1 || report.Answered != 0 {
		t.Fatalf("failure lost partial state: %+v", report)
	}
	if len(readDatasetLines(t, c.Output+".writes.jsonl")) != 2 {
		t.Fatal("missing failure phase audit")
	}
	if len(readDatasetLines(t, c.Output+".jsonl")) != 0 {
		t.Fatal("failure fabricated answers")
	}
}
func TestDatasetContextBudgetOmitsGroupsWithoutLeakingLabels(t *testing.T) {
	c := datasetFixture(t, 1)
	c.MaxQuestions = 1
	c.ContextTokens = 1
	cfg := testConfig()
	if err := runDataset(context.Background(), c, cfg, func(_ context.Context, messages []ollama.Message) (string, error) {
		rejectDatasetLabelLeak(t, messages)
		return "I don't know.", nil
	}, datasetModelMetadata{}); err != nil {
		t.Fatal(err)
	}
	var report datasetReport
	readDatasetJSON(t, c.Output+".report.json", &report)
	if report.Status != "completed" || len(report.Queries) != 1 || report.Queries[0].ContextTokens > 1 || len(report.Queries[0].Omissions) == 0 {
		t.Fatalf("budget not enforced: %+v", report)
	}
}

func TestDatasetSnapshotComparisonPreservesLargeIntegerPrecision(t *testing.T) {
	if datasetJSONEqual(json.RawMessage(`{"Version":9007199254740992}`), json.RawMessage(`{"Version":9007199254740993}`)) {
		t.Fatal("collapsed distinct uint64 versions")
	}
}

func datasetFailedCheckpoint(t *testing.T, phase string) (datasetOptions, configuration, datasetModelMetadata) {
	t.Helper()
	o := datasetFixture(t, 2)
	o.MaxQuestions = 1
	cfg := testConfig()
	base := cfg.Extractor
	if phase == "semantic" {
		cfg.Extractor = extract.ExtractorFunc(func(ctx context.Context, req extract.Request) (extract.Result, error) {
			if strings.Contains(req.Messages[0].Content, "turn 2") {
				return extract.Result{}, fmt.Errorf("fixture extraction failure")
			}
			return base.Extract(ctx, req)
		})
	} else if phase == "working" {
		counter := cfg.Counter
		cfg.Counter = pack.TokenCounterFunc(func(ctx context.Context, text string) (int, error) {
			if strings.HasPrefix(text, "[raw]") && strings.Contains(text, "turn 2") {
				return 0, fmt.Errorf("fixture working failure")
			}
			return counter.Count(ctx, text)
		})
	} else {
		t.Fatal(phase)
	}
	metadata := datasetModelMetadata{ChatModel: "fake", TokenizerSHA: "fake-hash", ModelDigests: map[string]string{"chat": "pinned", "embed": "pinned-embed"}}
	if err := runDataset(context.Background(), o, cfg, func(context.Context, []ollama.Message) (string, error) {
		t.Fatal("answer after write failure")
		return "", nil
	}, metadata); err == nil {
		t.Fatal("expected failure")
	}
	var report datasetReport
	readDatasetJSON(t, o.Output+".report.json", &report)
	if report.Status != "failed" || report.WritesConfirmed != 1 || report.EpisodeCount != 2 {
		t.Fatalf("bad failed checkpoint: %+v", report)
	}
	return o, testConfig(), metadata
}

func TestDatasetResumeSkipsConfirmedPhasesAndPreservesAuditTimes(t *testing.T) {
	for _, phase := range []string{"semantic", "working"} {
		t.Run(phase, func(t *testing.T) {
			old, cfg, metadata := datasetFailedCheckpoint(t, phase)
			oldRows := readDatasetLines(t, old.Output+".writes.jsonl")
			var prior datasetReport
			readDatasetJSON(t, old.Output+".report.json", &prior)
			o := old
			o.Resume = old.Output
			o.Output = old.Output + "-resumed"
			extracted := 0
			base := cfg.Extractor
			cfg.Extractor = extract.ExtractorFunc(func(ctx context.Context, req extract.Request) (extract.Result, error) {
				extracted++
				rejectDatasetLabelLeak(t, req)
				return base.Extract(ctx, req)
			})
			if err := runDataset(context.Background(), o, cfg, func(_ context.Context, m []ollama.Message) (string, error) {
				rejectDatasetLabelLeak(t, m)
				return "Go", nil
			}, metadata); err != nil {
				t.Fatal(err)
			}
			wantExtract := 1
			if phase == "working" {
				wantExtract = 0
			}
			if extracted != wantExtract {
				t.Fatalf("replayed confirmed semantic phase: %d", extracted)
			}
			var report datasetReport
			readDatasetJSON(t, o.Output+".report.json", &report)
			if report.Status != "completed" || report.WritesConfirmed != 2 || report.WritesAttempted != prior.WritesAttempted+1 || report.EpisodeCount != 2 || report.Resume == nil || report.Resume.InheritedRows != len(oldRows) || report.Resume.InheritedWriteMS != prior.WriteMS || report.WriteMS < prior.WriteMS || report.NewWriteMS <= 0 {
				t.Fatalf("bad resumed statistics: %+v", report)
			}
			rows := readDatasetLines(t, o.Output+".writes.jsonl")
			newCount := 2
			if phase == "working" {
				newCount = 1
			}
			if len(rows) != len(oldRows)+newCount {
				t.Fatal("replayed confirmed stage", len(rows), len(oldRows))
			}
			for i, row := range oldRows {
				if string(rows[i]) != string(row) {
					t.Fatal("altered inherited audit row")
				}
			}
			oldMemory := map[memory.MemoryRef]memory.Memory{}
			for _, raw := range readDatasetLines(t, old.Output+".memories.jsonl") {
				var m memory.Memory
				json.Unmarshal(raw, &m)
				oldMemory[m.Ref] = m
			}
			for _, raw := range readDatasetLines(t, o.Output+".memories.jsonl") {
				var m memory.Memory
				json.Unmarshal(raw, &m)
				if previous, ok := oldMemory[m.Ref]; ok && !datasetJSONEqual(previous, m) {
					t.Fatal("changed a restored snapshot")
				}
			}
			originalAgain := readDatasetLines(t, old.Output+".writes.jsonl")
			if !reflect.DeepEqual(oldRows, originalAgain) {
				t.Fatal("overwrote old prefix")
			}
		})
	}
}

func TestDatasetCheckpointRestorePreservesVersionOrderAndRebuildsIndex(t *testing.T) {
	o := datasetFixture(t, 3)
	o.MaxQuestions = 1
	cfg := testConfig()
	count := 0
	cfg.Resolver, _ = resolve.NewModel(resolve.ModelConfig{Decide: func(context.Context, string) (string, error) {
		count++
		if count == 1 {
			return `{"decisions":[{"action":"ADD","draft_index":0,"target_index":null,"content":"Alice Go preference","reason":"new"}]}`, nil
		}
		return `{"decisions":[{"action":"UPDATE","draft_index":0,"target_index":0,"content":"Alice Go preference updated","reason":"update"}]}`, nil
	}})
	base := cfg.Extractor
	cfg.Extractor = extract.ExtractorFunc(func(ctx context.Context, req extract.Request) (extract.Result, error) {
		if strings.Contains(req.Messages[0].Content, "turn 3") {
			return extract.Result{}, fmt.Errorf("fixture fail")
		}
		return base.Extract(ctx, req)
	})
	metadata := datasetModelMetadata{ChatModel: "fake"}
	if err := runDataset(context.Background(), o, cfg, func(context.Context, []ollama.Message) (string, error) { return "Go", nil }, metadata); err == nil {
		t.Fatal("expected fail")
	}
	var report datasetReport
	readDatasetJSON(t, o.Output+".report.json", &report)
	o.Resume = o.Output
	o.Output += "-restored"
	in, err := loadDataset(o)
	if err != nil {
		t.Fatal(err)
	}
	cp, err := loadDatasetCheckpoint(context.Background(), o, in, cfg, metadata, report.Policy)
	if err != nil {
		t.Fatal(err)
	}
	d, err := newDatasetDemonstration(cfg, o)
	if err != nil {
		t.Fatal(err)
	}
	if err := restoreDatasetCheckpoint(context.Background(), cp, d, in.conversation); err != nil {
		t.Fatal(err)
	}
	got, err := datasetSnapshot(d, in.conversation)
	if err != nil || !datasetJSONEqual(got, cp.records) {
		t.Fatalf("non-exact restore: %v", err)
	}
	for scope, rows := range cp.working {
		if !datasetJSONEqual(rows, d.working.states[scope]) {
			t.Fatal("working order changed")
		}
	}
	result, err := testEngine(t, d, "semantic").Recall(context.Background(), memory.Query{Scope: ownerScope("user", in.conversation), Text: "Alice Go preference", Limit: 10})
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Candidates) != 1 || result.Candidates[0].Memory.Version != 2 {
		t.Fatalf("index not rebuilt from current version: %+v", result)
	}
	// A historical semantic source stays historical; never silently replace V1
	// with current V2. The importer diagnoses it for the final reader.
	patchDatasetCheckpoint(t, o.Resume, func(m memory.Memory) memory.Memory {
		if m.Ref.Partition.Layer == "semantic" && m.Version == 2 {
			ref := m.Ref
			m.Sources = append(m.Sources, memory.SourceRef{Memory: &ref, Version: 1})
		}
		return m
	})
	stale, err := loadDatasetCheckpoint(context.Background(), o, in, cfg, metadata, report.Policy)
	if err != nil || stale.provenance.StaleSemanticSources != 1 {
		t.Fatalf("historical semantic source not diagnosed: %v", err)
	}
}

func TestDatasetResumeRejectsIncompatibilityCancellationForeignAndUnknownSources(t *testing.T) {
	old, cfg, metadata := datasetFailedCheckpoint(t, "semantic")
	var prior datasetReport
	readDatasetJSON(t, old.Output+".report.json", &prior)
	o := old
	o.Resume = old.Output
	o.Output += "-new"
	in, err := loadDataset(o)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := loadDatasetCheckpoint(ctx, o, in, cfg, metadata, prior.Policy); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	for _, field := range []string{"config", "models", "tokenizer", "corpus", "questions", "policy", "scope"} {
		t.Run(field, func(t *testing.T) {
			altered := o
			input := in
			models := metadata
			policy := map[string]string{}
			for k, v := range prior.Policy {
				policy[k] = v
			}
			switch field {
			case "config":
				altered.TopK++
			case "models":
				models.ChatModel = "other"
			case "tokenizer":
				models.TokenizerSHA = "other"
			case "corpus":
				input.corpusSHA = "other"
			case "questions":
				input.questionsSHA = "other"
			case "scope":
				input.conversation = "foreign"
			case "policy":
				policy["working"] = "different"
			}
			if _, err := loadDatasetCheckpoint(context.Background(), altered, input, cfg, models, policy); err == nil {
				t.Fatal("accepted incompatible checkpoint")
			}
		})
	}
	for _, mode := range []string{"foreign", "source", "duplicate", "unacknowledged", "checksum"} {
		t.Run(mode, func(t *testing.T) {
			prefix := filepath.Join(t.TempDir(), "checkpoint")
			for _, suffix := range []string{".report.json", ".writes.jsonl", ".questions.jsonl", ".memories.jsonl"} {
				data, e := os.ReadFile(old.Output + suffix)
				if e != nil {
					t.Fatal(e)
				}
				if e = os.WriteFile(prefix+suffix, data, 0600); e != nil {
					t.Fatal(e)
				}
			}
			rows := readDatasetLines(t, prefix+".memories.jsonl")
			var m memory.Memory
			json.Unmarshal(rows[0], &m)
			switch mode {
			case "foreign":
				m.Ref.Partition.Scope.OwnerID = "foreign"
			case "source":
				m.Sources = []memory.SourceRef{{ID: "made-up", Role: "user"}}
			case "unacknowledged":
				m.Version++
			case "duplicate":
				rows = append(rows, rows[0])
			case "checksum":
			}
			if mode != "duplicate" && mode != "checksum" {
				rows[0], _ = json.Marshal(m)
			}
			f, e := os.Create(prefix + ".memories.jsonl")
			if e != nil {
				t.Fatal(e)
			}
			for _, row := range rows {
				if e = json.NewEncoder(f).Encode(row); e != nil {
					t.Fatal(e)
				}
			}
			f.Close()
			if mode == "checksum" {
				data, e := os.ReadFile(prefix + ".memories.jsonl")
				if e != nil {
					t.Fatal(e)
				}
				if e := os.WriteFile(prefix+".memories.jsonl", append(data, byte(10)), 0600); e != nil {
					t.Fatal(e)
				}
			}
			altered := o
			altered.Resume = prefix
			if _, err := loadDatasetCheckpoint(context.Background(), altered, in, cfg, metadata, prior.Policy); err == nil {
				t.Fatal("accepted modified snapshot")
			}
		})
	}
	if err := runDataset(context.Background(), datasetOptions{Corpus: o.Corpus, Questions: o.Questions, Output: old.Output, Resume: old.Output, MaxQuestions: o.MaxQuestions, ContextTokens: o.ContextTokens, WorkingTokens: o.WorkingTokens, CandidateLimit: o.CandidateLimit, TopK: o.TopK, ExistingLimit: o.ExistingLimit, EvidenceLimit: o.EvidenceLimit}, cfg, func(context.Context, []ollama.Message) (string, error) {
		t.Fatal("model called for old output")
		return "", nil
	}, metadata); err == nil {
		t.Fatal("overwrote old prefix")
	}
}

func patchDatasetCheckpoint(t *testing.T, prefix string, change func(memory.Memory) memory.Memory) {
	t.Helper()
	for _, suffix := range []string{".memories.jsonl", ".writes.jsonl"} {
		rows := readDatasetLines(t, prefix+suffix)
		f, err := os.Create(prefix + suffix)
		if err != nil {
			t.Fatal(err)
		}
		for _, raw := range rows {
			var value any
			if suffix == ".memories.jsonl" {
				var m memory.Memory
				if err = json.Unmarshal(raw, &m); err != nil {
					t.Fatal(err)
				}
				value = change(m)
			} else {
				var row datasetPhaseRow
				if err = json.Unmarshal(raw, &row); err != nil {
					t.Fatal(err)
				}
				for i, m := range row.Memories {
					row.Memories[i] = change(m)
				}
				value = row
			}
			if err = json.NewEncoder(f).Encode(value); err != nil {
				t.Fatal(err)
			}
		}
		if err = f.Close(); err != nil {
			t.Fatal(err)
		}
	}
	var report datasetReport
	readDatasetJSON(t, prefix+".report.json", &report)
	hash, err := datasetReadJSONL(prefix+".memories.jsonl", func(json.RawMessage) error { return nil })
	if err != nil {
		t.Fatal(err)
	}
	report.SnapshotSHA = hash
	raw, err := json.Marshal(report)
	if err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(prefix+".report.json", raw, 0600); err != nil {
		t.Fatal(err)
	}
}

func TestDatasetResumeChecksSourcesEvenWithMatchingReceiptsAndChecksum(t *testing.T) {
	for _, mode := range []string{"unknown-external", "unknown-version", "cross-session"} {
		t.Run(mode, func(t *testing.T) {
			old, cfg, metadata := datasetFailedCheckpoint(t, "semantic")
			var prior datasetReport
			readDatasetJSON(t, old.Output+".report.json", &prior)
			rows := readDatasetLines(t, old.Output+".memories.jsonl")
			var episode memory.Memory
			for _, raw := range rows {
				var m memory.Memory
				json.Unmarshal(raw, &m)
				if m.Ref.Partition.Layer == "episodic" {
					episode = m
					break
				}
			}
			patchDatasetCheckpoint(t, old.Output, func(m memory.Memory) memory.Memory {
				if mode == "cross-session" {
					if m.Ref.Partition.Layer == "working" {
						m.Sources = []memory.SourceRef{{ID: "D1:2", Role: "user"}}
					}
					return m
				}
				if m.Ref.Partition.Layer == "semantic" {
					if mode == "unknown-external" {
						m.Sources = []memory.SourceRef{{ID: "invented", Role: "user"}}
					} else {
						ref := episode.Ref
						m.Sources = []memory.SourceRef{{Memory: &ref, Version: 99}}
					}
				}
				return m
			})
			o := old
			o.Resume = old.Output
			o.Output += "-new"
			in, err := loadDataset(o)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := loadDatasetCheckpoint(context.Background(), o, in, cfg, metadata, prior.Policy); err == nil {
				t.Fatal("accepted invalid source despite matched receipts/checksum")
			}
		})
	}
}

func TestDatasetFailedResumeCanResumeAgainWithoutDuplicatingEpisodes(t *testing.T) {
	old, cfg, metadata := datasetFailedCheckpoint(t, "semantic")
	o := old
	o.Resume = old.Output
	o.Output += "-failed-resume"
	healthy := cfg.Extractor
	cfg.Extractor = extract.ExtractorFunc(func(context.Context, extract.Request) (extract.Result, error) {
		return extract.Result{}, fmt.Errorf("fail again")
	})
	answer := func(context.Context, []ollama.Message) (string, error) { return "Go", nil }
	if err := runDataset(context.Background(), o, cfg, answer, metadata); err == nil {
		t.Fatal("expected resumed failure")
	}
	var report datasetReport
	readDatasetJSON(t, o.Output+".report.json", &report)
	if report.Status != "failed" || report.WritesConfirmed != 1 || report.EpisodeCount != 2 {
		t.Fatalf("lost checkpoint: %+v", report)
	}
	cfg.Extractor = healthy
	next := o
	next.Resume = o.Output
	next.Output += "-done"
	if err := runDataset(context.Background(), next, cfg, answer, metadata); err != nil {
		t.Fatal(err)
	}
	readDatasetJSON(t, next.Output+".report.json", &report)
	if report.Status != "completed" || report.EpisodeCount != 2 || report.WritesConfirmed != 2 || report.WritesAttempted != 4 {
		t.Fatalf("bad repeated resume: %+v", report)
	}
}

// Optional read-only validation of an actual failed run, without any model call.
// The real tokenizer is allowed; this does not restore an index or start a run.
func TestDatasetSavedCheckpointValidationOnly(t *testing.T) {
	prefix := os.Getenv("GOMEMORY_VALIDATE_CHECKPOINT")
	if prefix == "" {
		t.Skip("no saved checkpoint supplied")
	}
	var old datasetReport
	readDatasetJSON(t, prefix+".report.json", &old)
	cfg := testConfig()
	space, _ := json.Marshal(old.Space)
	if err := json.Unmarshal(space, &cfg.Space); err != nil {
		t.Fatal(err)
	}
	cfg.Counter = tokenizer(old.Models.TokenizerPython, old.Models.TokenizerPath)
	root, err := filepath.Abs("../..")
	if err != nil {
		t.Fatal(err)
	}
	o := old.Options
	if !filepath.IsAbs(o.Corpus) {
		o.Corpus = filepath.Join(root, o.Corpus)
	}
	if !filepath.IsAbs(o.Questions) {
		o.Questions = filepath.Join(root, o.Questions)
	}
	o.Resume = prefix
	o.Output = prefix + "-validation-only"
	in, err := loadDataset(o)
	if err != nil {
		t.Fatal(err)
	}
	cp, err := loadDatasetCheckpoint(context.Background(), o, in, cfg, old.Models, old.Policy)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("validated: completed=%d partial phases=%d snapshots=%d inherited_rows=%d stale_semantic_sources=%d", cp.completed, len(cp.phases)%3, len(cp.records), len(cp.rows), cp.provenance.StaleSemanticSources)
}
