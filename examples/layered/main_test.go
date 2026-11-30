package main

import (
	"context"
	"encoding/json"
	"errors"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	memory "gomemory"
	"gomemory/consolidate"
	"gomemory/embedding"
	"gomemory/extract"
	"gomemory/pack"
	"gomemory/read"
	"gomemory/resolve"
	"gomemory/write"
)

type fakeEmbedding struct{}

func (fakeEmbedding) Space(context.Context) (embedding.Space, error) { return demoSpace(), nil }
func (fakeEmbedding) Embed(_ context.Context, req embedding.Request) (embedding.Result, error) {
	out := embedding.Result{Space: req.Space}
	for range req.Texts {
		out.Vectors = append(out.Vectors, []float32{1, 0})
	}
	return out, nil
}
func demoSpace() embedding.Space {
	return embedding.Space{ID: "test-space", Dimensions: 2, Metric: embedding.MetricCosine}
}

// Unit-test counter only: deterministic invented token units exercise budgeting.
// The CLI uses an actual Qwen tokenizer, never this function.
func testCounter() pack.TokenCounter {
	return pack.TokenCounterFunc(func(_ context.Context, text string) (int, error) { return len(strings.Fields(text)), nil })
}
func testSummary(_ context.Context, req consolidate.SummaryRequest) (consolidate.SummaryResult, error) {
	var sources []memory.SourceRef
	for _, item := range req.Items {
		sources = append(sources, item.Sources...)
	}
	return consolidate.SummaryResult{Content: "Earlier preferences.", Sources: sources}, nil
}
func testConfig() configuration {
	return configuration{Embedder: fakeEmbedding{}, Space: demoSpace(), Counter: testCounter(), WorkingBudget: 12, Summarizer: consolidate.SummarizerFunc(testSummary), Resolver: resolve.Append(), Extractor: extract.ExtractorFunc(func(_ context.Context, req extract.Request) (extract.Result, error) {
		return extract.Result{Drafts: []memory.Draft{{Kind: memory.KindPreference, Content: req.Messages[0].Content, Sources: req.Messages[0].Sources}}}, nil
	})}
}
func newTestDemo(t *testing.T, c configuration) *demonstration {
	t.Helper()
	d, err := newDemonstration(c)
	if err != nil {
		t.Fatal(err)
	}
	return d
}
func testEngine(t *testing.T, d *demonstration, layer string) *memory.Engine {
	t.Helper()
	e, err := d.engine(layer)
	if err != nil {
		t.Fatal(err)
	}
	return e
}
func request(scope memory.Scope, text, id string) memory.RememberRequest {
	return memory.RememberRequest{Scope: scope, Content: text, Sources: []memory.SourceRef{{ID: id, Role: "user"}}}
}

func TestFourLayersKeepScopesAndRawEventsIndependent(t *testing.T) {
	ctx := context.Background()
	d := newTestDemo(t, testConfig())
	var names []string
	for _, layer := range d.layers {
		names = append(names, layer.Name)
		if layer.Writer == nil || layer.Retriever == nil {
			t.Fatal("missing capabilities")
		}
	}
	if !reflect.DeepEqual(names, []string{"working", "episodic", "semantic", "procedural"}) {
		t.Fatal(names)
	}
	user := ownerScope("user", "alice")
	session := ownerScope("session", "alice", "agent", "one")
	agent := ownerScope("agent", "agent")
	ep := testEngine(t, d, "episodic")
	sem := testEngine(t, d, "semantic")
	work := testEngine(t, d, "working")
	proc := testEngine(t, d, "procedural")
	req := request(user, "Alice prefers Go for backend services.", "event-1")
	req.Kind = memory.KindEvent
	req.Attributes = map[string]json.RawMessage{"event_time": json.RawMessage(`"2023-05-08T13:56:00Z"`), "speaker": json.RawMessage(`"Alice"`)}
	raw, err := ep.Remember(ctx, req)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := sem.Remember(ctx, req); err != nil {
		t.Fatal(err)
	}
	req.Scope = session
	if _, err := work.Remember(ctx, req); err != nil {
		t.Fatal(err)
	}
	if _, err := proc.Remember(ctx, memory.RememberRequest{Scope: agent, Kind: memory.KindProcedure, Content: "Review diffs and run focused tests."}); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		engine     *memory.Engine
		authorized memory.Scope
		text       string
	}{{sem, user, "backend services"}, {work, session, ""}, {proc, agent, "review tests"}} {
		found, err := tc.engine.Recall(ctx, memory.Query{Scope: tc.authorized, Text: tc.text, Limit: 10})
		if err != nil || len(found.Candidates) == 0 {
			t.Fatalf("recall: %+v %v", found, err)
		}
		foreign := tc.authorized
		foreign.OwnerID = "other"
		leaked, err := tc.engine.Recall(ctx, memory.Query{Scope: foreign, Text: tc.text, Limit: 10})
		if err != nil || len(leaked.Candidates) != 0 {
			t.Fatalf("scope leak: %+v %v", leaked, err)
		}
	}
	persisted, err := d.records.Get(ctx, raw.Memories[0].Ref)
	if err != nil {
		t.Fatal(err)
	}
	if persisted.Kind != memory.KindEvent || string(persisted.Attributes["speaker"]) != `"Alice"` || persisted.Content != "Alice prefers Go for backend services." {
		t.Fatalf("raw changed: %+v", persisted)
	}
	// JSON tuple owner IDs cannot collide when IDs contain separators.
	if ownerScope("session", "a/b", "c") == ownerScope("session", "a", "b/c") {
		t.Fatal("ambiguous owner identity")
	}
}

func TestWorkingCompressionRecountsAndRetainsNewestAndSources(t *testing.T) {
	ctx := context.Background()
	c := testConfig()
	c.WorkingBudget = 10
	calls := 0
	c.Summarizer = consolidate.SummarizerFunc(func(ctx context.Context, req consolidate.SummaryRequest) (consolidate.SummaryResult, error) {
		calls++
		if req.Partition.Layer != "working" || req.MaxOutputTokens <= 0 {
			t.Fatal(req)
		}
		return testSummary(ctx, req)
	})
	d := newTestDemo(t, c)
	engine := testEngine(t, d, "working")
	scope := ownerScope("session", "alice", "a", "one")
	first := request(scope, "one two three four five six", "first")
	if _, err := engine.Remember(ctx, first); err != nil {
		t.Fatal(err)
	}
	newest := "newest message must stay intact"
	if _, err := engine.Remember(ctx, request(scope, newest, "second")); err != nil {
		t.Fatal(err)
	}
	found, err := engine.Recall(ctx, memory.Query{Scope: scope, Limit: 10})
	if err != nil {
		t.Fatal(err)
	}
	if calls != 1 || len(found.Candidates) != 2 || found.Candidates[0].Memory.Kind != memory.KindSummary || found.Candidates[1].Memory.Content != newest {
		t.Fatalf("compression: %+v calls=%d", found, calls)
	}
	if found.Candidates[0].Memory.Sources[0].ID != "first" {
		t.Fatal("lost provenance")
	}
	records := []memory.Memory{found.Candidates[0].Memory, found.Candidates[1].Memory}
	count, _ := c.Counter.Count(ctx, renderWorking(records))
	if count > c.WorkingBudget {
		t.Fatal("budget exceeded")
	}
	found.Candidates[0].Memory.Sources[0].ID = "mutated"
	again, _ := engine.Recall(ctx, memory.Query{Scope: scope, Limit: 10})
	if again.Candidates[0].Memory.Sources[0].ID != "first" {
		t.Fatal("returned state aliases internal state")
	}
}

func TestWorkingFailureKeepsStateAndEpisodicOriginal(t *testing.T) {
	cause := errors.New("summary service failed")
	ctx := context.Background()
	for _, tc := range []struct {
		name    string
		summary consolidate.Summarizer
		want    error
	}{
		{"model error", consolidate.SummarizerFunc(func(context.Context, consolidate.SummaryRequest) (consolidate.SummaryResult, error) {
			return consolidate.SummaryResult{}, cause
		}), cause},
		{"oversized summary", consolidate.SummarizerFunc(func(_ context.Context, req consolidate.SummaryRequest) (consolidate.SummaryResult, error) {
			return consolidate.SummaryResult{Content: strings.Repeat("large ", 30), Sources: req.Items[0].Sources}, nil
		}), memory.ErrInvalid},
		{"forged source", consolidate.SummarizerFunc(func(context.Context, consolidate.SummaryRequest) (consolidate.SummaryResult, error) {
			return consolidate.SummaryResult{Content: "small", Sources: []memory.SourceRef{{ID: "forged", Role: "user"}}}, nil
		}), memory.ErrInvalid},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := testConfig()
			c.WorkingBudget = 8
			c.Summarizer = tc.summary
			d := newTestDemo(t, c)
			w := testEngine(t, d, "working")
			ep := testEngine(t, d, "episodic")
			scope := ownerScope("session", "a")
			if _, err := w.Remember(ctx, request(scope, "one two three four five", "first")); err != nil {
				t.Fatal(err)
			}
			original, _ := w.Recall(ctx, memory.Query{Scope: scope})
			second := request(scope, "six seven eight nine ten", "second")
			saved, err := ep.Remember(ctx, second)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := w.Remember(ctx, second); !errors.Is(err, tc.want) {
				t.Fatalf("wrong error: %v", err)
			}
			after, _ := w.Recall(ctx, memory.Query{Scope: scope})
			if !reflect.DeepEqual(original, after) {
				t.Fatal("failed compression modified state")
			}
			if _, err := d.records.Get(ctx, saved.Memories[0].Ref); err != nil {
				t.Fatal("episodic original lost")
			}
		})
	}
}

func TestSemanticModelUsesExistingAndUpdatesWithCAS(t *testing.T) {
	calls := 0
	resolver, err := resolve.NewModel(resolve.ModelConfig{Decide: func(_ context.Context, prompt string) (string, error) {
		calls++
		if calls == 1 {
			return `{"decisions":[{"action":"ADD","draft_index":0,"target_index":null,"content":"Alice prefers Python.","reason":"new fact"}]}`, nil
		}
		if !strings.Contains(prompt, "Alice prefers Python.") {
			t.Fatal("loader did not supply previous fact")
		}
		return `{"decisions":[{"action":"UPDATE","draft_index":0,"target_index":0,"content":"Alice now prefers Go.","reason":"explicit correction"}]}`, nil
	}})
	if err != nil {
		t.Fatal(err)
	}
	c := testConfig()
	c.Resolver = resolver
	d := newTestDemo(t, c)
	engine := testEngine(t, d, "semantic")
	scope := ownerScope("user", "alice")
	first, err := engine.Remember(context.Background(), request(scope, "Alice prefers Python.", "one"))
	if err != nil {
		t.Fatal(err)
	}
	second, err := engine.Remember(context.Background(), request(scope, "Alice now prefers Go.", "two"))
	if err != nil {
		t.Fatal(err)
	}
	if len(first.Memories) != 1 || len(second.Memories) != 1 || first.Memories[0].Ref != second.Memories[0].Ref || second.Memories[0].Version != 2 || second.Memories[0].Content != "Alice now prefers Go." {
		t.Fatalf("not an update: %+v %+v", first, second)
	}
}

func TestContextReaderUsesCompleteSerializedBudget(t *testing.T) {
	c := testConfig()
	d := newTestDemo(t, c)
	scope := ownerScope("agent", "a")
	proc := testEngine(t, d, "procedural")
	if _, err := proc.Remember(context.Background(), memory.RememberRequest{Scope: scope, Kind: memory.KindProcedure, Content: "Review diffs and run tests."}); err != nil {
		t.Fatal(err)
	}
	reader, err := d.contextReader("procedural")
	if err != nil {
		t.Fatal(err)
	}
	for _, budget := range []int{1, 100} {
		result, err := reader.ReadContext(context.Background(), read.ContextRequest{Query: memory.Query{Scope: scope, Text: "review tests", Limit: 5}, MaxTokens: budget})
		if err != nil {
			t.Fatal(err)
		}
		measured, _ := c.Counter.Count(context.Background(), renderBundle(result.Bundle.Items))
		if result.Bundle.TokenCount != measured || measured > budget {
			t.Fatalf("incorrect budget: %+v", result)
		}
		if budget == 1 && len(result.Bundle.Items) != 0 {
			t.Fatal("oversize item included")
		}
	}
}

func TestTokenizerRequiresActualHostTokenizerAndHonorsCancellation(t *testing.T) {
	if _, err := tokenizer("", "").Count(context.Background(), "hello"); err == nil {
		t.Fatal("silent estimate")
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := tokenizer("python3", "missing.json").Count(ctx, "hello"); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	c := testConfig()
	c.Counter = nil
	if _, err := newDemonstration(c); !errors.Is(err, memory.ErrInvalid) {
		t.Fatal(err)
	}
}

func TestWorkingConcurrentWritesAreNotLost(t *testing.T) {
	c := testConfig()
	c.WorkingBudget = 1000
	d := newTestDemo(t, c)
	scope := ownerScope("session", "concurrent")
	var group sync.WaitGroup
	for i := 0; i < 10; i++ {
		group.Add(1)
		go func() {
			defer group.Done()
			_, err := d.working.Write(context.Background(), memory.WriteRequest{RememberRequest: request(scope, "short message", "message"), Layer: "working"})
			if err != nil {
				t.Error(err)
			}
		}()
	}
	group.Wait()
	result, err := d.working.Retrieve(context.Background(), memory.RetrieveRequest{Query: memory.Query{Scope: scope, Limit: 20}, Layer: "working"})
	if err != nil || len(result) != 10 {
		t.Fatalf("lost concurrent write: %d, %v", len(result), err)
	}
}

func TestWorkingCopiesIncomingTTLAndSummaryUsesEarliestInputTTL(t *testing.T) {
	ctx := context.Background()
	c := testConfig()
	c.WorkingBudget = 10
	d := newTestDemo(t, c)
	scope := ownerScope("session", "ttl")
	partition := memory.Partition{Scope: scope, Layer: "working"}
	early, late := time.Now().Add(time.Hour), time.Now().Add(2*time.Hour)
	originalEarly := early
	d.working.states[scope] = []memory.Memory{
		{Ref: memory.MemoryRef{Partition: partition, ID: "first"}, Kind: memory.KindRaw, Content: "first older message", Version: 1, Status: memory.StatusActive, ExpiresAt: &early, Sources: []memory.SourceRef{{ID: "first"}}},
		{Ref: memory.MemoryRef{Partition: partition, ID: "second"}, Kind: memory.KindRaw, Content: "second older message", Version: 1, Status: memory.StatusActive, ExpiresAt: &late, Sources: []memory.SourceRef{{ID: "second"}}},
	}
	incomingExpiry := time.Now().Add(3 * time.Hour)
	req := memory.WriteRequest{RememberRequest: request(scope, "new message stays", "new"), Layer: "working"}
	req.ExpiresAt = &incomingExpiry
	expectedIncoming := incomingExpiry
	result, err := d.working.Write(ctx, req)
	if err != nil || len(result.Memories) != 2 {
		t.Fatalf("summary write: %+v %v", result, err)
	}
	summary, newest := result.Memories[0], result.Memories[1]
	if summary.Kind != memory.KindSummary || summary.ExpiresAt == nil || !summary.ExpiresAt.Equal(originalEarly) {
		t.Fatalf("summary TTL not clamped: %+v", summary)
	}
	if newest.ExpiresAt == nil || !newest.ExpiresAt.Equal(expectedIncoming) {
		t.Fatal("incoming TTL dropped")
	}
	incomingExpiry = time.Now().Add(-time.Hour)
	*summary.ExpiresAt = incomingExpiry
	stored := d.working.states[scope]
	if !stored[0].ExpiresAt.Equal(originalEarly) || !stored[1].ExpiresAt.Equal(expectedIncoming) {
		t.Fatal("TTL aliases input/output")
	}
	// Summary expiry cannot extend when summarized again.
	if got := earliestWorkingExpiry(stored); got == nil || !got.Equal(originalEarly) {
		t.Fatal("summary TTL lost on rolling compression")
	}
}

func TestWorkingExpiredAndInactiveStateIsNotCountedOrSummarized(t *testing.T) {
	ctx := context.Background()
	c := testConfig()
	c.WorkingBudget = 8
	c.Counter = pack.TokenCounterFunc(func(_ context.Context, text string) (int, error) {
		if strings.Contains(text, "EXPIRED_SECRET") || strings.Contains(text, "DELETED_SECRET") {
			t.Fatal("invisible state entered tokenizer")
		}
		return len(strings.Fields(text)), nil
	})
	c.Summarizer = consolidate.SummarizerFunc(func(context.Context, consolidate.SummaryRequest) (consolidate.SummaryResult, error) {
		t.Fatal("expired state triggered summary")
		return consolidate.SummaryResult{}, nil
	})
	d := newTestDemo(t, c)
	scope := ownerScope("session", "expired")
	past := time.Now().Add(-time.Hour)
	d.working.states[scope] = []memory.Memory{
		{Kind: memory.KindSummary, Content: "EXPIRED_SECRET", Status: memory.StatusActive, ExpiresAt: &past},
		{Kind: memory.KindRaw, Content: "DELETED_SECRET", Status: memory.StatusDeleted},
	}
	result, err := d.working.Write(ctx, memory.WriteRequest{RememberRequest: request(scope, "new valid message", "new"), Layer: "working"})
	if err != nil || len(result.Memories) != 1 || result.Memories[0].ExpiresAt != nil {
		t.Fatalf("expired summary inherited: %+v %v", result, err)
	}
	expiredReq := request(scope, "already expired input", "expired")
	expiredReq.ExpiresAt = &past
	before := cloneRecords(d.working.states[scope])
	if _, err := d.working.Write(ctx, memory.WriteRequest{RememberRequest: expiredReq, Layer: "working"}); !errors.Is(err, memory.ErrInvalid) {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(before, d.working.states[scope]) {
		t.Fatal("rejected expired input changed state")
	}
}

func TestWorkingExpiryDuringProcessingCannotReviveContent(t *testing.T) {
	for _, phase := range []string{"summary source", "summary incoming", "count incoming"} {
		t.Run(phase, func(t *testing.T) {
			ctx := context.Background()
			c := testConfig()
			c.WorkingBudget = 8
			deadline := time.Now().Add(100 * time.Millisecond)
			calls := 0
			c.Summarizer = consolidate.SummarizerFunc(func(ctx context.Context, req consolidate.SummaryRequest) (consolidate.SummaryResult, error) {
				calls++
				time.Sleep(max(time.Duration(0), time.Until(deadline)) + time.Millisecond)
				return testSummary(ctx, req)
			})
			if phase == "count incoming" {
				c.Counter = pack.TokenCounterFunc(func(_ context.Context, text string) (int, error) {
					calls++
					time.Sleep(max(time.Duration(0), time.Until(deadline)) + time.Millisecond)
					return 1, nil
				})
			}
			d := newTestDemo(t, c)
			scope := ownerScope("session", phase)
			old := memory.Memory{Ref: memory.MemoryRef{Partition: memory.Partition{Scope: scope, Layer: "working"}, ID: "old"}, Kind: memory.KindRaw, Content: "one two three four five", Version: 1, Status: memory.StatusActive, Sources: []memory.SourceRef{{ID: "old"}}}
			if phase == "summary source" {
				old.ExpiresAt = &deadline
			}
			d.working.states[scope] = []memory.Memory{old.Clone()}
			before := cloneRecords(d.working.states[scope])
			req := request(scope, "six seven eight nine ten", "new")
			if phase != "summary source" {
				req.ExpiresAt = &deadline
			}
			_, err := d.working.Write(ctx, memory.WriteRequest{RememberRequest: req, Layer: "working"})
			if !errors.Is(err, memory.ErrInvalid) || calls != 1 {
				t.Fatalf("expiry not checked after %s: %v calls=%d", phase, err, calls)
			}
			if !reflect.DeepEqual(before, d.working.states[scope]) {
				t.Fatal("expiry failure changed old state")
			}
		})
	}
}

func TestHostEventMetadataSurvivesExtractionIntoResolver(t *testing.T) {
	c := testConfig()
	ctx := context.Background()
	occurred := time.Date(2020, 4, 5, 6, 7, 8, 0, time.UTC)
	source := memory.SourceRef{ID: "historical-event", Role: "user"}
	extracted, resolved := false, false
	c.Extractor = extract.ExtractorFunc(func(_ context.Context, req extract.Request) (extract.Result, error) {
		extracted = true
		if !strings.Contains(req.Messages[0].Content, occurred.Format(time.RFC3339)) || !strings.Contains(req.Messages[0].Content, "Alice") || !strings.Contains(req.Messages[0].Content, "I prefer Go.") {
			t.Fatalf("metadata missing from model input: %+v", req.Messages)
		}
		if !reflect.DeepEqual(req.Messages[0].Sources, []memory.SourceRef{source}) {
			t.Fatal("source rewritten")
		}
		return extract.Result{Drafts: []memory.Draft{{Kind: memory.KindPreference, Content: "Alice preferred Go.", Sources: []memory.SourceRef{source}, Attributes: map[string]json.RawMessage{"speaker": json.RawMessage(`"wrong-model-speaker"`), "event_time": json.RawMessage(`"wrong-model-date"`)}}}}, nil
	})
	c.Resolver = resolve.ResolverFunc(func(ctx context.Context, req resolve.Request) (resolve.Result, error) {
		resolved = true
		draft := req.Drafts[0]
		if draft.ValidFrom == nil || !draft.ValidFrom.Equal(occurred) || string(draft.Attributes["speaker"]) != `"Alice"` || string(draft.Attributes["event_time"]) != `"2020-04-05T06:07:08Z"` {
			t.Fatalf("typed event metadata lost: %+v", draft)
		}
		return resolve.Append().Resolve(ctx, req)
	})
	d := newTestDemo(t, c)
	engine := testEngine(t, d, "semantic")
	input := request(ownerScope("user", "alice"), "I prefer Go.", source.ID)
	input.Attributes = map[string]json.RawMessage{"event_time": json.RawMessage(`"2020-04-05T06:07:08Z"`), "speaker": json.RawMessage(`"Alice"`)}
	before := input.Clone()
	result, err := engine.Remember(ctx, input)
	if err != nil || !extracted || !resolved || len(result.Memories) != 1 {
		t.Fatalf("metadata pipeline: %+v %v", result, err)
	}
	if !result.Memories[0].ValidFrom.Equal(occurred) || !result.Memories[0].RecordedAt.After(occurred) {
		t.Fatal("arrival time replaced historical event time")
	}
	if !reflect.DeepEqual(input, before) {
		t.Fatal("host metadata mutated")
	}
}

func TestInvalidEventMetadataNeverReachesExtractor(t *testing.T) {
	for _, attributes := range []map[string]json.RawMessage{
		{"event_time": json.RawMessage(`"last year"`)},
		{"event_time": json.RawMessage("42")},
		{"speaker": json.RawMessage("null")},
	} {
		preparer, err := eventPreparer(extract.ExtractorFunc(func(context.Context, extract.Request) (extract.Result, error) {
			t.Fatal("invalid host metadata entered model")
			return extract.Result{}, nil
		}))
		if err != nil {
			t.Fatal(err)
		}
		input := request(ownerScope("user", "alice"), "text", "source")
		input.Attributes = attributes
		if _, err := preparer.Prepare(context.Background(), write.PreparationRequest{Input: memory.WriteRequest{RememberRequest: input, Layer: "semantic"}}); !errors.Is(err, memory.ErrInvalid) {
			t.Fatal(err)
		}
	}
}

func TestCanceledWorkingWriteDoesNotChangeState(t *testing.T) {
	d := newTestDemo(t, testConfig())
	scope := ownerScope("session", "a")
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err := d.working.Write(ctx, memory.WriteRequest{RememberRequest: request(scope, "text", "s"), Layer: "working"})
	if !errors.Is(err, context.Canceled) || len(d.working.states) != 0 {
		t.Fatal("cancelled write stored state")
	}
}

func TestJointContextBindsScopesExpandsEvidenceAndSelectsProcedures(t *testing.T) {
	ctx := context.Background()
	c := testConfig()
	c.WorkingBudget = 1000
	c.Extractor = extract.ExtractorFunc(func(_ context.Context, req extract.Request) (extract.Result, error) {
		return extract.Result{Drafts: []memory.Draft{{Kind: memory.KindPreference, Content: "Alice prefers Go for backend services.", Sources: req.Messages[0].Sources}}}, nil
	})
	d := newTestDemo(t, c)
	user := ownerScope("user", "alice")
	session := ownerScope("session", "alice", "assistant", "one")
	agent := ownerScope("agent", "assistant")
	input := request(user, "Alice: Go is my backend language.", "event-go")
	input.Kind = memory.KindEvent
	input.Attributes = map[string]json.RawMessage{"event_time": json.RawMessage(
		`"2023-05-08T13:56:00Z"`), "speaker": json.RawMessage(`"Alice"`)}
	raw, err := testEngine(t, d, "episodic").Remember(ctx, input)
	if err != nil {
		t.Fatal(err)
	}
	facts, err := testEngine(t, d, "semantic").Remember(ctx, input)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := testEngine(t, d, "working").Remember(ctx, memory.RememberRequest{Scope: session, Content: "Current task: choose a backend language."}); err != nil {
		t.Fatal(err)
	}
	if _, err := testEngine(t, d, "working").Remember(ctx, memory.RememberRequest{Scope: ownerScope("session", "other"), Content: "FOREIGN_SESSION_SECRET"}); err != nil {
		t.Fatal(err)
	}
	if _, err := testEngine(t, d, "procedural").Remember(ctx, memory.RememberRequest{Scope: agent, Kind: memory.KindProcedure, Content: "Go backend review steps: run tests."}); err != nil {
		t.Fatal(err)
	}
	for _, procedures := range []bool{false, true} {
		reader, err := d.jointContextReader(user, session, agent, procedures)
		if err != nil {
			t.Fatal(err)
		}
		req := read.ContextRequest{Query: memory.Query{Scope: user, Text: "Go backend", Limit: 12}, MaxTokens: 10000}
		result, err := reader.ReadContext(ctx, req)
		if err != nil {
			t.Fatal(err)
		}
		byRef := make(map[memory.MemoryRef]int)
		sections := make(map[string]int)
		for _, item := range result.Bundle.Items {
			byRef[item.Snapshot.Ref]++
			if item.Metadata == nil {
				t.Fatal("context lost layer/time metadata")
			}
			sections[item.Metadata.Section]++
			if item.Snapshot.Ref.Partition.Layer == "working" && item.Snapshot.Ref.Partition.Scope != session {
				t.Fatal("working scope changed")
			}
			if item.Snapshot.Ref == raw.Memories[0].Ref && string(item.Metadata.Attributes["speaker"]) != `"Alice"` {
				t.Fatal("original evidence speaker lost")
			}
		}
		if byRef[raw.Memories[0].Ref] != 1 || byRef[facts.Memories[0].Ref] != 1 || sections["working"] != 1 {
			t.Fatalf("missing or duplicated context: refs=%+v sections=%+v", byRef, sections)
		}
		if (sections["procedural"] > 0) != procedures {
			t.Fatalf("procedure selection ignored: %+v", sections)
		}
		rendered, err := pack.RenderContext(result.Bundle)
		if err != nil || !json.Valid([]byte(rendered)) || strings.Contains(rendered, "FOREIGN_SESSION_SECRET") {
			t.Fatalf("invalid or foreign context: %s %v", rendered, err)
		}
		measured, _ := c.Counter.Count(ctx, rendered)
		if measured != result.Bundle.TokenCount || measured > req.MaxTokens {
			t.Fatalf("complete serialization budget mismatch: %d %+v", measured, result.Bundle)
		}
		req.Query.Scope = ownerScope("user", "other")
		foreign, err := reader.ReadContext(ctx, req)
		if !errors.Is(err, memory.ErrInvalid) || len(foreign.Bundle.Items) != 0 {
			t.Fatalf("reader reused for unauthorized user: %+v %v", foreign, err)
		}
	}
}

func TestEventSourceResolutionRequiresExactUniqueIDsAndRoles(t *testing.T) {
	ctx := context.Background()
	d := newTestDemo(t, testConfig())
	user := ownerScope("user", "alice")
	engine := testEngine(t, d, "episodic")
	input := request(user, "Original event about Go.", "event-1")
	first, err := engine.Remember(ctx, input)
	if err != nil {
		t.Fatal(err)
	}
	// A same-named event in another user's partition must not make this ambiguous.
	foreign := input.Clone()
	foreign.Scope = ownerScope("user", "other")
	if _, err := engine.Remember(ctx, foreign); err != nil {
		t.Fatal(err)
	}
	record := memory.Memory{Sources: append(input.Clone().Sources, input.Clone().Sources...)}
	refs, err := d.resolveEventSources(ctx, user, record)
	if err != nil || len(refs) != 1 || refs[0].Ref != first.Memories[0].Ref || refs[0].Version != 1 {
		t.Fatalf("exact source resolution: %+v %v", refs, err)
	}
	for _, source := range []memory.SourceRef{{ID: "event", Role: "user"}, {ID: "event-1", Role: "assistant"}, {ID: "missing", Role: "user"}} {
		if _, err := d.resolveEventSources(ctx, user, memory.Memory{Sources: []memory.SourceRef{source}}); !errors.Is(err, memory.ErrNotFound) {
			t.Fatalf("inexact source accepted: %+v %v", source, err)
		}
	}
	if _, err := engine.Remember(ctx, input); err != nil {
		t.Fatal(err)
	}
	if _, err := d.resolveEventSources(ctx, user, record); !errors.Is(err, memory.ErrInvalid) {
		t.Fatalf("ambiguous source accepted: %v", err)
	}
}

func TestJointContextRetainsValidItemsWhenFactEvidenceIsMissing(t *testing.T) {
	ctx := context.Background()
	d := newTestDemo(t, testConfig())
	user := ownerScope("user", "alice")
	input := request(user, "Alice prefers Go.", "unavailable-original")
	facts, err := testEngine(t, d, "semantic").Remember(ctx, input)
	if err != nil {
		t.Fatal(err)
	}
	original := request(user, "A separate Go event remains usable.", "available-original")
	raw, err := testEngine(t, d, "episodic").Remember(ctx, original)
	if err != nil {
		t.Fatal(err)
	}
	reader, err := d.jointContextReader(user, ownerScope("session", "one"), ownerScope("agent", "one"), false)
	if err != nil {
		t.Fatal(err)
	}
	result, err := reader.ReadContext(ctx, read.ContextRequest{Query: memory.Query{Scope: user, Text: "Go", Limit: 10}, MaxTokens: 10000})
	if !errors.Is(err, memory.ErrNotFound) {
		t.Fatalf("missing evidence hidden: %v", err)
	}
	found := false
	for _, item := range result.Bundle.Items {
		if item.Snapshot.Ref == facts.Memories[0].Ref {
			t.Fatal("unsupported fact included despite strict evidence policy")
		}
		found = found || item.Snapshot.Ref == raw.Memories[0].Ref
	}
	if !found {
		t.Fatal("unrelated valid original discarded on evidence error")
	}
}

func TestJointContextWorkingCapLeavesRoomForFactAndEvidence(t *testing.T) {
	ctx := context.Background()
	c := testConfig()
	c.WorkingBudget = 10000
	// These are deterministic test units, not a production tokenizer estimate.
	c.Counter = pack.TokenCounterFunc(func(_ context.Context, text string) (int, error) { return len(text), nil })
	c.Extractor = extract.ExtractorFunc(func(_ context.Context, req extract.Request) (extract.Result, error) {
		return extract.Result{Drafts: []memory.Draft{{Kind: memory.KindPreference, Content: "Alice prefers Go.", Sources: req.Messages[0].Sources}}}, nil
	})
	d := newTestDemo(t, c)
	user := ownerScope("user", "alice")
	session := ownerScope("session", "alice", "assistant", "one")
	input := request(user, "Alice uses Go for backend work.", "original")
	if _, err := testEngine(t, d, "episodic").Remember(ctx, input); err != nil {
		t.Fatal(err)
	}
	fact, err := testEngine(t, d, "semantic").Remember(ctx, input)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := testEngine(t, d, "working").Remember(ctx, memory.RememberRequest{Scope: session, Content: strings.Repeat("long recent discussion ", 60)}); err != nil {
		t.Fatal(err)
	}
	reader, err := d.jointContextReader(user, session, ownerScope("agent", "assistant"), false)
	if err != nil {
		t.Fatal(err)
	}
	result, err := reader.ReadContext(ctx, read.ContextRequest{Query: memory.Query{Scope: user, Text: "Go backend", Limit: 10}, MaxTokens: 10000})
	if err != nil {
		t.Fatal(err)
	}
	foundFact, foundEvidence := false, false
	for _, item := range result.Bundle.Items {
		if item.Snapshot.Ref.Partition.Layer == "working" {
			t.Fatal("working item exceeded its 512-unit section cap")
		}
		foundFact = foundFact || item.Snapshot.Ref == fact.Memories[0].Ref
		foundEvidence = foundEvidence || item.Metadata != nil && item.Metadata.Section == "evidence"
	}
	if !foundFact || !foundEvidence {
		t.Fatalf("working cap starved fact/evidence: %+v", result.Bundle)
	}
}

func TestWorkingRecallSelectsNewestMessagesInChronologicalOrder(t *testing.T) {
	ctx := context.Background()
	c := testConfig()
	c.WorkingBudget = 1000
	d := newTestDemo(t, c)
	scope := ownerScope("session", "recent")
	engine := testEngine(t, d, "working")
	for _, text := range []string{"first message", "second message", "third message"} {
		if _, err := engine.Remember(ctx, memory.RememberRequest{Scope: scope, Content: text}); err != nil {
			t.Fatal(err)
		}
	}
	result, err := engine.Recall(ctx, memory.Query{Scope: scope, Limit: 2})
	if err != nil || len(result.Candidates) != 2 || result.Candidates[0].Memory.Content != "second message" || result.Candidates[1].Memory.Content != "third message" {
		t.Fatalf("not the latest messages in order: %+v %v", result, err)
	}
}
