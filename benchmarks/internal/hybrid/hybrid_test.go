package hybrid

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"reflect"
	"testing"
	"time"

	memory "gomemory"
	"gomemory/adapters/inmemory"
	"gomemory/retrieve"
)

type retrieverFunc func(context.Context, memory.RetrieveRequest) ([]memory.Candidate, error)

func (f retrieverFunc) Retrieve(ctx context.Context, req memory.RetrieveRequest) ([]memory.Candidate, error) {
	return f(ctx, req)
}

func candidate(id string, score float64) memory.Candidate {
	return memory.Candidate{Memory: record(id, id, id), RawScore: score}
}

func request(limit int) memory.RetrieveRequest {
	return memory.RetrieveRequest{Query: memory.Query{Scope: partition().Scope, Text: "apple", Limit: limit}, Layer: partition().Layer}
}

func fusion(t *testing.T, vector, lexical retrieverFunc, candidates int) memory.Retriever {
	t.Helper()
	h, err := New(vector, lexical, candidates)
	if err != nil {
		t.Fatal(err)
	}
	return h
}

func TestRRFDuplicatesPromotedAndLimitOnlyAfterFusion(t *testing.T) {
	a, b, x := candidate("a", 1e200), candidate("b", -1e200), candidate("x", 0.001)
	x.Memory.Attributes = map[string]json.RawMessage{"n": json.RawMessage("1")}
	vectorInput := []memory.Candidate{a, a, x}
	lexicalInput := []memory.Candidate{b, x}
	calls := 0
	path := func(values []memory.Candidate) retrieverFunc {
		return func(_ context.Context, req memory.RetrieveRequest) ([]memory.Candidate, error) {
			calls++
			if req.Scope != partition().Scope || req.Layer != partition().Layer || req.Text != "apple" || req.Limit != 3 {
				t.Fatalf("channel query changed: %+v", req)
			}
			return values, nil
		}
	}
	h := fusion(t, path(vectorInput), path(lexicalInput), 3)
	results, err := h.Retrieve(context.Background(), request(1))
	if err != nil || calls != 2 || len(results) != 1 || results[0].Memory.Ref.ID != "x" || results[0].Channel != "hybrid-rrf" || math.Abs(results[0].RawScore-2.0/62) > 1e-15 {
		t.Fatalf("limit/dedup/RRF formula wrong: %+v %v calls=%d", results, err, calls)
	}
	results[0].Memory.Attributes["n"][0] = '2'
	results[0].Memory.Sources[0].ID = "changed"
	if string(x.Memory.Attributes["n"]) != "1" || x.Memory.Sources[0].ID != "x" {
		t.Fatal("returned snapshot aliases channel data")
	}
	// Raw scores change by huge magnitudes and signs without changing RRF.
	vectorInput[0].RawScore, vectorInput[1].RawScore, vectorInput[2].RawScore = -1e300, -1e300, 1e300
	lexicalInput[0].RawScore, lexicalInput[1].RawScore = 1e300, -1e300
	second, err := h.Retrieve(context.Background(), request(1))
	if err != nil || len(second) != 1 || second[0].Memory.Ref.ID != "x" || second[0].RawScore != 2.0/62 {
		t.Fatalf("raw scores affected rank fusion: %+v %v", second, err)
	}
}

func TestRRFStableTiesErrorsAndExactScope(t *testing.T) {
	causeV, causeL := errors.New("vector unavailable in part"), errors.New("lexical unavailable in part")
	a, b := candidate("z-random", 1), candidate("a-random", 100)
	a.Memory.Sources[0].ID, b.Memory.Sources[0].ID = "A", "B"
	foreign := candidate("foreign", 500)
	foreign.Memory.Ref.Partition.Scope.OwnerID = "other"
	layer := candidate("layer", 500)
	layer.Memory.Ref.Partition.Layer = "other"
	h := fusion(t, func(context.Context, memory.RetrieveRequest) ([]memory.Candidate, error) {
		return []memory.Candidate{foreign, a}, causeV
	}, func(context.Context, memory.RetrieveRequest) ([]memory.Candidate, error) {
		return []memory.Candidate{layer, b}, causeL
	}, 10)
	result, err := h.Retrieve(context.Background(), request(2))
	if len(result) != 2 || result[0].Memory.Ref != a.Memory.Ref || result[1].Memory.Ref != b.Memory.Ref || !errors.Is(err, memory.ErrInvalid) || !errors.Is(err, causeV) || !errors.Is(err, causeL) {
		t.Fatalf("scope/tie/error behavior wrong: %+v %v", result, err)
	}
	if result[0].RawScore != 1.0/61 || result[1].RawScore != 1.0/61 {
		t.Fatalf("invalid foreign rows affected ranks: %+v", result)
	}
}

func TestRRFRejectsConflictingVersionsAndContentInsteadOfMerging(t *testing.T) {
	for _, mutate := range []func(*memory.Memory){
		func(m *memory.Memory) { m.Version++ },
		func(m *memory.Memory) { m.Content = "different body at same version" },
	} {
		x, y := candidate("x", 1), candidate("y", 1)
		conflicting := x
		conflicting.Memory = x.Memory.Clone()
		mutate(&conflicting.Memory)
		h := fusion(t, func(context.Context, memory.RetrieveRequest) ([]memory.Candidate, error) {
			return []memory.Candidate{x, y}, nil
		}, func(context.Context, memory.RetrieveRequest) ([]memory.Candidate, error) {
			return []memory.Candidate{conflicting, x}, nil
		}, 10)
		result, err := h.Retrieve(context.Background(), request(2))
		if !errors.Is(err, memory.ErrInvalid) || len(result) != 1 || result[0].Memory.Ref.ID != "y" {
			t.Fatalf("conflicting snapshot silently fused: %+v %v", result, err)
		}
	}
}

func TestRRFVisibilityAndFiniteScores(t *testing.T) {
	good := candidate("good", 1)
	expired, inactive, invalidVersion, notFinite := candidate("expired", 1), candidate("inactive", 1), candidate("zero", 1), candidate("nan", math.NaN())
	past := time.Now().Add(-time.Hour)
	expired.Memory.ExpiresAt = &past
	inactive.Memory.Status = memory.StatusSuperseded
	invalidVersion.Memory.Version = 0
	h := fusion(t, func(context.Context, memory.RetrieveRequest) ([]memory.Candidate, error) {
		return []memory.Candidate{expired, inactive, invalidVersion, notFinite, good}, nil
	}, func(context.Context, memory.RetrieveRequest) ([]memory.Candidate, error) { return nil, nil }, 10)
	result, err := h.Retrieve(context.Background(), request(2))
	if !errors.Is(err, memory.ErrInvalid) || len(result) != 1 || !reflect.DeepEqual(result[0].Memory, good.Memory) {
		t.Fatalf("invalid candidate escaped filtering: %+v %v", result, err)
	}
}

func TestBM25TextAdapterAndFusionUseIndependentAPIs(t *testing.T) {
	ctx := context.Background()
	records := inmemory.New()
	alpha := record("alpha", "D1:1", "apple pear")
	beta := record("beta", "D1:2", "apple apple")
	for _, document := range []memory.Memory{alpha, beta} {
		if _, err := records.Create(ctx, document); err != nil {
			t.Fatal(err)
		}
	}
	index, err := NewBM25(records)
	if err != nil {
		t.Fatal(err)
	}
	lexical, err := retrieve.NewText(retrieve.TextConfig{Index: index, Reader: records})
	if err != nil {
		t.Fatal(err)
	}
	vector := retrieverFunc(func(context.Context, memory.RetrieveRequest) ([]memory.Candidate, error) {
		return []memory.Candidate{{Memory: alpha.Clone(), Channel: "vector", RawScore: 0.9}}, nil
	})
	h, err := New(vector, lexical, 10)
	if err != nil {
		t.Fatal(err)
	}
	result, err := h.Retrieve(ctx, request(2))
	if err != nil || len(result) != 2 || result[0].Memory.Ref != alpha.Ref || result[1].Memory.Ref != beta.Ref || math.Abs(result[0].RawScore-(1.0/61+1.0/62)) > 1e-15 {
		t.Fatalf("independent BM25/Text/RRF composition failed: %+v %v", result, err)
	}
}

func TestRRFValidationDefaultsAndCancellation(t *testing.T) {
	empty := retrieverFunc(func(context.Context, memory.RetrieveRequest) ([]memory.Candidate, error) { return nil, nil })
	for _, tc := range []struct {
		vector, lexical memory.Retriever
		limit           int
	}{
		{nil, empty, 1}, {empty, nil, 1}, {empty, empty, 0}, {empty, empty, -1},
	} {
		if _, err := New(tc.vector, tc.lexical, tc.limit); !errors.Is(err, memory.ErrInvalid) {
			t.Fatalf("invalid config accepted: %v", err)
		}
	}
	calls := 0
	h := fusion(t, func(_ context.Context, req memory.RetrieveRequest) ([]memory.Candidate, error) {
		calls++
		if req.Limit != memory.DefaultRecallLimit {
			t.Fatalf("wrong effective limit: %d", req.Limit)
		}
		return nil, nil
	}, empty, 1)
	if _, err := h.Retrieve(context.Background(), request(0)); err != nil {
		t.Fatal(err)
	}
	for _, mutate := range []func(*memory.RetrieveRequest){
		func(r *memory.RetrieveRequest) { r.Limit = -1 }, func(r *memory.RetrieveRequest) { r.Text = " " },
		func(r *memory.RetrieveRequest) { r.Scope.Tenant = "" }, func(r *memory.RetrieveRequest) { r.Layer = "" },
	} {
		req := request(1)
		mutate(&req)
		if _, err := h.Retrieve(context.Background(), req); !errors.Is(err, memory.ErrInvalid) {
			t.Fatalf("invalid request accepted: %v", err)
		}
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := h.Retrieve(ctx, request(1)); !errors.Is(err, context.Canceled) || calls != 1 {
		t.Fatalf("pre-cancel reached channel: %v calls=%d", err, calls)
	}
	ctx, cancel = context.WithCancel(context.Background())
	cause := errors.New("vector partial")
	h = fusion(t, func(context.Context, memory.RetrieveRequest) ([]memory.Candidate, error) {
		cancel()
		return []memory.Candidate{candidate("a", 1)}, cause
	}, func(context.Context, memory.RetrieveRequest) ([]memory.Candidate, error) {
		t.Fatal("cancelled parent still called next channel")
		return nil, nil
	}, 10)
	result, err := h.Retrieve(ctx, request(1))
	if len(result) != 1 || !errors.Is(err, context.Canceled) || !errors.Is(err, cause) {
		t.Fatalf("partial candidates/cancellation lost: %+v %v", result, err)
	}
}
