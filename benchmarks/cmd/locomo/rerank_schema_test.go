package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestRelevanceScorerPinsBatchShape(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var p struct {
			Format map[string]any `json:"format"`
		}
		if e := json.NewDecoder(r.Body).Decode(&p); e != nil {
			t.Error(e)
		}
		a := p.Format["properties"].(map[string]any)["scores"].(map[string]any)
		index := a["items"].(map[string]any)["properties"].(map[string]any)["index"].(map[string]any)
		if a["minItems"] != float64(2) || a["maxItems"] != float64(2) || index["maximum"] != float64(1) {
			t.Errorf("wrong batch constraints %v", p.Format)
		}
		json.NewEncoder(w).Encode(map[string]any{"message": map[string]string{"role": "assistant", "content": `{"scores":[{"index":0,"score":8},{"index":1,"score":0}]}`}, "done": true})
	}))
	defer server.Close()
	c := config{Host: server.URL, ChatModel: "chat", EmbeddingModel: "embed", SpaceID: "test", Dimensions: 2}
	scorer, e := promptScorer(c, server.Client())
	if e != nil {
		t.Fatal(e)
	}
	if _, e := scorer(context.Background(), "Input:\n"+`{"query":"test","documents":[{"index":0,"content":"a"},{"index":1,"content":"b"}]}`); e != nil {
		t.Fatal(e)
	}
	for _, s := range []string{"", "Input:\nnull", "Input:\n{}", "Input:\n" + `{"documents":[]}`} {
		if _, e := relevanceSchemaFor(s); e == nil {
			t.Fatal(fmt.Sprintf("invalid prompt accepted %q", s))
		}
	}
}
