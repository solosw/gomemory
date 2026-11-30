package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func fixture(t *testing.T) config {
	t.Helper()
	dir := t.TempDir()
	c := config{Corpus: filepath.Join(dir, "corpus.jsonl"), Questions: filepath.Join(dir, "questions.jsonl"), Output: filepath.Join(dir, "answers.jsonl"), Conversations: 1, MaxQuestions: 1, TopK: 2, ContextChars: 15, Timeout: time.Second, Offline: true}
	corpus := []turn{{ConversationID: "c1", SessionID: "session_1", TurnID: "D1:1", Timestamp: "2023-01-01", Speaker: "A", Content: "A says hello"}, {ConversationID: "c1", SessionID: "session_2", TurnID: "D2:1", Timestamp: "2023-01-02", Speaker: "B", Content: "B likes Go"}, {ConversationID: "c2", SessionID: "session_1", TurnID: "D1:1", Timestamp: "2023-01-01", Speaker: "C", Content: "private second conversation"}}
	f, err := os.Create(c.Corpus)
	if err != nil {
		t.Fatal(err)
	}
	for _, row := range corpus {
		if err := json.NewEncoder(f).Encode(row); err != nil {
			t.Fatal(err)
		}
	}
	f.Close()
	q := map[string]any{"conversation_id": "c1", "question_id": "q1", "question": "What does B like?", "answer": "GOLD_SECRET_NEVER_SEND", "category": 4, "evidence": []string{"EVIDENCE_SECRET_NEVER_SEND"}}
	data, err := json.Marshal(q)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(c.Questions, append(data, '\n'), 0644); err != nil {
		t.Fatal(err)
	}
	return c
}

func TestOfflineReplayNeverCreatesHypotheses(t *testing.T) {
	c := fixture(t)
	if err := run(context.Background(), c); err != nil {
		t.Fatal(err)
	}
	out, err := os.ReadFile(c.Output)
	if err != nil {
		t.Fatal(err)
	}
	if len(out) != 0 {
		t.Fatalf("offline mode produced predictions: %s", out)
	}
	data, err := os.ReadFile(c.Output + ".report.json")
	if err != nil {
		t.Fatal(err)
	}
	var r report
	if err := json.Unmarshal(data, &r); err != nil {
		t.Fatal(err)
	}
	if r.Status != "completed" || r.Mode != "offline-structural-smoke" || r.Retrieval != "substring" || r.WritesConfirmed != 2 || r.Answered != 0 || len(r.Queries) != 1 {
		t.Fatalf("bad report: %+v", r)
	}
	if err := run(context.Background(), c); err == nil {
		t.Fatal("overwrote existing output")
	}
}

func TestLiveRequestsExcludeEvaluationLabels(t *testing.T) {
	c := fixture(t)
	c.Offline = false
	c.ChatModel = "chat"
	c.EmbeddingModel = "embed"
	c.SpaceID = "embed-digest:no-prefix"
	c.Dimensions = 2
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Path == "/api/tags" {
			fmt.Fprint(w, `{"models":[{"name":"chat:latest","digest":"chat-sha"},{"name":"embed:latest","digest":"embed-sha"}]}`)
			return
		}
		var payload map[string]any
		if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
			t.Error(err)
			http.Error(w, "invalid", 400)
			return
		}
		data, _ := json.Marshal(payload)
		for _, secret := range []string{"GOLD_SECRET_NEVER_SEND", "EVIDENCE_SECRET_NEVER_SEND", "private second conversation"} {
			if strings.Contains(string(data), secret) {
				t.Errorf("leaked evaluation/private content: %s", data)
			}
		}
		switch r.URL.Path {
		case "/api/embed":
			fmt.Fprint(w, `{"embeddings":[[1,0]]}`)
		case "/api/chat":
			messages := payload["messages"].([]any)
			if messages[0].(map[string]any)["content"] != answerSystem {
				t.Error("unexpected answer prompt")
			}
			fmt.Fprint(w, `{"message":{"role":"assistant","content":"Go"},"done":true,"done_reason":"stop"}`)
		default:
			http.Error(w, "unexpected", 404)
		}
	}))
	defer server.Close()
	c.Host = server.URL
	if err := run(context.Background(), c); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(c.Output)
	if err != nil {
		t.Fatal(err)
	}
	if string(data) != "{\"question_id\":\"q1\",\"hypothesis\":\"Go\"}\n" {
		t.Fatalf("bad predictions: %s", data)
	}
}

func TestCorpusRejectsLabelsAndNonChronologicalSessions(t *testing.T) {
	for _, tc := range []struct{ name, body string }{
		{"labels", `{"conversation_id":"c1","session_id":"session_1","turn_id":"D1:1","timestamp":"date","speaker":"A","content":"hi","answer":"leak"}`},
		{"bad-session", `{"conversation_id":"c1","session_id":"session_1oops","turn_id":"D1:1","timestamp":"date","speaker":"A","content":"hi"}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := fixture(t)
			if err := os.WriteFile(c.Corpus, []byte(tc.body+"\n"), 0644); err != nil {
				t.Fatal(err)
			}
			if _, _, _, _, _, err := load(c); err == nil {
				t.Fatal("accepted invalid corpus")
			}
		})
	}
	c := fixture(t)
	data, err := os.ReadFile(c.Corpus)
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(string(data)), "\n")
	lines[0], lines[1] = lines[1], lines[0]
	if err := os.WriteFile(c.Corpus, []byte(strings.Join(lines, "\n")+"\n"), 0644); err != nil {
		t.Fatal(err)
	}
	if _, _, _, _, _, err := load(c); err == nil {
		t.Fatal("accepted reversed session ordering")
	}
}

func TestUnicodeContextBudget(t *testing.T) {
	messages, count := answerMessages("question", []string{"记忆🙂abc"}, 6)
	if count != 6 || messages[1].Content != "Memories:\n[1] 记忆\nQuestion: question" {
		t.Fatalf("wrong budget: %d %q", count, messages[1].Content)
	}
}

func TestFailedWriteReportsPartialState(t *testing.T) {
	c := fixture(t)
	c.Offline = false
	c.ChatModel = "chat"
	c.EmbeddingModel = "embed"
	c.SpaceID = "embed-digest:no-prefix"
	c.Dimensions = 2
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/tags" {
			fmt.Fprint(w, `{"models":[{"name":"chat:latest","digest":"chat-sha"},{"name":"embed:latest","digest":"embed-sha"}]}`)
			return
		}
		http.Error(w, "model unavailable", http.StatusServiceUnavailable)
	}))
	defer server.Close()
	c.Host = server.URL
	if err := run(context.Background(), c); err == nil {
		t.Fatal("unexpected success")
	}
	data, err := os.ReadFile(c.Output + ".report.json")
	if err != nil {
		t.Fatal(err)
	}
	var r report
	if err := json.Unmarshal(data, &r); err != nil {
		t.Fatal(err)
	}
	if r.Status != "failed" || r.WritesAttempted != 1 || r.WritesConfirmed != 0 || r.MemoriesConfirmed != 1 || r.Error == "" {
		t.Fatalf("partial commit hidden: %+v", r)
	}
}
