package main

import (
	memory "gomemory"
	"testing"
)

func TestConversationLinksRequireExplicitSessionAndSameConversation(t *testing.T) {
	turns := []turn{{ConversationID: "c1", SessionID: "s1", TurnID: "1"}, {ConversationID: "c1", SessionID: "s1", TurnID: "2"}, {ConversationID: "c1", SessionID: "s2", TurnID: "3"}, {ConversationID: "c1", TurnID: "4"}, {ConversationID: "c1", TurnID: "5"}, {ConversationID: "c2", SessionID: "s1", TurnID: "6"}}
	records := []memory.Memory{}
	for _, turn := range turns {
		records = append(records, memory.Memory{Ref: memory.MemoryRef{Partition: memory.Partition{Scope: scope(turn.ConversationID), Layer: "locomo"}, ID: turn.TurnID}, Sources: []memory.SourceRef{{ID: turn.TurnID}}})
	}
	links, err := conversationLinks(turns, records, "c1")
	if err != nil || len(links) != 1 || links[0].From.ID != "1" || links[0].To.ID != "2" {
		t.Fatalf("unexpected adjacency %+v %v", links, err)
	}
	if _, err := conversationLinks(turns, records[1:], "c1"); err == nil {
		t.Fatal("missing source accepted")
	}
}
