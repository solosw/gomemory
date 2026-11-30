package main

import (
	"fmt"
	memory "gomemory"
	"gomemory/graph"
	"gomemory/store"
)

// Corpus ordering supplies adjacency; IDs, timestamps and speaker names are not
// interpreted as entity identity. Missing session IDs never create adjacency.
func conversationLinks(turns []turn, records []memory.Memory, id string) ([]graph.Link, error) {
	refs := map[string]memory.MemoryRef{}
	for _, m := range records {
		if m.Ref.Partition.Scope != scope(id) {
			continue
		}
		for _, s := range m.Sources {
			if s.ID != "" {
				if _, ok := refs[s.ID]; ok {
					return nil, fmt.Errorf("duplicate turn source %s", s.ID)
				}
				refs[s.ID] = m.Ref
			}
		}
	}
	links := []graph.Link{}
	var previous *turn
	for i := range turns {
		t := &turns[i]
		if t.ConversationID != id {
			continue
		}
		ref, ok := refs[t.TurnID]
		if !ok {
			return nil, fmt.Errorf("missing turn source %s", t.TurnID)
		}
		if previous != nil && t.SessionID != "" && t.SessionID == previous.SessionID {
			links = append(links, graph.Link{From: refs[previous.TurnID], To: ref, Relation: store.RelationAdjacent, Basis: "consecutive corpus turns in session " + t.SessionID})
		}
		previous = t
	}
	return links, nil
}
