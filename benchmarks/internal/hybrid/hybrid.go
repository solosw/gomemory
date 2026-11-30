package hybrid

import (
	"fmt"
	memory "gomemory"
	"gomemory/rank"
	"gomemory/retrieve"
)

// New keeps the old helper API while delegating fusion and retrieval to the
// library. CandidateLimit remains a positive per-channel budget.
func New(vector, lexical memory.Retriever, candidateLimit int) (memory.Retriever, error) {
	if candidateLimit <= 0 {
		return nil, fmt.Errorf("%w: positive candidate limit required", memory.ErrInvalid)
	}
	fuser, err := rank.NewRRF(rank.RRFConfig{Constant: 60})
	if err != nil {
		return nil, err
	}
	return retrieve.NewHybrid(retrieve.HybridConfig{Vector: vector, Text: lexical, Fuser: fuser, CandidateLimit: candidateLimit, FusionLimit: candidateLimit})
}
