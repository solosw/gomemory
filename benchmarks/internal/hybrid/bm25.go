// Package hybrid retains legacy benchmark helpers as thin library adapters.
// New benchmark runs use retrieve.NewBM25 and rank.NewRRF directly.
package hybrid

import (
	"context"
	"fmt"
	memory "gomemory"
	"gomemory/retrieve"
	"gomemory/store"
	"unicode"
)

// Corpus is the original benchmark contract, retained for source compatibility.
type Corpus interface {
	List(context.Context, memory.Partition) ([]memory.Memory, error)
}

type corpusRepository struct{ Corpus }

func (c corpusRepository) Create(context.Context, memory.Memory) (memory.Memory, error) {
	return memory.Memory{}, fmt.Errorf("%w: read-only benchmark corpus", memory.ErrCapability)
}
func (c corpusRepository) Get(ctx context.Context, ref memory.MemoryRef) (memory.Memory, error) {
	records, err := c.List(ctx, ref.Partition)
	if err != nil {
		return memory.Memory{}, err
	}
	for _, record := range records {
		if record.Ref == ref {
			return record.Clone(), nil
		}
	}
	return memory.Memory{}, memory.ErrNotFound
}

type BM25 struct{ *retrieve.BM25 }

func (b *BM25) SearchText(ctx context.Context, q store.TextQuery) ([]store.Hit, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	hasTerm := false
	for _, r := range q.Text {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			hasTerm = true
			break
		}
	}
	if !hasTerm {
		return nil, fmt.Errorf("%w: tokenizable query required", memory.ErrInvalid)
	}
	return b.BM25.SearchText(ctx, q)
}

// NewBM25 preserves the historical unstemmed/no-stopword benchmark configuration.
// New runs should use retrieve.NewBM25, whose default analyzer filters stopwords
// and applies English Porter stemming. No ranking algorithm remains here.
func NewBM25(records Corpus) (*BM25, error) {
	if records == nil {
		return nil, fmt.Errorf("%w: BM25 corpus required", memory.ErrInvalid)
	}
	implementation, err := retrieve.NewBM25(retrieve.BM25Config{Repository: corpusRepository{records}, DisableStemming: true, KeepStopWords: true})
	if err != nil {
		return nil, err
	}
	return &BM25{implementation}, nil
}
