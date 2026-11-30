// Package capabilities demonstrates provider injection. It compiles without any
// database/model dependencies; the host supplies every capability at runtime.
package capabilities

import (
	"context"
	"fmt"

	memory "gomemory"
	"gomemory/consolidate"
	"gomemory/embedding"
	"gomemory/extract"
	"gomemory/pack"
	"gomemory/rank"
	"gomemory/read"
	"gomemory/resolve"
	"gomemory/retrieve"
	"gomemory/store"
	"gomemory/write"
)

type SemanticDependencies struct {
	Embedder     embedding.Embedder
	Space        embedding.Space
	Extractor    extract.Extractor
	Resolver     resolve.Resolver
	Records      store.Reader
	Committer    store.Committer
	VectorReader store.VectorSearcher
	VectorWriter store.VectorWriter
	OperationID  write.OperationIDFunc
	Context      write.ContextLoader
}

// SemanticLayer uses document and query encoding from the same injected space.
// The resulting layer plugs into existing memory.Config and read/write plans.
func SemanticLayer(name string, d SemanticDependencies) (memory.LayerSpec, error) {
	preparer, err := write.Extracting(d.Extractor, "Extract reusable facts and preserve supplied sources.")
	if err != nil {
		return memory.LayerSpec{}, err
	}
	indexer, err := write.NewVectorIndexer(write.VectorIndexConfig{Embedder: d.Embedder, Space: d.Space, Writer: d.VectorWriter})
	if err != nil {
		return memory.LayerSpec{}, err
	}
	processor, err := write.NewProcessor(write.ProcessingConfig{
		Loader: d.Context, Preparer: preparer, Resolver: d.Resolver, Committer: d.Committer, Indexer: indexer,
	})
	if err != nil {
		return memory.LayerSpec{}, err
	}
	writer, err := write.BindProcessor(processor, d.OperationID)
	if err != nil {
		return memory.LayerSpec{}, err
	}
	retriever, err := retrieve.NewSemantic(retrieve.SemanticConfig{
		Embedder: d.Embedder, Space: d.Space, Reader: d.Records, Index: d.VectorReader,
	})
	if err != nil {
		return memory.LayerSpec{}, err
	}
	return memory.LayerSpec{Name: name, Writer: writer, Retriever: retriever}, nil
}

// SummaryWriter uses a summary capability without requiring embeddings or a
// vector index. The host supplies version-aware context and change policies.
func SummaryWriter(model consolidate.Summarizer, loader write.ContextLoader, resolver resolve.Resolver, committer store.Committer, operationID write.OperationIDFunc) (memory.Writer, error) {
	preparer, err := write.Summarizing(model, 512, "Summarize only the supplied material and retain sources.")
	if err != nil {
		return nil, err
	}
	processor, err := write.NewProcessor(write.ProcessingConfig{Loader: loader, Preparer: preparer, Resolver: resolver, Committer: committer})
	if err != nil {
		return nil, err
	}
	return write.BindProcessor(processor, operationID)
}

// ContextReader shows explicit read-side composition. Each supplied capability
// is trusted to honor its contract; the host chooses partial-result and budget
// policies. This example stops on any stage error and never writes summaries back.
func ContextReader(source read.RecallSource, fuser rank.Fuser, reranker rank.Reranker, builder pack.Builder) (read.ContextReader, error) {
	if source == nil || fuser == nil || reranker == nil || builder == nil {
		return nil, fmt.Errorf("%w: context stages required", memory.ErrInvalid)
	}
	return read.ContextReaderFunc(func(ctx context.Context, req read.ContextRequest) (result read.ContextResult, err error) {
		if err := ctx.Err(); err != nil {
			return result, err
		}
		if err := req.Query.Validate(); err != nil {
			return result, err
		}
		if req.MaxTokens <= 0 {
			return result, fmt.Errorf("%w: positive context token budget required", memory.ErrInvalid)
		}
		query := req.Query
		if query.Limit == 0 {
			query.Limit = memory.DefaultRecallLimit
		}
		result.Recall, err = source.Recall(ctx, query)
		if err != nil {
			return result, err
		}
		channels := make([]rank.Channel, 0)
		positions := make(map[string]int)
		for _, candidate := range result.Recall.Candidates {
			name := candidate.Channel
			if name == "" {
				name = "default"
			}
			position, ok := positions[name]
			if !ok {
				position = len(channels)
				positions[name] = position
				channels = append(channels, rank.Channel{Name: name})
			}
			channels[position].Candidates = append(channels[position].Candidates, candidate)
		}
		fused, err := fuser.Fuse(ctx, rank.FusionRequest{Scope: query.Scope, Channels: channels, Limit: query.Limit})
		if err != nil {
			return result, err
		}
		candidates := make([]memory.Candidate, len(fused.Candidates))
		for i, ranked := range fused.Candidates {
			candidates[i] = ranked.Candidate
		}
		ranked, err := reranker.Rerank(ctx, rank.RerankRequest{Query: query, Candidates: candidates, Limit: query.Limit})
		if err != nil {
			return result, err
		}
		result.Ranked = ranked.Candidates
		result.Bundle, err = builder.Build(ctx, pack.Request{Query: query, Candidates: result.Ranked, MaxTokens: req.MaxTokens})
		return result, err
	}), nil
}
