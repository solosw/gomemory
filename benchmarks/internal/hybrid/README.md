# Legacy benchmark wrappers

The ranking algorithms now live in the library:

- `retrieve.NewBM25` implements `memory.Retriever` and `store.TextSearcher`; its default analyzer filters English stopwords and applies Porter stemming.
- `rank.NewRRF` implements the existing `rank.Fuser`.
- `retrieve.NewHybrid` accepts those independent capabilities and an optional existing `rank.Reranker`, retaining separate candidate and final output budgets.

The LoCoMo runner imports these library implementations directly. This internal package retains only thin compatibility wrappers for historical benchmark callers and tests; no BM25 or RRF algorithm is duplicated here. The old `NewBM25(records)` explicitly disables stemming and keeps stopwords to preserve its historical behavior. Its original `Corpus` interface is retained for source compatibility; no new interface is introduced. New code should use the library APIs.

Run the compatibility tests from the module root:

```sh
go test ./benchmarks/internal/hybrid
```
