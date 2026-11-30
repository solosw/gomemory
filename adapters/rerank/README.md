# Local cross-encoder and LLM reranking

Both implementations satisfy the existing `rank.Reranker` interface. They retain
input memory snapshots, versions, source attribution, and candidate metadata;
only result order and request-local relevance scores change. They validate the
complete request before contacting a model. Scope is exact, input references
must be unique and versioned, and candidates must be active and unexpired.
These checks do not re-read storage: indexed retrievers must already have
performed authoritative version checks. A later reuse needs fresh visibility
and version checks.

## Go cross-encoder adapter

~~~go
reranker, err := rerank.New(rerank.Config{
    BaseURL:    localRerankURL,
    Model:      "BAAI/bge-reranker-base",
    HTTPClient: myHTTPClient,
})
// Handle err, then inject reranker into retrieve.HybridConfig.Reranker,
// or call reranker.Rerank(ctx, rank.RerankRequest{...}) directly.
~~~

An empty BaseURL selects the local loopback service on port 8766. Construction
never connects, installs dependencies, or downloads weights. The HTTP client is
copied with a two-minute timeout if none was configured; redirects are refused.
Requests and responses have an 8 MiB body limit. HTTP failure text does not echo
server response bodies (which may contain documents). The library does not retry
or silently choose another model.

Protocol:

~~~json
{"model":"BAAI/bge-reranker-base","query":"Where did she camp?","documents":["She camped at the beach.","She likes pottery."],"top_n":2}
~~~

POST /rerank returns:

~~~json
{"results":[{"index":0,"score":7.5},{"index":1,"score":-3.0}]}
~~~

The Go adapter requests all input indices, validates exactly one finite numeric
score for every index, sorts best-first with stable input-order ties, and only
then applies RerankRequest.Limit. Scores may be negative model values and are not
calibrated probabilities. Extra fields, duplicate JSON keys/indices, missing or
null values, unknown casing, and fabricated text are rejected. The response
cannot replace authoritative document content. Context cancellation is retained,
including when the final response was scored successfully.

## Evidence chain scoring

The Go cross-encoder client also implements `rank.TextScorer`:

~~~go
scores, err := reranker.Score(ctx, question, renderedChains)
// Handle err; scores[i] corresponds to renderedChains[i].
~~~

`Client.Score` sends the same payload and strict result schema to `POST /score`,
then returns scores in input order. Each input is a derived presentation of a
complete evidence chain, including original node bodies and relation bases.
It does not construct, replace, or persist a `Memory`. The caller must validate
authoritative snapshots, exact scope, versions and visibility before rendering;
this text-only interface has no storage or memory identity arguments.

The service keeps the full query fixed and uses exact tokenizer token-ID windows
to cover every document token. Windows overlap by 64 tokens and never pass
through text decoding and retokenization. Each batch applies float32 logits and
`model.activation_fn`, matching the cross-encoder score space, then each document
receives the mean of all its window scores. The model window is still 512 tokens
by default; a long chain is covered by multiple windows rather than a truncated
prefix. This is a chain relevance score, not a proof that its associations imply
the answer.

A query that leaves at most 64 document tokens in the pair window is rejected
without truncating it. Requests exceeding 262144 input tokens or 2048 windows
are also rejected explicitly; no trailing windows are silently dropped. The
service checks for client disconnects between inference batches and stops the
remaining batches. The usual body/document limits and finite-score checks apply.

`retrieve.NewWalk` requires a `rank.TextScorer`. The current graph benchmark uses
this full-coverage endpoint; inspect its declared policy in
`health.evidence_scoring`. A server providing only `/rerank` must be upgraded
before using `Client.Score`; there is no silent fallback to truncated scoring or
to the LLM `rank.Reranker`, which does not supply this capability.

## Optional Python service

Use a separate environment with a compatible Python, torch, and
sentence-transformers installation. Installing dependencies and downloading a
pinned model revision are explicit operator steps, not performed by this script.
For a model already cached locally:

~~~sh
python adapters/rerank/serve.py \
  --model BAAI/bge-reranker-base \
  --revision "$RERANK_REVISION" \
  --cache-dir "$RERANK_CACHE" \
  --device cpu --max-length 512 --batch-size 16 --port 8766
~~~

The script loads CrossEncoder once with local_files_only=True and
trust_remote_code=False. It accepts only loopback listen addresses. `/rerank`
runs batched query-document pairs through CrossEncoder.predict; `/score` runs
the same model and activation over complete token windows. Query and document
text are not logged. It limits request body size and document count, and reports
generic prediction failures without input text. It has no upload, remote
model-loading, or credentials endpoint. Adding chain scoring does not download
a new model.

GET /health reports configured model, resolved revision when available, device,
max_length, batch_size, local_files_only, and the original `/rerank` pair
truncation policy. Its `evidence_scoring` object separately declares `/score`,
full token coverage, window method, mean aggregation, stride, activation,
query rejection policy and input/window limits. Pin a model revision for
reproducible evaluation. `/rerank` retains its existing behavior: tokenizer
truncation applies to the combined query-document pair, with a default maximum
of 512 tokens. `max_length` is distinct from output Top K.

Supported environment defaults: RERANK_MODEL, RERANK_REVISION, RERANK_CACHE,
RERANK_DEVICE, RERANK_MAX_LENGTH. Command-line options override them. The default
model is BAAI/bge-reranker-base; default max_length is 512 and device is cpu.

## Explicit LLM alternative

~~~go
reranker, err := rank.NewLLM(rank.LLMConfig{
    BatchSize: 8,
    Score: func(ctx context.Context, prompt string) (string, error) {
        return myModelCall(ctx, prompt)
    },
})
~~~

Score receives relevance-only instructions and JSON query-document pairs. It
must return only the following schema, with each *local batch index* exactly once:

~~~json
{"scores":[{"index":0,"score":8.0},{"index":1,"score":1.0}]}
~~~

Use the provider's structured-output mode for the scorer callback, for example the concrete `ollama.Client.ChatJSON` method, then retain the Reranker's strict validation. A prompt example alone does not guarantee a complete batch. The benchmark also constrains the schema array length to the requested batch size.

The fixed rubric ranges from 0 to 10. BatchSize zero selects eight. Every batch
uses the same rubric, but scores remain model judgments and may exhibit batch
calibration differences. No answer generation or instruction-role assignment is
performed. Candidate bodies and provenance are not accepted from model output.
A malformed batch is rejected atomically. Successful earlier batches remain
available with the original error on later failure/cancellation, explicitly as
partial results; they are not a claim that all candidates were compared.

The host chooses cross-encoder or LLM before an experiment and records that choice.
No fallback interface, implicit retries, or automatic fallback is introduced.

## Focused verification

~~~sh
go test ./rank ./adapters/rerank
go test -race ./rank ./adapters/rerank
go vet ./rank ./adapters/rerank
python3 -B -m unittest discover -s adapters/rerank -p 'test_serve.py'
~~~

The Python protocol tests use a fake predictor and stdlib only. Passing them
does not establish model installation or real-model relevance quality.
