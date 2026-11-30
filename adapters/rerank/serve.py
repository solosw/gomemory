#!/usr/bin/env python3
"""Optional loopback cross-encoder service. Install/cache the model explicitly.

Startup is offline by default; this program never enables remote model code.
Only the main startup path imports sentence_transformers, so validation helpers
can be exercised without that optional dependency.
"""
import argparse
import ipaddress
import json
import math
import os
import select
import socket
from http.server import BaseHTTPRequestHandler, HTTPServer

MAX_BODY = 8 << 20
MAX_DOCUMENTS = 1024
SCORE_STRIDE = 64
MAX_SCORE_WINDOWS = 2048
MAX_SCORE_TOKENS = 262144


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result


def validate_payload(data, model_name):
    if not isinstance(data, dict) or set(data) - {"model", "query", "documents", "top_n"}:
        raise ValueError("invalid request fields")
    if data.get("model") != model_name:
        raise ValueError("model mismatch")
    query, documents = data.get("query"), data.get("documents")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query required")
    if not isinstance(documents, list) or not 1 <= len(documents) <= MAX_DOCUMENTS:
        raise ValueError("documents required")
    if any(not isinstance(doc, str) or not doc.strip() for doc in documents):
        raise ValueError("nonempty document text required")
    top_n = data.get("top_n", len(documents))
    if type(top_n) is not int or not 1 <= top_n <= len(documents):
        raise ValueError("invalid top_n")
    return query, documents, top_n


class ScoreBudgetError(ValueError):
    """Explicitly reject a scoring request that cannot be covered in full."""


class ClientDisconnected(ConnectionError):
    pass


def score_windows(tokenizer, query, documents, max_length, stride=SCORE_STRIDE):
    """Build exact token-ID pairs: no text decode, retokenization or truncation."""
    query_ids = tokenizer(query, add_special_tokens=False, truncation=False,
                          return_attention_mask=False, return_token_type_ids=False)["input_ids"]
    capacity = max_length - tokenizer.num_special_tokens_to_add(pair=True) - len(query_ids)
    if capacity <= stride:
        raise ScoreBudgetError("query leaves no full document window")
    token_count = len(query_ids)
    if token_count > MAX_SCORE_TOKENS:
        raise ScoreBudgetError("scoring input token limit exceeded")
    windows, owners = [], []
    for owner, document in enumerate(documents):
        document_ids = tokenizer(document, add_special_tokens=False, truncation=False,
                                 return_attention_mask=False, return_token_type_ids=False)["input_ids"]
        token_count += len(document_ids)
        if token_count > MAX_SCORE_TOKENS:
            raise ScoreBudgetError("scoring input token limit exceeded")
        step = capacity - stride
        expected = 1 + max(0, len(document_ids) - capacity + step - 1) // step
        if len(windows) + expected > MAX_SCORE_WINDOWS:
            raise ScoreBudgetError("scoring window limit exceeded")
        # Tokenizer overflow retains exact token IDs and the complete fixed
        # query. No decoded chunk is ever sent through another tokenizer pass.
        encoded = tokenizer(
            query, document, add_special_tokens=True, padding=False,
            truncation="only_second", max_length=max_length, stride=stride,
            return_overflowing_tokens=True, return_attention_mask=True,
            return_token_type_ids="token_type_ids" in tokenizer.model_input_names)
        if len(encoded["input_ids"]) != expected:
            raise ValueError("unexpected tokenizer overflow coverage")
        for index in range(expected):
            features = {key: encoded[key][index] for key in tokenizer.model_input_names if key in encoded}
            if len(features["input_ids"]) > max_length:
                raise ScoreBudgetError("tokenizer pair exceeds model window")
            windows.append(features)
            owners.append(owner)
    return windows, owners


def score_documents(model, query, documents, batch_size, max_length, connected=lambda: True):
    # Imported only when inference is requested; protocol tests use a small fake
    # runtime, and importing this module never loads optional model dependencies.
    import torch

    windows, owners = score_windows(model.tokenizer, query, documents, max_length)
    if model.num_labels != 1:
        raise ValueError("full coverage scoring requires a single-label cross-encoder")
    grouped = [[] for _ in documents]
    with torch.inference_mode():
        for start in range(0, len(windows), batch_size):
            if not connected():
                raise ClientDisconnected("scoring client disconnected")
            features = model.tokenizer.pad(windows[start:start + batch_size],
                                           padding=True, return_tensors="pt")
            features = {key: value.to(model.device) for key, value in features.items()}
            # CrossEncoder._inference uses float32 logits, activation_fn, then
            # single-label squeeze. Preserve that score space before averaging.
            logits = model.model(**features, return_dict=True).logits.float()
            values = model.activation_fn(logits).squeeze(-1).tolist()
            if not isinstance(values, list) or len(values) != len(windows[start:start + batch_size]):
                raise ValueError("unexpected window prediction shape")
            for owner, value in zip(owners[start:start + batch_size], values):
                value = float(value)
                if not math.isfinite(value):
                    raise ValueError("nonfinite window prediction")
                grouped[owner].append(value)
    return [math.fsum(values) / len(values) for values in grouped]


def peer_connected(connection):
    # Check between model batches, so a canceled client does not leave the
    # remaining windows running behind its traversal time budget.
    try:
        readable, _, _ = select.select([connection], [], [], 0)
        return not readable or connection.recv(1, socket.MSG_PEEK) != b""
    except OSError:
        return False


def make_handler(model, metadata, batch_size):
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(120)

        def log_message(self, fmt, *args):
            # Do not log query text, documents, errors containing their content,
            # or user-controlled URL paths. Operators see startup metadata only.
            pass

        def send_json(self, status, value):
            body = json.dumps(value, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != "/health":
                return self.send_json(404, {"error": "not found"})
            self.send_json(200, metadata)

        def do_POST(self):
            if self.path not in ("/rerank", "/score"):
                return self.send_json(404, {"error": "not found"})
            try:
                if self.headers.get("Transfer-Encoding"):
                    raise ValueError("transfer encoding unsupported")
                raw_length = self.headers.get("Content-Length", "")
                if not raw_length.isdecimal():
                    raise ValueError("content length required")
                length = int(raw_length)
                if not 0 < length <= MAX_BODY:
                    return self.send_json(413, {"error": "request too large"})
                body = self.rfile.read(length)
                if len(body) != length:
                    raise ValueError("incomplete body")
                data = json.loads(body, object_pairs_hook=unique_object,
                                  parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")))
                query, documents, top_n = validate_payload(data, metadata["model"])
            except (ValueError, UnicodeError, TimeoutError):
                return self.send_json(400, {"error": "invalid rerank request"})
            try:
                # Each example is a genuine query-document pair. The service
                # batches these pairs within CrossEncoder.predict, not chat.
                if self.path == "/score":
                    values = score_documents(model, query, documents, batch_size, metadata["max_length"],
                                             connected=lambda: peer_connected(self.connection))
                else:
                    values = model.predict([[query, doc] for doc in documents],
                                           batch_size=batch_size, show_progress_bar=False,
                                           convert_to_numpy=True).tolist()
                if not isinstance(values, list) or len(values) != len(documents):
                    raise ValueError("unexpected prediction shape")
                scores = [float(value) for value in values]
                if any(not math.isfinite(value) for value in scores):
                    raise ValueError("nonfinite prediction")
                indices = sorted(range(len(scores)), key=lambda index: (-scores[index], index))[:top_n]
                self.send_json(200, {"results": [{"index": index, "score": scores[index]} for index in indices]})
            except ClientDisconnected:
                return
            except ScoreBudgetError:
                self.send_json(400, {"error": "full coverage scoring query or input budget exceeded"})
            except Exception:
                self.send_json(500, {"error": "cross-encoder prediction failed"})
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("RERANK_MODEL", "BAAI/bge-reranker-base"))
    parser.add_argument("--revision", default=os.environ.get("RERANK_REVISION"))
    parser.add_argument("--cache-dir", default=os.environ.get("RERANK_CACHE"))
    parser.add_argument("--device", default=os.environ.get("RERANK_DEVICE", "cpu"))
    parser.add_argument("--max-length", type=int, default=int(os.environ.get("RERANK_MAX_LENGTH", "512")))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    try:
        if not ipaddress.ip_address(args.host).is_loopback:
            parser.error("only loopback listen addresses are supported")
    except ValueError:
        parser.error("host must be a numeric loopback address")
    if args.batch_size <= 0 or args.max_length <= 0 or not 1 <= args.port <= 65535:
        parser.error("positive batch-size/max-length and valid port required")
    # Download and dependency installation are separate operator actions.
    from sentence_transformers import CrossEncoder
    model = CrossEncoder(args.model, revision=args.revision, cache_folder=args.cache_dir,
                         device=args.device, max_length=args.max_length,
                         local_files_only=True, trust_remote_code=False)
    if hasattr(model.model, "eval"):
        model.model.eval()
    commit = getattr(model.model.config, "_commit_hash", None)
    metadata = {"model": args.model, "revision": commit or args.revision,
                "device": str(model.device), "max_length": args.max_length,
                "batch_size": args.batch_size, "local_files_only": True,
                "truncation": "tokenizer query-document pair, max_length", "status": "ready",
                "evidence_scoring": {"endpoint": "/score", "method": "token_id_windows",
                                     "full_coverage": True, "aggregation": "mean",
                                     "stride": SCORE_STRIDE, "max_windows": MAX_SCORE_WINDOWS,
                                     "max_input_tokens": MAX_SCORE_TOKENS,
                                     "activation": "model.activation_fn",
                                     "query_truncation": "reject_if_document_window_not_larger_than_stride"}}
    print(json.dumps(metadata), flush=True)
    class LocalHTTPServer(HTTPServer):
        address_family = socket.AF_INET6 if ipaddress.ip_address(args.host).version == 6 else socket.AF_INET
    server = LocalHTTPServer((args.host, args.port), make_handler(model, metadata, args.batch_size))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
