"""Stdlib tests; do not import the Mem0 SDK or contact a model service."""
import importlib.util
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
from types import SimpleNamespace
import urllib.error
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

SCRIPT = Path(__file__).resolve().parents[2] / "run_mem0.py"
spec = importlib.util.spec_from_file_location("run_mem0", SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class NativeEmbedding:
    config = SimpleNamespace(model="embed", embedding_dims=2)

    def embed(self, *args, **kwargs):
        raise AssertionError("native embedding must be replaced before writes/queries")


class Mem0RunnerTests(unittest.TestCase):
    def fixture(self, root):
        args = runner.parser().parse_args(["--chat-model", "chat", "--embedding-model", "embed",
                                          "--space-id", "digest:no-prefix", "--dimensions", "2"])
        args.corpus, args.questions = root / "corpus.jsonl", root / "questions.jsonl"
        args.output = root / "answers.jsonl"
        args.mem0_source = root / "mem0"
        (args.mem0_source / "mem0/memory").mkdir(parents=True)
        (args.mem0_source / "pyproject.toml").write_text('[project]\nversion = "2.2.1"\n')
        (args.mem0_source / "mem0/memory/main.py").write_text("# source fixture\n")
        rows = [{"conversation_id": "c1", "session_id": "session_1", "turn_id": "D1:1",
                 "timestamp": "2023-01-01", "speaker": "A", "content": "A likes Go"},
                {"conversation_id": "c2", "session_id": "session_1", "turn_id": "D1:1",
                 "timestamp": "2023-01-01", "speaker": "B", "content": "foreign secret"}]
        args.corpus.write_text("".join(json.dumps(row) + "\n" for row in rows))
        args.questions.write_text(json.dumps({"conversation_id": "c1", "question_id": "q1", "question": "What does A like?",
                                              "answer": "GOLD_SECRET", "category": 4, "evidence": ["EVIDENCE_SECRET"]}) + "\n")
        return args

    def test_unicode_prompt_matches_go(self):
        messages, count = runner.answer_messages("question", ["记忆🙂abc"], 6)
        self.assertEqual(count, 6)
        self.assertEqual(messages[1]["content"], "Memories:\n[1] 记忆\nQuestion: question")
        go_source = (SCRIPT.parent / "cmd/locomo/main.go").read_text()
        self.assertIn('const answerSystem = ' + json.dumps(runner.ANSWER_SYSTEM), go_source)

    def test_corpus_rejects_label_and_order(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.fixture(Path(directory))
            rows, _ = runner.read_jsonl(args.corpus)
            rows[0]["answer"] = "leak"
            args.corpus.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.assertRaisesRegex(ValueError, "six"):
                runner.load_inputs(args.corpus, args.questions, 1, 20)
            rows[0].pop("answer")
            second = dict(rows[0], session_id="session_2", turn_id="D2:1")
            args.corpus.write_text(json.dumps(second) + "\n" + json.dumps(rows[0]) + "\n")
            with self.assertRaisesRegex(ValueError, "backwards"):
                runner.load_inputs(args.corpus, args.questions, 1, 20)

    def test_no_model_pull_and_missing_model_fails(self):
        args = runner.parser().parse_args(["--chat-model", "missing", "--embedding-model", "embed",
                                          "--space-id", "space", "--dimensions", "2"])
        with patch.object(runner, "request_json", return_value={"models": []}) as request:
            with self.assertRaisesRegex(ValueError, "does not pull"):
                runner.check_models(args)
        self.assertEqual(request.call_count, 1)
        self.assertEqual(request.call_args.args[1], "/api/tags")

    def test_config_uses_local_paths_and_explicit_models(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = self.fixture(root)
            conf = runner.mem0_config(args, root / "work")
            self.assertEqual(conf["llm"]["config"]["ollama_base_url"], args.host)
            self.assertEqual(conf["embedder"]["config"]["embedding_dims"], 2)
            self.assertEqual(conf["vector_store"]["config"]["path"], str(root / "work/qdrant"))
            self.assertNotIn("api_key", json.dumps(conf))

    def test_live_pipeline_never_sends_labels_or_foreign_conversation(self):
        calls = []

        class Store:
            _bm25_encoder = None
            def _get_bm25_encoder(self):
                return self._bm25_encoder if self._bm25_encoder is not False else None

        class Memory:
            vector_store = Store()
            embedding_model = NativeEmbedding()
            @classmethod
            def from_config(cls, config):
                calls.append(config)
                return cls()
            def add(self, **kwargs):
                calls.append(kwargs)
                self.embedding_model.embed(kwargs["messages"][0]["content"], "add")
                return {"results": [{"event": "ADD"}]}
            def search(self, **kwargs):
                calls.append(kwargs)
                self.embedding_model.embed(kwargs["query"], "search")
                return {"results": [{"memory": "A likes Go", "user_id": "c1", "metadata": {"turn_id": "D1:1"}}]}

        def request(host, endpoint, timeout, payload=None):
            calls.append(payload)
            if endpoint == "/api/embed":
                self.assertIs(payload["truncate"], False)
                return {"embeddings": [[1, 0]]}
            if endpoint == "/api/chat":
                return {"done": True, "message": {"role": "assistant", "content": "Go"}}
            self.fail(f"unexpected request {endpoint}")

        with tempfile.TemporaryDirectory() as directory:
            args = self.fixture(Path(directory))
            with patch.object(runner, "check_dependencies", return_value={"policy": "fixture"}), \
                 patch.object(runner, "check_models", return_value={"chat": "chat-sha", "embed": "embed-sha"}), \
                 patch.object(runner, "load_sdk", return_value=Memory), patch.object(runner, "request_json", side_effect=request):
                runner.run(args)
            sent = json.dumps(calls)
            for secret in ("GOLD_SECRET", "EVIDENCE_SECRET", "foreign secret"):
                self.assertNotIn(secret, sent)
            self.assertEqual(json.loads(args.output.read_text()), {"question_id": "q1", "hypothesis": "Go"})
            report = json.loads(Path(str(args.output) + ".report.json").read_text())
            self.assertEqual(report["status"], "completed")
            self.assertEqual(report["writes_confirmed"], 1)
            self.assertFalse(report["bm25_enabled"])
            self.assertTrue(report["embedding_transport"]["installed"])
            self.assertFalse(report["embedding_transport"]["truncate"])
            search = next(call for call in calls if isinstance(call, dict) and "query" in call)
            self.assertEqual(search["filters"], {"user_id": "c1"})
            self.assertEqual(search["top_k"], 10)
            self.assertNotIn("user_id", search)
            with self.assertRaises(FileExistsError):
                runner.run(args)

    def test_failure_reports_attempted_write_without_retry(self):
        class Store:
            _bm25_encoder = None
            def _get_bm25_encoder(self):
                return None
        class Memory:
            vector_store = Store()
            embedding_model = NativeEmbedding()
            attempts = 0
            @classmethod
            def from_config(cls, config):
                return cls()
            def add(self, **kwargs):
                Memory.attempts += 1
                raise RuntimeError("uncertain commit")
        with tempfile.TemporaryDirectory() as directory:
            args = self.fixture(Path(directory))
            with patch.object(runner, "check_dependencies", return_value={"policy": "fixture"}), \
                 patch.object(runner, "check_models", return_value={}), patch.object(runner, "load_sdk", return_value=Memory):
                with self.assertRaisesRegex(RuntimeError, "uncertain commit"):
                    runner.run(args)
            report = json.loads(Path(str(args.output) + ".report.json").read_text())
            self.assertEqual((report["status"], report["writes_attempted"], report["writes_confirmed"]), ("failed", 1, 0))
            self.assertEqual(Memory.attempts, 1)
            self.assertIn("may already have committed", report["failure_note"])


class EmbeddingPolicyTests(unittest.TestCase):
    def args(self, host="http://127.0.0.1:11434"):
        return SimpleNamespace(host=host, embedding_model="embed", dimensions=2, timeout=2)

    def test_http_embedding_sends_full_long_inputs_without_truncation(self):
        calls = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                calls.append((self.path, payload))
                text = payload["input"][0]
                if text == "REJECT_LONG":
                    self.send_response(400)
                    response = {"error": "input exceeds context length"}
                elif text == "ERROR_FIELD":
                    self.send_response(200)
                    response = {"error": "model unavailable"}
                else:
                    self.send_response(200)
                    response = {"embeddings": [[1, 2]]}
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(response).encode())

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            embedder = runner.BenchmarkEmbedding(self.args(f"http://127.0.0.1:{server.server_port}"))
            long_text = "长🙂embedding" * 10000
            for action in ("add", "search", "update"):
                self.assertEqual(embedder.embed(long_text, action), [1.0, 2.0])
            self.assertEqual(embedder.embed_batch(["first", "second"]), [[1.0, 2.0], [1.0, 2.0]])
            for path, payload in calls:
                self.assertEqual(path, "/api/embed")
                self.assertEqual(payload["model"], "embed")
                self.assertIs(payload["truncate"], False)
                self.assertEqual(len(payload["input"]), 1)
            self.assertEqual([payload["input"][0] for _, payload in calls[:3]], [long_text] * 3)
            before = len(calls)
            with self.assertRaises(urllib.error.HTTPError):
                embedder.embed("REJECT_LONG", "add")
            self.assertEqual(len(calls), before + 1)  # No truncation retry.
            self.assertIs(calls[-1][1]["truncate"], False)
            with self.assertRaisesRegex(ValueError, "error response"):
                embedder.embed("ERROR_FIELD", "search")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_embedding_rejects_invalid_shape_or_numeric_values(self):
        embedder = runner.BenchmarkEmbedding(self.args())
        for vector in ([1], [1, float("nan")], [float("inf"), 2], [True, 2], [0, 0], [1e-100, 0], [1e39, 2]):
            with self.subTest(vector=vector), patch.object(runner, "request_json", return_value={"embeddings": [vector]}):
                with self.assertRaises(ValueError):
                    embedder.embed("text", "search")
        for response in ({}, {"embeddings": None}, {"embeddings": []}, {"embeddings": [[1, 2], [3, 4]]}):
            with self.subTest(response=response), patch.object(runner, "request_json", return_value=response):
                with self.assertRaises(ValueError):
                    embedder.embed("text", "add")
        with patch.object(runner, "request_json") as request:
            with self.assertRaises(ValueError):
                embedder.embed_batch(["valid", " "])
            request.assert_not_called()

    def test_instance_replacement_uses_verified_field_and_preserves_config(self):
        native = NativeEmbedding()
        memory = SimpleNamespace(embedding_model=native)
        runner.replace_benchmark_embedding(memory, self.args())
        self.assertIsInstance(memory.embedding_model, runner.BenchmarkEmbedding)
        self.assertIs(memory.embedding_model.config, native.config)
        with self.assertRaisesRegex(RuntimeError, "incompatible Mem0"):
            runner.replace_benchmark_embedding(SimpleNamespace(), self.args())


class DependencyPreflightTests(unittest.TestCase):
    def fake_spacy(self, installed=True, load_error=None):
        return SimpleNamespace(util=SimpleNamespace(is_package=Mock(return_value=installed)),
                               load=Mock(side_effect=load_error),
                               cli=SimpleNamespace(download=Mock(side_effect=AssertionError("must never download"))))

    def test_absent_spacy_uses_native_fallback_without_import(self):
        with patch.object(runner.importlib.util, "find_spec", return_value=None), \
             patch.object(runner.importlib, "import_module") as imported:
            result = runner.check_dependencies()
        self.assertFalse(result["spacy_installed"])
        imported.assert_not_called()

    def test_missing_or_unloadable_model_never_invokes_downloader(self):
        for spacy in (self.fake_spacy(installed=False), self.fake_spacy(load_error=OSError("invalid model"))):
            with patch.object(runner.importlib.util, "find_spec", return_value=object()), \
                 patch.object(runner.importlib, "import_module", return_value=spacy):
                with self.assertRaisesRegex(RuntimeError, "Preinstall.*does not download"):
                    runner.check_dependencies()
            spacy.cli.download.assert_not_called()

    def test_installed_model_is_loaded_locally_without_downloader(self):
        spacy = self.fake_spacy()
        with patch.object(runner.importlib.util, "find_spec", return_value=object()), \
             patch.object(runner.importlib, "import_module", return_value=spacy):
            result = runner.check_dependencies()
        self.assertTrue(result["model_available"])
        spacy.util.is_package.assert_called_once_with("en_core_web_sm")
        spacy.load.assert_called_once_with("en_core_web_sm")
        spacy.cli.download.assert_not_called()

    def test_preflight_blocks_before_sdk_construction_or_model_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            args = Mem0RunnerTests().fixture(Path(directory))
            spacy = self.fake_spacy(installed=False)
            with patch.object(runner.importlib.util, "find_spec", return_value=object()), \
                 patch.object(runner.importlib, "import_module", return_value=spacy), \
                 patch.object(runner, "load_sdk") as sdk, patch.object(runner, "check_models") as models:
                with self.assertRaisesRegex(RuntimeError, "Preinstall"):
                    runner.run(args)
            sdk.assert_not_called()
            models.assert_not_called()
            spacy.cli.download.assert_not_called()
            report = json.loads(Path(str(args.output) + ".report.json").read_text())
            self.assertEqual(report["status"], "failed")
            self.assertEqual(report["writes_attempted"], 0)
            self.assertFalse(report["embedding_transport"]["installed"])


if __name__ == "__main__":
    unittest.main()
