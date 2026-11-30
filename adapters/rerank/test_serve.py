"""Protocol checks need only Python stdlib; no model download or imports."""
import importlib.util
import json
from contextlib import nullcontext
from types import SimpleNamespace
import sys
from unittest.mock import patch
from pathlib import Path
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from http.server import HTTPServer

spec = importlib.util.spec_from_file_location("local_rerank_serve", Path(__file__).with_name("serve.py"))
serve = importlib.util.module_from_spec(spec)
spec.loader.exec_module(serve)


class Prediction:
    def tolist(self):
        return [-2.0, 7.0, 7.0]


class Model:
    def __init__(self):
        self.calls = []

    def predict(self, pairs, **kwargs):
        self.calls.append((pairs, kwargs))
        return Prediction()


class FakeTensor:
    def __init__(self, values):
        self.values = values

    def to(self, device):
        return self

    def float(self):
        return self

    def squeeze(self, dimension):
        assert dimension == -1
        return FakeTensor([row[0] for row in self.values])

    def tolist(self):
        return self.values


class FakeTokenizer:
    model_input_names = ["input_ids", "attention_mask", "token_type_ids"]

    def __init__(self):
        self.pieces = []

    def __call__(self, text, text_pair=None, **kwargs):
        ids = [int(word) if word.isdecimal() else 9000 for word in text.split()]
        if text_pair is None:
            assert kwargs["add_special_tokens"] is False and kwargs["truncation"] is False
            return {"input_ids": ids}
        assert kwargs["add_special_tokens"] is True and kwargs["truncation"] == "only_second"
        assert kwargs["return_overflowing_tokens"] is True and kwargs["padding"] is False
        pair_ids = [int(word) if word.isdecimal() else 9000 for word in text_pair.split()]
        capacity = kwargs["max_length"] - 3 - len(ids)
        rows, start = [], 0
        while True:
            piece = pair_ids[start:start + capacity]
            self.pieces.append((list(ids), piece))
            row_ids = [10000] + list(ids) + [10001] + piece + [10001]
            rows.append({"input_ids": row_ids,
                         "token_type_ids": [0] * (len(ids) + 2) + [1] * (len(piece) + 1),
                         "attention_mask": [1] * len(row_ids)})
            if start + capacity >= len(pair_ids):
                break
            start += capacity - kwargs["stride"]
        return {key: [row[key] for row in rows] for key in self.model_input_names}

    def num_special_tokens_to_add(self, pair):
        assert pair
        return 3

    def pad(self, rows, **kwargs):
        assert kwargs == {"padding": True, "return_tensors": "pt"}
        length = max(len(row["input_ids"]) for row in rows)
        return {key: FakeTensor([row[key] + [0] * (length - len(row[key])) for row in rows])
                for key in self.model_input_names}


class FakeNetwork:
    def __init__(self):
        self.batches = []
        self.nonfinite = False

    def __call__(self, input_ids, token_type_ids, attention_mask, return_dict):
        assert return_dict
        batch = []
        for ids, types, mask in zip(input_ids.values, token_type_ids.values, attention_mask.values):
            batch.append([token for token, kind, visible in zip(ids, types, mask)
                          if visible and kind == 1 and token != 10001])
        self.batches.append(batch)
        values = [[float("nan") if self.nonfinite else sum(tokens) / max(1, len(tokens))]
                  for tokens in batch]
        return SimpleNamespace(logits=FakeTensor(values))


def activate(tensor):
    # A non-identity activation makes omission, wrong ordering, and aggregating
    # raw logits observable without importing any optional model dependency.
    return FakeTensor([[row[0] ** 2 + 1] for row in tensor.values])


FAKE_TORCH = SimpleNamespace(inference_mode=nullcontext)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.model = Model()
        self.metadata = {"model": "cached-bge", "revision": "pinned", "device": "cpu", "max_length": 512}
        self.server = HTTPServer(("127.0.0.1", 0), serve.make_handler(self.model, self.metadata, 8))
        self.thread = threading.Thread(target=self.server.serve_forever)
        self.thread.start()
        self.base = "http://127.0.0.1:" + str(self.server.server_port)

    def tearDown(self):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()

    def post(self, value, endpoint="/rerank"):
        body = value if isinstance(value, bytes) else json.dumps(value).encode()
        request = Request(self.base + endpoint, data=body, headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=5) as response:
            return json.load(response)

    def enable_window_model(self):
        self.metadata["max_length"] = 80
        self.model.tokenizer = FakeTokenizer()
        self.model.model = FakeNetwork()
        self.model.num_labels = 1
        self.model.device = "cpu"
        self.model.activation_fn = activate

    def test_score_covers_all_tokens_activates_batches_and_means_per_document(self):
        self.enable_window_model()
        payload = {"model": "cached-bge", "query": "q", "documents": [" ".join(map(str, range(200))), " ".join(map(str, range(30)))], "top_n": 2}
        with patch.dict(sys.modules, {"torch": FAKE_TORCH}):
            output = self.post(payload, "/score")
        self.assertEqual(self.model.calls, [])
        pieces = self.model.tokenizer.pieces
        long_pieces = [tokens for _, tokens in pieces[:-1]]
        self.assertEqual(set(token for tokens in long_pieces for token in tokens), set(range(200)))
        self.assertEqual(long_pieces[0][0], 0)
        self.assertEqual(long_pieces[-1][-1], 199)
        self.assertTrue(all(query == [9000] for query, _ in pieces))
        self.assertEqual(long_pieces[0][-64:], long_pieces[1][:64])
        self.assertTrue(all(len(batch) <= 8 for batch in self.model.model.batches))
        self.assertEqual(sum(map(len, self.model.model.batches)), len(pieces))
        expected = [sum((sum(tokens) / len(tokens)) ** 2 + 1 for tokens in long_pieces) / len(long_pieces), 211.25]
        by_index = {item["index"]: item["score"] for item in output["results"]}
        self.assertAlmostEqual(by_index[0], expected[0])
        self.assertAlmostEqual(by_index[1], expected[1])
        self.assertEqual(output["results"][0]["index"], 0)

    def test_score_rejects_query_and_window_and_token_budgets_before_inference(self):
        self.enable_window_model()
        base = {"model": "cached-bge", "query": "q", "documents": [" ".join(map(str, range(100)))]}
        cases = [(nullcontext(), {**base, "query": " ".join(["q"] * 20)}),
                 (patch.object(serve, "MAX_SCORE_WINDOWS", 2), base),
                 (patch.object(serve, "MAX_SCORE_TOKENS", 50), base)]
        with patch.dict(sys.modules, {"torch": FAKE_TORCH}):
            for budget, payload in cases:
                with self.subTest(payload=payload), budget, self.assertRaises(HTTPError) as raised:
                    self.post(payload, "/score")
                self.assertEqual(raised.exception.code, 400)
                self.assertIn(b"budget", raised.exception.read())
                raised.exception.close()
        self.assertEqual(self.model.model.batches, [])
        self.assertEqual(self.model.calls, [])

    def test_score_rejects_nonfinite_window_scores(self):
        self.enable_window_model()
        self.model.model.nonfinite = True
        with patch.dict(sys.modules, {"torch": FAKE_TORCH}), self.assertRaises(HTTPError) as raised:
            self.post({"model": "cached-bge", "query": "private", "documents": ["private document"]}, "/score")
        self.assertEqual(raised.exception.code, 500)
        self.assertNotIn(b"private", raised.exception.read())
        raised.exception.close()

    def test_score_disconnect_stops_remaining_forward_batches(self):
        self.enable_window_model()
        with patch.dict(sys.modules, {"torch": FAKE_TORCH}), self.assertRaises(serve.ClientDisconnected):
            serve.score_documents(self.model, "q", [" ".join(map(str, range(300)))],
                                  8, 80, connected=lambda: not self.model.model.batches)
        self.assertEqual(len(self.model.model.batches), 1)
        self.assertEqual(len(self.model.model.batches[0]), 8)

    def test_pairs_full_scores_and_health(self):
        payload = {"model": "cached-bge", "query": "where", "documents": ["a", "b", "c"], "top_n": 3}
        output = self.post(payload)
        self.assertEqual(output, {"results": [{"index": 1, "score": 7.0}, {"index": 2, "score": 7.0}, {"index": 0, "score": -2.0}]})
        self.assertEqual(self.model.calls, [([["where", "a"], ["where", "b"], ["where", "c"]], {"batch_size": 8, "show_progress_bar": False, "convert_to_numpy": True})])
        with urlopen(self.base + "/health", timeout=5) as response:
            self.assertEqual(json.load(response), self.metadata)
        self.assertFalse(any("content" in item for item in output["results"]))

    def test_invalid_never_predicts(self):
        base = {"model": "cached-bge", "query": "q", "documents": ["a"]}
        invalid = [None, {**base, "model": "other"}, {**base, "query": " "}, {**base, "documents": []}, {**base, "documents": [1]}, {**base, "top_n": True}, {**base, "top_n": 2}, {**base, "secret": "x"}, b'{"model":"cached-bge","model":"cached-bge"}']
        for payload in invalid:
            with self.subTest(payload=payload), self.assertRaises(HTTPError) as raised:
                self.post(payload)
            self.assertEqual(raised.exception.code, 400)
            raised.exception.close()
        self.assertEqual(self.model.calls, [])

    def test_prediction_errors_hide_text(self):
        def fail(*args, **kwargs):
            raise RuntimeError("private document data")
        self.model.predict = fail
        with self.assertRaises(HTTPError) as raised:
            self.post({"model": "cached-bge", "query": "q", "documents": ["private document data"]})
        self.assertEqual(raised.exception.code, 500)
        self.assertNotIn(b"private", raised.exception.read())
        raised.exception.close()


if __name__ == "__main__":
    unittest.main()
