"""Unit tests for embeddings.py (offline, mocked HTTP — no API key required)."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

import httpx

import embeddings


def _mock_response(status_code: int, json_body: dict) -> httpx.Response:
    return httpx.Response(status_code=status_code, json=json_body)


def _mock_raw_json_response(status_code: int, raw_text: str) -> httpx.Response:
    return httpx.Response(
        status_code=status_code,
        headers={"content-type": "application/json"},
        content=raw_text.encode("utf-8"),
    )


class TestEmbeddings(unittest.TestCase):
    def setUp(self) -> None:
        embeddings.clear_embedding_cache()

    def tearDown(self) -> None:
        embeddings.clear_embedding_cache()

    def test_provider_selection_and_labels(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(embeddings.get_embedding_provider("auto"))
            self.assertIsNone(embeddings.get_embedding_model_label("auto"))
            self.assertIsNone(embeddings.create_embeddings(["hello"], provider="auto"))

        with patch.dict(os.environ, {"GEMINI_API_KEY": "g-key", "OPENAI_API_KEY": "o-key"}, clear=True):
            self.assertEqual(embeddings.get_embedding_provider("auto"), "gemini")
            self.assertEqual(embeddings.get_embedding_provider("openai"), "openai")
            self.assertIsNone(embeddings.get_embedding_provider("extractive"))
            self.assertEqual(
                embeddings.get_embedding_model_label("gemini"),
                f"gemini:{embeddings.DEFAULT_GEMINI_EMBED_MODEL}",
            )
            self.assertEqual(
                embeddings.get_embedding_model_label("openai"),
                f"openai:{embeddings.DEFAULT_OPENAI_EMBED_MODEL}",
            )

    def test_extractive_returns_none_even_with_keys(self) -> None:
        with patch.dict(os.environ, {"GEMINI_API_KEY": "g-key"}, clear=True):
            self.assertIsNone(embeddings.create_embeddings(["valid text"], provider="extractive"))
            self.assertIsNone(embeddings.embed_query("valid question", provider="extractive"))

    def test_empty_and_invalid_inputs_raise_embedding_error(self) -> None:
        with patch.dict(os.environ, {"GEMINI_API_KEY": "g-key"}, clear=True):
            invalid_batches = [
                [],
                [""],
                ["   \n\t  "],
                ["valid", ""],
                ["valid", 123],
                "bare string instead of list",
                None,
            ]
            for bad in invalid_batches:
                with self.subTest(bad=bad):
                    with self.assertRaises(embeddings.EmbeddingError):
                        embeddings.create_embeddings(bad)  # type: ignore[arg-type]

            with self.assertRaises(embeddings.EmbeddingError):
                embeddings.create_embeddings(["hello"], provider="unknown_provider")

            with self.assertRaises(embeddings.EmbeddingError):
                embeddings.create_embeddings(["hello"], task_type="INVALID_TASK")

            with self.assertRaises(embeddings.EmbeddingError):
                embeddings.embed_query("   ")

            with self.assertRaises(embeddings.EmbeddingError):
                embeddings.embed_query(42)  # type: ignore[arg-type]

    def test_gemini_embed_documents_and_query_with_batching(self) -> None:
        calls: list[dict] = []

        def fake_post(url: str, headers: dict, json: dict) -> httpx.Response:
            calls.append({"url": url, "headers": headers, "json": json})
            batch = json["requests"]
            return _mock_response(
                200,
                {"embeddings": [{"values": [float(i), 1.0, 0.5]} for i in range(len(batch))]},
            )

        texts = [f"chunk {i}" for i in range(55)]  # exceeds GEMINI_BATCH_SIZE (50)
        with patch.dict(os.environ, {"GEMINI_API_KEY": "g-secret"}, clear=True):
            with patch.object(httpx.Client, "post", side_effect=fake_post):
                model_doc, doc_vecs = embeddings.embed_documents(texts)  # type: ignore[misc]
                model_q, q_vec = embeddings.embed_query("what is chunk 1?")  # type: ignore[misc]

        self.assertEqual(len(calls), 3)  # 50 + 5 + 1 query
        self.assertEqual(calls[0]["headers"]["x-goog-api-key"], "g-secret")
        self.assertEqual(calls[0]["json"]["requests"][0]["taskType"], "RETRIEVAL_DOCUMENT")
        self.assertEqual(calls[2]["json"]["requests"][0]["taskType"], "RETRIEVAL_QUERY")
        self.assertEqual(len(doc_vecs), 55)
        self.assertTrue(embeddings.are_embeddings_compatible(model_doc, model_q, doc_vecs[0], q_vec))

    def test_openai_sorts_out_of_order_and_shares_cache(self) -> None:
        call_count = 0

        def fake_post(_url: str, headers: dict, json: dict) -> httpx.Response:
            nonlocal call_count
            call_count += 1
            self.assertEqual(headers["Authorization"], "Bearer o-secret")
            # Intentionally return indices out of order to verify sorting.
            return _mock_response(
                200,
                {
                    "data": [
                        {"index": 1, "embedding": [0.0, 1.0]},
                        {"index": 0, "embedding": [1.0, 0.0]},
                    ]
                },
            )

        with patch.dict(os.environ, {"OPENAI_API_KEY": "o-secret"}, clear=True):
            with patch.object(httpx.Client, "post", side_effect=fake_post):
                model, vecs = embeddings.embed_documents(["first", "second"], provider="openai")  # type: ignore[misc]
                # Querying exact cached text with RETRIEVAL_QUERY reuses the OpenAI cache entry.
                q_model, q_vec = embeddings.embed_query("first", provider="openai")  # type: ignore[misc]

        self.assertEqual(call_count, 1)
        self.assertEqual(model, q_model)
        self.assertEqual(vecs, [[1.0, 0.0], [0.0, 1.0]])
        self.assertEqual(q_vec, [1.0, 0.0])

    def test_partial_cache_hit_and_mutation_safety(self) -> None:
        sent_batches: list[list[str]] = []

        def fake_post(_url: str, headers: dict, json: dict) -> httpx.Response:
            batch = [r["content"]["parts"][0]["text"] for r in json["requests"]]
            sent_batches.append(batch)
            mapping = {
                "alpha": [1.0, 0.0],
                "beta": [0.0, 1.0],
                "gamma": [0.5, 0.5],
            }
            return _mock_response(200, {"embeddings": [{"values": mapping[t]} for t in batch]})

        with patch.dict(os.environ, {"GEMINI_API_KEY": "g-key"}, clear=True):
            with patch.object(httpx.Client, "post", side_effect=fake_post):
                _, first = embeddings.embed_documents(["alpha", "beta"])  # type: ignore[misc]
                first[0][0] = 999.0  # mutate caller list — cache must stay clean
                _, second = embeddings.embed_documents(["beta", "gamma", "alpha"])  # type: ignore[misc]

        self.assertEqual(sent_batches, [["alpha", "beta"], ["gamma"]])
        self.assertEqual(second, [[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
        stats = embeddings.get_cache_stats()
        self.assertEqual(stats["size"], 3)
        self.assertEqual(stats["hits"], 2)
        self.assertEqual(stats["misses"], 3)

    def test_vector_validation_and_compatibility(self) -> None:
        self.assertTrue(embeddings.are_embeddings_compatible("gemini:m", "gemini:m", [1.0, 2.0], [3.0, 4.0]))
        self.assertFalse(embeddings.are_embeddings_compatible("gemini:m", "openai:m", [1.0, 2.0], [3.0, 4.0]))
        self.assertFalse(embeddings.are_embeddings_compatible("gemini:m", "gemini:m", [1.0, 2.0], [1.0]))
        self.assertFalse(embeddings.are_embeddings_compatible("gemini:m", "gemini:m", [], []))

        bad_responses = [
            _mock_response(200, {"embeddings": [{"values": [1.0, 2.0]}]}),  # wrong count (expected 2)
            _mock_response(200, {"embeddings": [{"values": [1.0, 2.0]}, {"values": [1.0]}]}),  # dim mismatch
            _mock_raw_json_response(200, '{"embeddings":[{"values":[1.0,NaN]},{"values":[1.0,2.0]}]}'),  # NaN
            _mock_raw_json_response(200, '{"embeddings":[{"values":[1.0,Infinity]},{"values":[1.0,2.0]}]}'),  # Inf
            _mock_response(200, {"embeddings": [{"values": [True, 2.0]}, {"values": [1.0, 2.0]}]}),  # bool
            _mock_response(200, {"embeddings": [{"values": []}, {"values": []}]}),  # empty vector
        ]

        with patch.dict(os.environ, {"GEMINI_API_KEY": "g-key"}, clear=True):
            for idx, mock_resp in enumerate(bad_responses):
                with self.subTest(case=idx):
                    with patch.object(httpx.Client, "post", return_value=mock_resp):
                        with self.assertRaises(embeddings.EmbeddingError):
                            embeddings.embed_documents(["a", "b"])

    def test_api_error_timeout_and_malformed_response(self) -> None:
        with patch.dict(os.environ, {"GEMINI_API_KEY": "g-key-secret"}, clear=True):
            err_resp = _mock_response(401, {"error": {"message": "API key g-key-secret not valid"}})
            with patch.object(httpx.Client, "post", return_value=err_resp):
                with self.assertRaises(embeddings.EmbeddingError) as ctx:
                    embeddings.embed_query("test")
                self.assertIn("Invalid or unauthorized", str(ctx.exception))
                self.assertNotIn("g-key-secret", str(ctx.exception))

            err_429 = _mock_response(429, {"error": {"message": "quota exceeded"}})
            with patch.object(httpx.Client, "post", return_value=err_429):
                with self.assertRaisesRegex(embeddings.EmbeddingError, "rate limit"):
                    embeddings.embed_query("test")

            err_500 = _mock_response(500, {"error": {"message": "echoed g-key-secret"}})
            with patch.object(httpx.Client, "post", return_value=err_500):
                with self.assertRaises(embeddings.EmbeddingError) as ctx500:
                    embeddings.embed_query("test")
                self.assertNotIn("g-key-secret", str(ctx500.exception))
                self.assertIn("[REDACTED]", str(ctx500.exception))

            with patch.object(httpx.Client, "post", side_effect=httpx.TimeoutException("timed out")):
                with self.assertRaisesRegex(embeddings.EmbeddingError, "timed out"):
                    embeddings.embed_query("test")

            with patch.object(httpx.Client, "post", side_effect=httpx.ConnectError("offline")):
                with self.assertRaisesRegex(embeddings.EmbeddingError, "Network error"):
                    embeddings.embed_query("test")

            bad_json = _mock_response(200, {"unexpected": []})
            with patch.object(httpx.Client, "post", return_value=bad_json):
                with self.assertRaisesRegex(embeddings.EmbeddingError, "unexpected"):
                    embeddings.embed_query("test")


if __name__ == "__main__":
    unittest.main(verbosity=2)
