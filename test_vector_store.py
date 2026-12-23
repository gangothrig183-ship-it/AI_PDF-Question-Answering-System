"""Unit tests for vector_store.py (FAISS similarity search, embeddings integration, Flask API)."""

from __future__ import annotations

import io
import os
import unittest
from unittest.mock import patch

import pymupdf

import embeddings
from api import app
from vector_store import VectorStore


def _make_sample_chunks() -> list[dict[str, object]]:
    return [
        {
            "doc_id": "doc-1",
            "chunk_index": 0,
            "source": "ml_guide.pdf",
            "page": 1,
            "text": "Python and Streamlit allow developers to build web dashboards quickly.",
        },
        {
            "doc_id": "doc-1",
            "chunk_index": 1,
            "source": "ml_guide.pdf",
            "page": 2,
            "text": "FAISS performs fast similarity search over dense embedding vectors.",
        },
        {
            "doc_id": "doc-1",
            "chunk_index": 2,
            "source": "ml_guide.pdf",
            "page": 3,
            "text": "PyMuPDF extracts clean page-numbered text from PDF files.",
        },
        {
            "doc_id": "doc-2",
            "chunk_index": 0,
            "source": "cooking.pdf",
            "page": 4,
            "text": "Bake the chocolate cake at 180 degrees Celsius for thirty minutes.",
        },
        {
            "doc_id": "doc-2",
            "chunk_index": 1,
            "source": "cooking.pdf",
            "page": 5,
            "text": "Store fresh basil leaves wrapped in a damp paper towel inside the fridge.",
        },
    ]


class TestVectorStore(unittest.TestCase):
    def setUp(self) -> None:
        embeddings.clear_embedding_cache()

    def tearDown(self) -> None:
        embeddings.clear_embedding_cache()

    def test_faiss_is_installed_and_active(self) -> None:
        store = VectorStore()
        self.assertTrue(store.using_faiss, "Expected native faiss-cpu to be installed.")
        self.assertEqual(store.stats()["backend"], "faiss")

    def test_empty_store_and_empty_queries(self) -> None:
        store = VectorStore()
        self.assertEqual(store.search("anything"), [])
        self.assertEqual(store.search(""), [])
        self.assertEqual(store.search("   "), [])

        store.add_chunks(_make_sample_chunks())
        self.assertEqual(store.search(""), [])
        self.assertEqual(store.search("   \n\t "), [])
        self.assertEqual(store.search("FAISS", top_k=0), [])
        self.assertEqual(store.search("FAISS", top_k=-2), [])

    def test_faiss_similarity_search_and_page_references(self) -> None:
        store = VectorStore()
        chunks = _make_sample_chunks()
        # 4D semantic vectors: [python/web, vector_search, pdf, cooking]
        vectors = [
            [0.95, 0.10, 0.20, 0.00],  # page 1: Streamlit
            [0.10, 0.98, 0.10, 0.00],  # page 2: FAISS
            [0.15, 0.10, 0.97, 0.00],  # page 3: PyMuPDF
            [0.00, 0.00, 0.00, 0.99],  # page 4: chocolate cake
            [0.00, 0.00, 0.05, 0.96],  # page 5: basil leaves
        ]
        store.add_chunks(chunks, vectors=vectors, embed_model="gemini:test-model")

        # Ask about vector search -> page 2 should rank #1
        hits = store.search(
            "How do I run fast vector similarity search?",
            query_vector=[0.05, 0.99, 0.05, 0.0],
            embed_model="gemini:test-model",
            top_k=3,
        )
        self.assertEqual(len(hits), 3)
        self.assertEqual(hits[0]["page"], 2)
        self.assertEqual(hits[0]["source"], "ml_guide.pdf")
        self.assertNotIn("vector", hits[0])
        self.assertGreater(hits[0]["score"], hits[1]["score"])

        # Ask about baking -> page 4 should rank #1
        cooking_hits = store.search(
            "cake recipe temperature",
            query_vector=[0.0, 0.0, 0.0, 1.0],
            embed_model="gemini:test-model",
            top_k=4,
        )
        self.assertEqual(len(cooking_hits), 4)
        self.assertEqual(cooking_hits[0]["page"], 4)
        self.assertEqual(cooking_hits[0]["source"], "cooking.pdf")

    def test_embeddings_module_integration(self) -> None:
        store = VectorStore()
        chunks = _make_sample_chunks()[:3]

        fake_doc_vecs = [
            [1.0, 0.0, 0.0],  # Streamlit
            [0.0, 1.0, 0.0],  # FAISS
            [0.0, 0.0, 1.0],  # PyMuPDF
        ]
        with patch("vector_store.embed_documents", return_value=("gemini:m", fake_doc_vecs)):
            count, label = store.index_chunks(chunks, provider="gemini")

        self.assertEqual(count, 3)
        self.assertEqual(label, "gemini:m")
        self.assertEqual(store.stats()["embedded_chunks"], 3)

        with patch("vector_store.embed_query", return_value=("gemini:m", [0.0, 0.0, 1.0])):
            hits = store.search("How is text read from PDFs?", provider="gemini", top_k=3)

        self.assertEqual(hits[0]["page"], 3)
        self.assertEqual(hits[0]["score"], 1.0)

    def test_external_in_place_deletion_rebuilds_faiss_index(self) -> None:
        store = VectorStore()
        chunks = _make_sample_chunks()
        vectors = [
            [1.0, 0.0],
            [0.0, 1.0],  # doc-1 page 2
            [0.8, 0.1],
            [0.0, 0.9],  # doc-2 page 4
            [0.1, 0.8],
        ]
        store.add_chunks(chunks, vectors=vectors, embed_model="gemini:m")

        # Mimic api.py deleting a document by mutating `store.items[:]` directly
        store.items[:] = [item for item in store.items if item.get("doc_id") != "doc-1"]

        hits = store.search("vector search", query_vector=[0.0, 1.0], embed_model="gemini:m", top_k=3)
        self.assertTrue(all(h["doc_id"] == "doc-2" for h in hits))
        self.assertEqual(hits[0]["page"], 4)

    def test_mismatched_model_or_dimension_falls_back_to_keyword(self) -> None:
        store = VectorStore()
        chunks = _make_sample_chunks()[:3]
        vectors = [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]]
        store.add_chunks(chunks, vectors=vectors, embed_model="gemini:m")

        # Wrong model name -> falls back to BM25 keyword search cleanly
        hits_model = store.search("PyMuPDF extracts", query_vector=[0.0, 1.0], embed_model="openai:other", top_k=3)
        self.assertEqual(hits_model[0]["page"], 3)

        # Wrong dimension -> falls back to BM25 keyword search cleanly
        hits_dim = store.search("FAISS similarity", query_vector=[0.0, 1.0, 0.0], embed_model="gemini:m", top_k=3)
        self.assertEqual(hits_dim[0]["page"], 2)

    def test_invalid_add_chunks_vectors_raise(self) -> None:
        store = VectorStore()
        chunks = _make_sample_chunks()[:2]
        with self.assertRaises(ValueError):
            store.add_chunks(chunks, vectors=[[1.0, 0.0]], embed_model="gemini:m")
        with self.assertRaises(ValueError):
            store.add_chunks(chunks, vectors=[[0.0, 0.0], [1.0, 0.0]], embed_model="gemini:m")

    def test_doc_ids_filter_for_faiss_and_keyword(self) -> None:
        store = VectorStore()
        chunks = _make_sample_chunks()
        vectors = [
            [0.95, 0.10, 0.20, 0.00],  # doc-1 p1
            [0.10, 0.98, 0.10, 0.00],  # doc-1 p2
            [0.15, 0.10, 0.97, 0.00],  # doc-1 p3
            [0.00, 0.00, 0.00, 0.99],  # doc-2 p4
            [0.00, 0.00, 0.05, 0.96],  # doc-2 p5
        ]
        store.add_chunks(chunks, vectors=vectors, embed_model="gemini:test-model")

        # FAISS search filtered strictly to doc-2 must never return doc-1 chunks
        hits_faiss = store.search(
            "FAISS similarity search",
            query_vector=[0.0, 1.0, 0.0, 0.0],
            embed_model="gemini:test-model",
            top_k=5,
            doc_ids=["doc-2"],
        )
        self.assertTrue(hits_faiss)
        self.assertTrue(all(h["doc_id"] == "doc-2" for h in hits_faiss))

        # Keyword search filtered strictly to doc-1 returns only doc-1 hits
        hits_kw = store.search("chocolate cake", top_k=5, doc_ids=["doc-1"])
        self.assertEqual(hits_kw, [])

        hits_kw_doc2 = store.search("chocolate cake", top_k=5, doc_ids=["doc-2"])
        self.assertEqual(hits_kw_doc2[0]["source"], "cooking.pdf")

    def test_flask_api_compatibility(self) -> None:
        client = app.test_client()
        doc = pymupdf.open()
        p1 = doc.new_page()
        p1.insert_textbox(pymupdf.Rect(72, 72, 540, 720), "Page one talks about Flask routes and CORS.")
        p2 = doc.new_page()
        p2.insert_textbox(pymupdf.Rect(72, 72, 540, 720), "Page two explains FAISS cosine similarity search.")
        pdf_bytes = doc.tobytes()
        doc.close()

        with patch.dict(os.environ, {}, clear=True):
            r_up = client.post(
                "/api/upload",
                data={"files": (io.BytesIO(pdf_bytes), "faiss_demo.pdf"), "provider": "extractive"},
                content_type="multipart/form-data",
            )
            self.assertEqual(r_up.status_code, 200, r_up.get_json())
            doc_id = r_up.get_json()["documents"][0]["id"]

            r_ask = client.post(
                "/api/ask",
                json={"question": "Which page explains FAISS cosine similarity?", "provider": "extractive", "top_k": 3},
            )
            self.assertEqual(r_ask.status_code, 200, r_ask.get_json())
            data = r_ask.get_json()
            self.assertEqual(data["sources"][0]["page"], 2)
            self.assertEqual(data["sources"][0]["source"], "faiss_demo.pdf")

            self.assertEqual(client.delete(f"/api/documents/{doc_id}").status_code, 200)
            self.assertEqual(client.post("/api/clear").status_code, 200)


if __name__ == "__main__":
    unittest.main(verbosity=2)
