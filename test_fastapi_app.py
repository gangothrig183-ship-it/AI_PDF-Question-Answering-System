"""Automated tests for the unified FastAPI backend, persistence, CORS, and error handling."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
import pymupdf
from fastapi.testclient import TestClient

from app.main import BackendState, app


def _make_pdf(pages: list[str | None]) -> bytes:
    doc = pymupdf.open()
    for content in pages:
        page = doc.new_page()
        if content:
            page.insert_textbox(pymupdf.Rect(72, 72, 540, 720), content)
    data = doc.tobytes()
    doc.close()
    return data


def _make_encrypted_pdf() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Encrypted text")
    data = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="o", user_pw="u")
    doc.close()
    return data


class TestFastAPIBackend(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.tmp.name) / "data"
        self.chat_db = self.data_dir / "chat_history.db"
        app.state.ctx = BackendState(data_dir=self.data_dir, chat_db_path=self.chat_db)
        self.client = TestClient(app)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_health_and_cors_headers(self) -> None:
        resp = self.client.get("/api/health", headers={"Origin": "http://localhost:5173"})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["backend"], "fastapi")
        self.assertTrue(body["faiss_enabled"])
        self.assertEqual(resp.headers.get("access-control-allow-origin"), "http://localhost:5173")

    def test_production_cors_parser_strips_slashes_and_excludes_localhost(self) -> None:
        from app.main import _allowed_origin_regex, _allowed_origins

        with patch.dict(
            os.environ,
            {
                "ALLOWED_ORIGINS": " https://my-app.vercel.app/ , https://custom.example.com ",
                "ALLOWED_ORIGIN_REGEX": r"https://.*\.vercel\.app",
            },
            clear=False,
        ):
            self.assertEqual(
                _allowed_origins(),
                ["https://my-app.vercel.app", "https://custom.example.com"],
            )
            self.assertEqual(_allowed_origin_regex(), r"https://.*\.vercel\.app")

    def test_invalid_empty_scanned_corrupt_and_encrypted_pdfs(self) -> None:
        cases = [
            ("empty.pdf", b""),
            ("fake.pdf", b"not a real pdf"),
            ("corrupt.pdf", b"%PDF-1.4\ncorrupted-body"),
            ("scanned.pdf", _make_pdf([None, None])),
            ("locked.pdf", _make_encrypted_pdf()),
        ]
        for filename, blob in cases:
            with self.subTest(filename=filename):
                resp = self.client.post(
                    "/api/upload",
                    files={"files": (filename, blob, "application/pdf")},
                    data={"provider": "extractive"},
                )
                self.assertEqual(resp.status_code, 400)
                self.assertTrue(resp.json().get("error"))

    def test_upload_rag_faiss_persistence_and_sessions_across_restart(self) -> None:
        pdf_bytes = _make_pdf(
            [
                "Page 1 overview: Orion Systems was founded in 2020 in Chennai.",
                None,  # intentional blank/scanned page 2
                "Page 3 specs: The Orion core engine processes 450 documents per minute using FAISS.",
            ]
        )

        real_post = httpx.Client.post

        def fake_gemini_post(self_client: httpx.Client, url: str, *args, **kwargs) -> httpx.Response:
            if "generativelanguage.googleapis.com" not in str(url):
                return real_post(self_client, url, *args, **kwargs)
            payload = kwargs.get("json") or {}
            if "batchEmbedContents" in str(url):
                vecs = []
                for req in payload["requests"]:
                    text = req["content"]["parts"][0]["text"].lower()
                    if "chennai" in text or "founded" in text:
                        vecs.append({"values": [0.98, 0.08]})
                    else:
                        vecs.append({"values": [0.08, 0.98]})
                return httpx.Response(200, json={"embeddings": vecs})
            if "generateContent" in str(url):
                return httpx.Response(
                    200,
                    json={
                        "candidates": [
                            {
                                "content": {
                                    "parts": [
                                        {
                                            "text": "The Orion core engine processes 450 documents per minute [1, p. 3]."
                                        }
                                    ]
                                }
                            }
                        ]
                    },
                )
            raise AssertionError(f"Unexpected URL: {url}")

        with patch.dict(os.environ, {"GEMINI_API_KEY": "FAKE_FASTAPI_TEST_KEY"}, clear=True):
            with patch.object(httpx.Client, "post", autospec=True, side_effect=fake_gemini_post):
                r_up = self.client.post(
                    "/api/upload",
                    files={"files": ("orion_spec.pdf", pdf_bytes, "application/pdf")},
                    data={"provider": "gemini"},
                )
                self.assertEqual(r_up.status_code, 200, r_up.text)
                doc = r_up.json()["documents"][0]
                doc_id = doc["id"]
                self.assertEqual(doc["total_pages"], 3)
                self.assertEqual(doc["pages_with_text"], 2)
                self.assertEqual(doc["empty_pages"], [2])
                self.assertTrue(doc["embedded"])
                self.assertTrue((self.data_dir / "faiss.index").exists())
                self.assertTrue((self.data_dir / "documents.db").exists())
                self.assertTrue((self.data_dir / "uploads" / f"{doc_id}.pdf").exists())

                # Stream PDF file route
                r_file = self.client.get(f"/api/documents/{doc_id}/file")
                self.assertEqual(r_file.status_code, 200)
                self.assertEqual(r_file.headers["content-type"], "application/pdf")

                # Semantic FAISS ask targeting page 3
                r_ask = self.client.post(
                    "/api/ask",
                    json={
                        "question": "How fast does the Orion core engine process documents?",
                        "provider": "gemini",
                        "mode": "pdf_only",
                        "doc_ids": [doc_id],
                    },
                )
                self.assertEqual(r_ask.status_code, 200, r_ask.text)
                ans = r_ask.json()
                self.assertEqual(ans["retrieval"], "semantic")
                self.assertEqual(ans["sources"][0]["page"], 3)
                self.assertEqual(ans["target_docs"], ["orion_spec.pdf"])
                self.assertIn("450 documents", ans["answer"])
                session_id = ans["session_id"]

            # Simulate FULL backend restart by building a brand-new BackendState pointing at same disk dir!
            restarted = BackendState(data_dir=self.data_dir, chat_db_path=self.chat_db)
            app.state.ctx = restarted
            self.assertEqual(len(restarted.doc_store.list_documents()), 1)
            self.assertEqual(len(restarted.vector_store.items), 2)
            self.assertEqual(restarted.vector_store.embed_model, "gemini:gemini-embedding-001")

            r_docs = self.client.get("/api/documents")
            self.assertEqual(r_docs.status_code, 200)
            self.assertEqual(r_docs.json()["documents"][0]["id"], doc_id)

            r_sess = self.client.get(f"/api/sessions/{session_id}")
            self.assertEqual(r_sess.status_code, 200)
            self.assertEqual(len(r_sess.json()["messages"]), 2)
            self.assertEqual(r_sess.json()["messages"][1]["sources"][0]["page"], 3)

            # API error handling with secret redaction
            def fake_401(self_client: httpx.Client, url: str, *args, **kwargs) -> httpx.Response:
                if "generativelanguage.googleapis.com" not in str(url):
                    return real_post(self_client, url, *args, **kwargs)
                return httpx.Response(
                    401, json={"error": {"message": "Bad key FAKE_FASTAPI_TEST_KEY"}}
                )

            with patch.object(httpx.Client, "post", autospec=True, side_effect=fake_401):
                r_err = self.client.post(
                    "/api/ask",
                    json={"question": "Where was Orion founded?", "provider": "gemini", "mode": "pdf_only"},
                )
                self.assertEqual(r_err.status_code, 200)
                err_body = r_err.json()
                self.assertTrue(err_body["warning"])
                self.assertNotIn("FAKE_FASTAPI_TEST_KEY", str(err_body))

            # New session preserves old session
            r_new = self.client.post("/api/sessions", json={"title": "Second Chat"})
            self.assertEqual(r_new.status_code, 201)
            self.assertEqual(len(self.client.get("/api/sessions").json()["sessions"]), 1)

            # Delete document removes file + chunks
            self.assertEqual(self.client.delete(f"/api/documents/{doc_id}").status_code, 200)
            self.assertEqual(self.client.get("/api/documents").json()["documents"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
