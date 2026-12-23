"""Unit tests for ai_assistant.py and the full PDF Q&A workflow."""

from __future__ import annotations

import io
import os
import unittest
from unittest.mock import patch

import httpx
import pymupdf

import ai_assistant
from api import app
from pdf_reader import extract_pdf_data
from text_processor import process_pages
from vector_store import VectorStore


def _mock_response(status_code: int, json_body: dict) -> httpx.Response:
    return httpx.Response(status_code=status_code, json=json_body)


def _build_sample_store() -> VectorStore:
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_textbox(
        pymupdf.Rect(72, 72, 540, 720),
        "Company headquarters are located in Bengaluru. Founded in 2021 with 45 engineers.",
    )
    p2 = doc.new_page()
    p2.insert_textbox(
        pymupdf.Rect(72, 72, 540, 720),
        "The annual remote work stipend is 500 dollars per employee for home office equipment.",
    )
    pdf_bytes = doc.tobytes()
    doc.close()

    extracted = extract_pdf_data(pdf_bytes)
    chunks = process_pages(extracted["pages"], source_name="handbook.pdf", chunk_size=500, chunk_overlap=50)
    store = VectorStore()
    store.add_chunks(chunks)
    return store


class TestAIAssistant(unittest.TestCase):
    def test_provider_selection(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(ai_assistant.get_active_chat_provider("auto"), "extractive")
            self.assertEqual(ai_assistant.get_active_chat_provider("gemini"), "extractive")

        with patch.dict(os.environ, {"GEMINI_API_KEY": "g-key", "OPENAI_API_KEY": "o-key"}, clear=True):
            self.assertEqual(ai_assistant.get_active_chat_provider("auto"), "gemini")
            self.assertEqual(ai_assistant.get_active_chat_provider("openai"), "openai")
            self.assertEqual(ai_assistant.get_active_chat_provider("extractive"), "extractive")

    def test_empty_or_invalid_question_raises(self) -> None:
        store = VectorStore()
        for bad in ("", "   ", None):
            with self.assertRaises(ai_assistant.AssistantError):
                ai_assistant.answer_question(bad, store)  # type: ignore[arg-type]
            with self.assertRaises(ai_assistant.AssistantError):
                ai_assistant.generate_answer(bad, [])  # type: ignore[arg-type]

    def test_insufficient_context_skips_llm_call(self) -> None:
        empty_store = VectorStore()
        with patch.dict(os.environ, {"GEMINI_API_KEY": "g-secret"}, clear=True):
            with patch.object(httpx.Client, "post") as mock_post:
                res = ai_assistant.answer_question("What is the refund policy?", empty_store, provider="gemini")
                self.assertEqual(res["answer"], ai_assistant.INSUFFICIENT_INFO_MESSAGE)
                self.assertEqual(res["provider"], "no-context")
                self.assertEqual(res["sources"], [])
                mock_post.assert_not_called()

        # Non-empty store, unrelated question (0 keyword overlap) -> no LLM call wasted
        store = _build_sample_store()
        with patch.dict(os.environ, {"GEMINI_API_KEY": "g-secret"}, clear=True):
            with patch.object(httpx.Client, "post") as mock_post:
                res = ai_assistant.answer_question(
                    "Explain quantum entanglement in superconductors",
                    store,
                    provider="extractive",
                )
                self.assertEqual(res["answer"], ai_assistant.INSUFFICIENT_INFO_MESSAGE)
                self.assertEqual(res["provider"], "no-context")
                mock_post.assert_not_called()

    def test_full_rag_workflow_with_gemini(self) -> None:
        store = _build_sample_store()
        captured: dict = {}

        def fake_post(url: str, headers: dict, json: dict) -> httpx.Response:
            captured["url"] = url
            captured["headers"] = headers
            captured["json"] = json
            return _mock_response(
                200,
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": "Employees receive a 500 dollar annual remote work stipend [1] (p. 2)."
                                    }
                                ]
                            }
                        }
                    ]
                },
            )

        with patch.dict(os.environ, {"GEMINI_API_KEY": "SUPER_SECRET_GEMINI_KEY"}, clear=True):
            with patch("vector_store.embed_query", return_value=None):
                with patch.object(httpx.Client, "post", side_effect=fake_post):
                    result = ai_assistant.answer_question(
                        "What is the remote work stipend?",
                        store,
                        provider="gemini",
                        top_k=3,
                    )

        # Key sent in header, NEVER in URL
        self.assertNotIn("SUPER_SECRET_GEMINI_KEY", captured["url"])
        self.assertEqual(captured["headers"]["x-goog-api-key"], "SUPER_SECRET_GEMINI_KEY")
        self.assertIn("systemInstruction", captured["json"])
        self.assertIn("Page 2", captured["json"]["contents"][0]["parts"][0]["text"])
        self.assertIn("500 dollar", result["answer"])
        self.assertTrue(str(result["provider"]).startswith("gemini:"))
        self.assertEqual(result["sources"][0]["page"], 2)

    def test_openai_appends_page_references_when_missing(self) -> None:
        store = _build_sample_store()
        captured: dict = {}

        def fake_post(url: str, headers: dict, json: dict) -> httpx.Response:
            captured["url"] = url
            captured["headers"] = headers
            captured["json"] = json
            return _mock_response(
                200,
                {
                    "choices": [
                        {"message": {"content": "The company headquarters are in Bengaluru."}}
                    ]
                },
            )

        with patch.dict(os.environ, {"OPENAI_API_KEY": "SUPER_SECRET_OPENAI_KEY"}, clear=True):
            with patch("vector_store.embed_query", return_value=None):
                with patch.object(httpx.Client, "post", side_effect=fake_post):
                    result = ai_assistant.answer_question(
                        "Where are the company headquarters?",
                        store,
                        provider="openai",
                        top_k=2,
                    )

        self.assertEqual(captured["headers"]["Authorization"], "Bearer SUPER_SECRET_OPENAI_KEY")
        self.assertEqual(captured["json"]["messages"][0]["role"], "system")
        self.assertIn("handbook.pdf (p. 1)", result["answer"])
        self.assertTrue(str(result["provider"]).startswith("openai:"))

    def test_errors_and_secret_redaction(self) -> None:
        sources = [{"source": "handbook.pdf", "page": 1, "score": 1.0, "text": "Bengaluru office."}]
        secret = "sk-TOP-SECRET-KEY-987654"

        with patch.dict(os.environ, {"OPENAI_API_KEY": secret}, clear=True):
            # 401 invalid API key
            with patch.object(
                httpx.Client,
                "post",
                return_value=_mock_response(401, {"error": {"message": f"Invalid key {secret}"}}),
            ):
                with self.assertRaises(ai_assistant.AssistantError) as ctx:
                    ai_assistant.generate_answer("Where is the office?", sources, provider="openai")
                self.assertIn("Invalid or unauthorized", str(ctx.exception))
                self.assertNotIn(secret, str(ctx.exception))

            # 429 rate limit
            with patch.object(
                httpx.Client,
                "post",
                return_value=_mock_response(429, {"error": {"message": "Rate limit exceeded"}}),
            ):
                with self.assertRaisesRegex(ai_assistant.AssistantError, "rate limit"):
                    ai_assistant.generate_answer("Where is the office?", sources, provider="openai")

            # 500 error that echoes secret key -> must redact!
            with patch.object(
                httpx.Client,
                "post",
                return_value=_mock_response(500, {"error": {"message": f"Server saw {secret}"}}),
            ):
                with self.assertRaises(ai_assistant.AssistantError) as ctx500:
                    ai_assistant.generate_answer("Where is the office?", sources, provider="openai")
                self.assertNotIn(secret, str(ctx500.exception))
                self.assertIn("[REDACTED]", str(ctx500.exception))

            # Network timeout
            with patch.object(httpx.Client, "post", side_effect=httpx.TimeoutException("timeout")):
                with self.assertRaisesRegex(ai_assistant.AssistantError, "timed out"):
                    ai_assistant.generate_answer("Where is the office?", sources, provider="openai")

            # Network disconnect
            with patch.object(httpx.Client, "post", side_effect=httpx.ConnectError(f"failed with {secret}")):
                with self.assertRaises(ai_assistant.AssistantError) as ctx_net:
                    ai_assistant.generate_answer("Where is the office?", sources, provider="openai")
                self.assertIn("Network error", str(ctx_net.exception))
                self.assertNotIn(secret, str(ctx_net.exception))

            # Empty choices response
            with patch.object(httpx.Client, "post", return_value=_mock_response(200, {"choices": []})):
                with self.assertRaisesRegex(ai_assistant.AssistantError, "no answer choices"):
                    ai_assistant.generate_answer("Where is the office?", sources, provider="openai")

    def test_extractive_fallback_messages(self) -> None:
        sources = [{"source": "handbook.pdf", "page": 2, "score": 1.5, "text": "Annual stipend is 500 USD."}]

        # Case 1: No API key configured -> tells user to add key in .env
        with patch.dict(os.environ, {}, clear=True):
            msg, mode = ai_assistant.generate_answer("What is the stipend?", sources, provider="extractive")
            self.assertEqual(mode, "extractive-keyword")
            self.assertIn("No AI API key is configured yet", msg)
            self.assertIn(".env", msg)

        # Case 2: API key IS configured, fallback called without explicit reason (matches api.py error fallback)
        with patch.dict(os.environ, {"GEMINI_API_KEY": "g-secret-key"}, clear=True):
            msg, mode = ai_assistant.generate_answer("What is the stipend?", sources, provider="extractive")
            self.assertEqual(mode, "extractive-keyword")
            self.assertNotIn("No AI API key is configured yet", msg)
            self.assertIn("temporarily unavailable", msg)
            self.assertIn("extractive fallback", msg)
            self.assertIn("Your API key is configured", msg)

        # Case 3: API key IS configured, explicit fallback_reason provided (with secret redaction)
        with patch.dict(os.environ, {"GEMINI_API_KEY": "g-secret-key"}, clear=True):
            msg, mode = ai_assistant.generate_answer(
                "What is the stipend?",
                sources,
                provider="extractive",
                fallback_reason="Gemini timed out with g-secret-key",
            )
            self.assertEqual(mode, "extractive-keyword")
            self.assertNotIn("No AI API key is configured yet", msg)
            self.assertNotIn("g-secret-key", msg)
            self.assertIn("[REDACTED]", msg)
            self.assertIn("temporarily unavailable", msg)

        # Case 4: AI Knowledge fallback with NO sources and explicit error reason
        # must NOT claim "The uploaded PDF does not contain enough information..."
        with patch.dict(os.environ, {"GEMINI_API_KEY": "g-secret-key"}, clear=True):
            msg, mode = ai_assistant.generate_answer(
                "What is AI?",
                [],
                provider="extractive",
                fallback_reason="Gemini API error (HTTP 503): high demand",
                mode="ai_knowledge",
            )
            self.assertEqual(mode, "extractive-keyword")
            self.assertNotIn("does not contain enough information", msg)
            self.assertIn("temporarily unavailable", msg)
            self.assertIn("HTTP 503", msg)

    def test_pdf_only_and_ai_knowledge_modes(self) -> None:
        # Build a question-paper PDF with MCQs and NO answers
        doc = pymupdf.open()
        p = doc.new_page()
        p.insert_textbox(
            pymupdf.Rect(72, 72, 540, 720),
            "Part A - Multiple Choice Questions:\n"
            "1. Which data structure uses FIFO order? A) Stack B) Queue C) Tree D) Graph",
        )
        q_pdf = doc.tobytes()
        doc.close()

        extracted = extract_pdf_data(q_pdf)
        chunks = process_pages(extracted["pages"], source_name="exam.pdf", chunk_size=500, chunk_overlap=50)
        q_store = VectorStore()
        q_store.add_chunks(chunks)

        # Invalid mode raises AssistantError
        with self.assertRaises(ai_assistant.AssistantError):
            ai_assistant.normalize_answer_mode("magic_mode")

        # 1. PDF-only mode refuses when PDF has no answer and sends strict system instruction
        with patch.dict(os.environ, {"GEMINI_API_KEY": "g-key"}, clear=True):
            with patch("vector_store.embed_query", return_value=None):
                with patch.object(
                    httpx.Client,
                    "post",
                    return_value=_mock_response(
                        200,
                        {
                            "candidates": [
                                {
                                    "content": {
                                        "parts": [{"text": ai_assistant.INSUFFICIENT_INFO_MESSAGE}]
                                    }
                                }
                            ]
                        },
                    ),
                ) as mock_post:
                    pdf_res = ai_assistant.answer_question(
                        "What is the answer to the FIFO data structure question?",
                        q_store,
                        provider="gemini",
                        mode="pdf_only",
                    )
                    self.assertEqual(pdf_res["mode"], "pdf_only")
                    self.assertIsNone(pdf_res["disclaimer"])
                    self.assertEqual(pdf_res["answer"], ai_assistant.INSUFFICIENT_INFO_MESSAGE)
                    sent_sys = mock_post.call_args.kwargs["json"]["systemInstruction"]["parts"][0]["text"]
                    self.assertIn("ONLY using the numbered PDF EXCERPTS", sent_sys)

        # 2. AI Knowledge mode solves the MCQ, sets disclaimer label, and does NOT add fake [1] PDF citations
        with patch.dict(os.environ, {"GEMINI_API_KEY": "g-key"}, clear=True):
            with patch("vector_store.embed_query", return_value=None):
                with patch.object(
                    httpx.Client,
                    "post",
                    return_value=_mock_response(
                        200,
                        {
                            "candidates": [
                                {
                                    "content": {
                                        "parts": [
                                            {
                                                "text": "Correct answer: B) Queue. FIFO means First In, First Out."
                                            }
                                        ]
                                    }
                                }
                            ]
                        },
                    ),
                ) as mock_post:
                    ai_res = ai_assistant.answer_question(
                        "Give me the answer to question 1 and explain simply.",
                        q_store,
                        provider="gemini",
                        mode="ai_knowledge",
                    )
                    self.assertEqual(ai_res["mode"], "ai_knowledge")
                    self.assertEqual(ai_res["disclaimer"], ai_assistant.AI_KNOWLEDGE_LABEL)
                    self.assertIn("B) Queue", ai_res["answer"])
                    self.assertNotIn("**Sources:**", ai_res["answer"])
                    sent_sys = mock_post.call_args.kwargs["json"]["systemInstruction"]["parts"][0]["text"]
                    self.assertIn("general knowledge", sent_sys)

        # 3. AI Knowledge mode with NO API key gives clear setup message
        with patch.dict(os.environ, {}, clear=True):
            msg, mode_label = ai_assistant.generate_answer(
                "Solve question 1",
                [],
                provider="auto",
                mode="ai_knowledge",
            )
            self.assertEqual(mode_label, "extractive-keyword")
            self.assertIn("AI Knowledge Mode requires a Gemini or OpenAI API key", msg)

        # 4. Flask /api/ask supports both modes, rejects invalid mode, and allows AI mode with no PDF uploaded
        client = app.test_client()
        client.post("/api/clear")

        r_bad_mode = client.post("/api/ask", json={"question": "Hi", "mode": "unknown"})
        self.assertEqual(r_bad_mode.status_code, 400)

        # PDF-only mode requires a PDF
        r_no_pdf = client.post("/api/ask", json={"question": "Hi", "mode": "pdf_only"})
        self.assertEqual(r_no_pdf.status_code, 400)

        # AI Knowledge mode works even with zero PDFs uploaded and does NOT ask to upload a PDF
        with patch.dict(os.environ, {"GEMINI_API_KEY": "g-key"}, clear=True):
            with patch.object(
                httpx.Client,
                "post",
                return_value=_mock_response(
                    200,
                    {"candidates": [{"content": {"parts": [{"text": "A queue uses FIFO order."}]}}]},
                ),
            ) as mock_post:
                r_ai_no_pdf = client.post(
                    "/api/ask",
                    json={"question": "What is a queue?", "provider": "gemini", "mode": "ai_knowledge"},
                )
                self.assertEqual(r_ai_no_pdf.status_code, 200)
                body = r_ai_no_pdf.get_json()
                self.assertEqual(body["mode"], "ai_knowledge")
                self.assertEqual(body["disclaimer"], ai_assistant.AI_KNOWLEDGE_LABEL)
                self.assertEqual(body["sources"], [])
                self.assertEqual(body["assistant_message"]["disclaimer"], ai_assistant.AI_KNOWLEDGE_LABEL)
                no_pdf_sys = mock_post.call_args.kwargs["json"]["systemInstruction"]["parts"][0]["text"]
                self.assertIn("Do NOT ask the user to upload a PDF", no_pdf_sys)

        client.post("/api/clear")

    def test_flask_api_routes_intact(self) -> None:
        client = app.test_client()
        doc = pymupdf.open()
        p = doc.new_page()
        p.insert_textbox(pymupdf.Rect(72, 72, 540, 720), "Project launch date is December 15, 2026.")
        pdf_bytes = doc.tobytes()
        doc.close()

        with patch.dict(os.environ, {}, clear=True):
            r_up = client.post(
                "/api/upload",
                data={"files": (io.BytesIO(pdf_bytes), "launch.pdf"), "provider": "extractive"},
                content_type="multipart/form-data",
            )
            self.assertEqual(r_up.status_code, 200)

            r_ok = client.post(
                "/api/ask",
                json={"question": "When is the project launch date?", "provider": "extractive"},
            )
            self.assertEqual(r_ok.status_code, 200)
            self.assertIn("December 15, 2026", r_ok.get_json()["answer"])

            r_miss = client.post(
                "/api/ask",
                json={"question": "What is the CEO favorite pizza topping?", "provider": "extractive"},
            )
            self.assertEqual(r_miss.status_code, 200)
            self.assertEqual(r_miss.get_json()["answer"], ai_assistant.INSUFFICIENT_INFO_MESSAGE)

            self.assertEqual(client.post("/api/clear").status_code, 200)


if __name__ == "__main__":
    unittest.main(verbosity=2)
