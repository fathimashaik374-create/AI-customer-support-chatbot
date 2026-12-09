"""Automated unit and integration tests for all core chatbot modules and FastAPI API."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from docx import Document as DocxDocument
from fastapi.testclient import TestClient

from src.chatbot import CustomerSupportChatbot
from src.database import DatabaseManager
from src.document_loader import DocumentValidationError, load_document_from_bytes
from src.intent_classifier import IntentClassifier
from src.preprocessing import TextPreprocessor
from src.rag_pipeline import RAGPipeline


@pytest.fixture()
def isolated_bot(tmp_path: Path):
    """Create an isolated Chatbot instance using a temporary SQLite DB and FAISS store."""
    db = DatabaseManager(database_url=f"sqlite:///{tmp_path / 'test_support.db'}")
    classifier = IntentClassifier(model_dir=tmp_path / "models", use_spacy=False)
    kb_dir = tmp_path / "kb"
    kb_dir.mkdir(parents=True, exist_ok=True)
    # Copy sample knowledge base docs
    src_kb = Path(__file__).resolve().parent.parent / "data" / "knowledge_base"
    for f in src_kb.glob("*.txt"):
        (kb_dir / f.name).write_bytes(f.read_bytes())

    rag = RAGPipeline(
        vector_store_dir=tmp_path / "faiss",
        knowledge_base_dir=kb_dir,
    )
    bot = CustomerSupportChatbot(
        db_manager=db,
        intent_classifier=classifier,
        rag_pipeline=rag,
    )
    yield bot
    db.close()


def test_nlp_preprocessing_cleans_and_preserves_negation():
    prep = TextPreprocessor(use_spacy=False)
    out = prep.process("<b>Hello!</b> My package hasn't arrived yet! https://example.com")
    assert "<b>" not in out.cleaned_text
    assert "http" not in out.cleaned_text
    assert "not" in out.normalized_tokens
    assert len(out.sentences) >= 1
    assert len(out.keywords) > 0


def test_intent_classifier_trains_and_predicts(tmp_path: Path):
    clf = IntentClassifier(model_dir=tmp_path / "models", use_spacy=False)
    assert clf.evaluation_report is not None
    assert clf.evaluation_report["best_test_f1_macro"] > 0.70

    pred_return = clf.predict("What is your return policy?")
    assert pred_return.intent == "refund_request"
    assert pred_return.confidence > 0.25

    pred_track = clf.predict("How can I track my order?")
    assert pred_track.intent == "order_tracking"


def test_document_loader_validation_and_docx_extraction():
    # Reject invalid extension
    with pytest.raises(DocumentValidationError):
        load_document_from_bytes("malware.exe", b"MZ1234")

    # Reject fake PDF header
    with pytest.raises(DocumentValidationError):
        load_document_from_bytes("fake.pdf", b"not actually a pdf")

    # Valid DOCX extraction
    doc = DocxDocument()
    doc.add_paragraph("NovaMart VIP members get free express shipping on orders over $100.")
    buf = io.BytesIO()
    doc.save(buf)
    loaded = load_document_from_bytes("vip_policy.docx", buf.getvalue())
    assert loaded.file_type == "docx"
    assert len(loaded.chunks) >= 1
    assert "VIP members" in loaded.chunks[0].text


def test_chatbot_conversation_memory_feedback_and_tickets(isolated_bot: CustomerSupportChatbot):
    # 1. Policy question
    res1 = isolated_bot.handle_message("sess-user-1", "What is your return policy?")
    assert res1["grounded"] is True
    assert "30" in res1["reply"] or "return" in res1["reply"].lower()
    conv_id = res1["conversation_id"]

    # 2. Out-of-scope question triggers escalation suggestion without hallucinating
    res2 = isolated_bot.handle_message(
        "sess-user-1",
        "What is the weather in Antarctica today?",
        conversation_id=conv_id,
    )
    assert res2["grounded"] is False
    assert res2["should_escalate"] is True

    # 3. Conversation history persisted
    msgs = isolated_bot.db.get_conversation_messages(conv_id)
    assert len(msgs) == 4

    # 4. Feedback saved and reflected in analytics
    fb = isolated_bot.db.save_feedback(res1["assistant_message_id"], "positive", "Clear policy!")
    assert fb["rating"] == "positive"

    # 5. Ticket creation & update
    ticket = isolated_bot.tickets.create_ticket(
        session_token="sess-user-1",
        customer_name="Jane Doe",
        customer_email="jane@example.com",
        subject="Missing package inquiry",
        description="Tracking has not updated for 5 business days on order #1024.",
        conversation_id=conv_id,
        intent="delivery_issues",
        priority="high",
    )
    assert ticket["ticket_code"].startswith("TKT-")
    assert ticket["status"] == "open"

    updated = isolated_bot.tickets.update_ticket_status(
        ticket["ticket_code"], "resolved", "Issued replacement shipment."
    )
    assert updated["status"] == "resolved"

    analytics = isolated_bot.db.get_analytics_summary()
    assert analytics["total_conversations"] == 1
    assert analytics["total_questions"] == 2
    assert analytics["csat_score_pct"] == 100.0
    assert analytics["total_tickets"] == 1


def test_fastapi_endpoints_integration(isolated_bot: CustomerSupportChatbot, monkeypatch):
    import backend.main as backend_main

    monkeypatch.setattr(backend_main, "_chatbot_instance", isolated_bot)
    client = TestClient(backend_main.app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    chat_res = client.post(
        "/api/chat",
        json={"session_token": "api-sess-1", "message": "What payment methods are supported?"},
    )
    assert chat_res.status_code == 200
    body = chat_res.json()
    assert body["grounded"] is True
    assert "reply" in body

    fb_res = client.post(
        "/api/feedback",
        json={"message_id": body["assistant_message_id"], "rating": "positive"},
    )
    assert fb_res.status_code == 200

    tkt_res = client.post(
        "/api/tickets",
        json={
            "session_token": "api-sess-1",
            "conversation_id": body["conversation_id"],
            "customer_name": "Alex Smith",
            "customer_email": "alex@example.com",
            "subject": "Billing question",
            "description": "Need an itemized invoice for order #5512.",
            "priority": "medium",
        },
    )
    assert tkt_res.status_code == 200
    assert tkt_res.json()["ticket_code"].startswith("TKT-")

    analytics_res = client.get("/api/admin/analytics")
    assert analytics_res.status_code == 200
    assert analytics_res.json()["total_questions"] >= 1
