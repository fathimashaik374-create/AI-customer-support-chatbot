"""End-to-end Chatbot Orchestrator combining NLP, Intent Classification, RAG, Memory, and Escalation."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from src.config import get_settings
from src.database import DatabaseManager
from src.document_loader import load_directory_documents
from src.intent_classifier import IntentClassifier
from src.rag_pipeline import RAGPipeline
from src.ticket_management import TicketManager, should_offer_escalation


class CustomerSupportChatbot:
    """Coordinates intent detection, knowledge retrieval, grounded response generation, and persistence."""

    def __init__(
        self,
        db_manager: Optional[DatabaseManager] = None,
        intent_classifier: Optional[IntentClassifier] = None,
        rag_pipeline: Optional[RAGPipeline] = None,
    ) -> None:
        self.settings = get_settings()
        self.db = db_manager or DatabaseManager()
        self.intent_classifier = intent_classifier or IntentClassifier()
        self.rag = rag_pipeline or RAGPipeline()
        self.tickets = TicketManager(self.db)
        self._sync_initial_knowledge_docs()

    def _sync_initial_knowledge_docs(self) -> None:
        """Register knowledge base files in the Knowledge_Documents table on startup."""
        docs = load_directory_documents(self.settings.knowledge_base_dir)
        for doc in docs:
            self.db.upsert_knowledge_document(
                filename=doc.filename,
                file_type=doc.file_type,
                file_size_bytes=doc.file_size_bytes,
                chunk_count=len(doc.chunks),
                content_hash=doc.content_hash,
                uploaded_by="seed",
            )

    def handle_message(
        self,
        session_token: str,
        user_message: str,
        conversation_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Process a customer message end-to-end and persist both turns."""
        start_time = time.perf_counter()
        cleaned_input = user_message.strip()
        if not cleaned_input:
            raise ValueError("Message cannot be empty.")

        user = self.db.get_or_create_user(session_token=session_token)

        # Resolve or create conversation
        conv = self.db.get_conversation(conversation_id) if conversation_id else None
        if conv is None or conv.user_id != user.id:
            conv = self.db.create_conversation(user_id=user.id)
        conv_id = conv.id

        # Fetch prior messages for conversation memory before inserting current turn
        history_records = self.db.get_conversation_messages(conv_id)
        chat_history = [
            {"role": m["role"], "content": m["content"]}
            for m in history_records
            if m["role"] in {"user", "assistant"}
        ]

        # 1. NLP preprocessing + Intent Classification
        prediction = self.intent_classifier.predict(cleaned_input)

        # Save user message
        user_msg_row = self.db.add_message(
            conversation_id=conv_id,
            role="user",
            content=cleaned_input,
            intent=prediction.intent,
            intent_confidence=prediction.confidence,
        )
        self.db.update_conversation_title_if_default(conv_id, cleaned_input)

        # 2. Route greeting vs policy/support retrieval
        sources_payload: List[Dict[str, Any]] = []
        if prediction.intent == "greeting" and prediction.confidence >= 0.55 and len(cleaned_input.split()) <= 8:
            answer_text = (
                "Hello! Welcome to NovaMart Support. I can help you with order tracking, "
                "returns and refunds, shipping times, payment methods, product details, and "
                "account questions (based on our sample knowledge base). How can I assist you today?"
            )
            grounded = True
            llm_mode = "rule_greeting"
            escalate = False
        else:
            rag_result = self.rag.answer(
                query=cleaned_input,
                conversation_history=chat_history,
                top_k=4,
            )
            sources_payload = [
                {
                    "source": c.source,
                    "chunk_index": c.chunk_index,
                    "score": c.score,
                    "excerpt": c.text[:220] + ("..." if len(c.text) > 220 else ""),
                }
                for c in rag_result.retrieved_chunks
            ]
            grounded = rag_result.grounded
            llm_mode = rag_result.llm_mode
            answer_text = rag_result.answer

            escalate = should_offer_escalation(
                user_text=cleaned_input,
                intent=prediction.intent,
                intent_confidence=prediction.confidence,
                rag_grounded=grounded,
            )
            if escalate and "ticket" not in answer_text.lower():
                answer_text += (
                    "\n\nIf you would like a human support specialist to review this, "
                    "please use the **Create Support Ticket** option below so your request "
                    "is logged with a ticket ID for follow-up."
                )

        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

        assistant_msg_row = self.db.add_message(
            conversation_id=conv_id,
            role="assistant",
            content=answer_text,
            intent=prediction.intent,
            intent_confidence=prediction.confidence,
            grounded=grounded,
            escalated=escalate,
            response_time_ms=elapsed_ms,
            sources=sources_payload,
        )

        return {
            "conversation_id": conv_id,
            "user_message_id": user_msg_row.id,
            "assistant_message_id": assistant_msg_row.id,
            "reply": answer_text,
            "intent": prediction.intent,
            "intent_display_name": prediction.display_name,
            "intent_confidence": prediction.confidence,
            "top_intents": prediction.top_intents,
            "keywords": prediction.preprocessed.get("keywords", []),
            "grounded": grounded,
            "should_escalate": escalate,
            "llm_mode": llm_mode,
            "embedding_backend": self.rag.embedding_backend,
            "response_time_ms": elapsed_ms,
            "sources": sources_payload,
            "timestamp": assistant_msg_row.created_at.isoformat(),
        }
