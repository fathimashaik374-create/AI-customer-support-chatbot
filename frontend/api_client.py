"""API client adapter for Streamlit frontend (FastAPI HTTP with optional local fallback)."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import requests

from src.config import get_settings


class BackendClient:
    """Communicates with FastAPI backend or falls back to local Python engine if configured."""

    def __init__(self, base_url: Optional[str] = None, allow_local_fallback: bool = True) -> None:
        settings = get_settings()
        self.base_url = (base_url or settings.backend_url).rstrip("/")
        self.allow_local_fallback = allow_local_fallback
        self._local_bot = None
        self.admin_api_key = settings.admin_api_key

    def _headers(self) -> Dict[str, str]:
        headers: Dict[str, str] = {}
        if self.admin_api_key and self.admin_api_key != "change-me-admin-key":
            headers["X-Admin-Key"] = self.admin_api_key
        return headers

    def _get_local_bot(self):
        if self._local_bot is None:
            from src.chatbot import CustomerSupportChatbot

            self._local_bot = CustomerSupportChatbot()
        return self._local_bot

    def is_backend_online(self) -> bool:
        if os.getenv("FORCE_LOCAL_ENGINE", "").lower() == "true":
            return False
        try:
            resp = requests.get(f"{self.base_url}/health", timeout=2.5)
            return resp.status_code == 200
        except Exception:
            return False

    def health(self) -> Dict[str, Any]:
        if self.is_backend_online():
            resp = requests.get(f"{self.base_url}/health", timeout=5)
            resp.raise_for_status()
            data = resp.json()
            data["mode"] = "fastapi"
            return data
        if not self.allow_local_fallback:
            raise ConnectionError("FastAPI backend is offline.")
        bot = self._get_local_bot()
        report = bot.intent_classifier.evaluation_report or {}
        return {
            "status": "ok",
            "mode": "embedded",
            "embedding_backend": bot.rag.embedding_backend,
            "indexed_chunks": len(bot.rag.chunks),
            "best_intent_model": report.get("best_model"),
            "llm_configured": bool(bot.settings.openai_api_key),
        }

    def send_chat(
        self, session_token: str, message: str, conversation_id: Optional[int] = None
    ) -> Dict[str, Any]:
        if self.is_backend_online():
            resp = requests.post(
                f"{self.base_url}/api/chat",
                json={
                    "session_token": session_token,
                    "message": message,
                    "conversation_id": conversation_id,
                },
                timeout=30,
            )
            resp.raise_for_status()
            return resp.json()
        if not self.allow_local_fallback:
            raise ConnectionError("FastAPI backend is offline.")
        return self._get_local_bot().handle_message(
            session_token=session_token,
            user_message=message,
            conversation_id=conversation_id,
        )

    def list_conversations(self, session_token: str) -> List[Dict[str, Any]]:
        if self.is_backend_online():
            resp = requests.get(
                f"{self.base_url}/api/conversations",
                params={"session_token": session_token},
                timeout=5,
            )
            resp.raise_for_status()
            return resp.json()
        return self._get_local_bot().db.list_user_conversations(session_token=session_token)

    def create_conversation(self, session_token: str, title: str = "New Support Conversation") -> Dict[str, Any]:
        if self.is_backend_online():
            resp = requests.post(
                f"{self.base_url}/api/conversations",
                json={"session_token": session_token, "title": title},
                timeout=5,
            )
            resp.raise_for_status()
            return resp.json()
        bot = self._get_local_bot()
        user = bot.db.get_or_create_user(session_token=session_token)
        conv = bot.db.create_conversation(user_id=user.id, title=title)
        return {"id": conv.id, "title": conv.title, "status": conv.status}

    def get_messages(self, conversation_id: int) -> List[Dict[str, Any]]:
        if self.is_backend_online():
            resp = requests.get(
                f"{self.base_url}/api/conversations/{conversation_id}/messages",
                timeout=5,
            )
            resp.raise_for_status()
            return resp.json()
        return self._get_local_bot().db.get_conversation_messages(conversation_id)

    def submit_feedback(
        self, message_id: int, rating: str, comment: Optional[str] = None
    ) -> Dict[str, Any]:
        if self.is_backend_online():
            resp = requests.post(
                f"{self.base_url}/api/feedback",
                json={"message_id": message_id, "rating": rating, "comment": comment},
                timeout=5,
            )
            resp.raise_for_status()
            return resp.json()
        return self._get_local_bot().db.save_feedback(
            message_id=message_id, rating=rating, comment=comment
        )

    def create_ticket(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if self.is_backend_online():
            resp = requests.post(
                f"{self.base_url}/api/tickets",
                json=payload,
                timeout=10,
            )
            resp.raise_for_status()
            return resp.json()
        return self._get_local_bot().tickets.create_ticket(**payload)

    def list_tickets(
        self, status: Optional[str] = None, session_token: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        if self.is_backend_online():
            params: Dict[str, Any] = {}
            if status:
                params["status"] = status
            if session_token:
                params["session_token"] = session_token
            resp = requests.get(f"{self.base_url}/api/tickets", params=params, timeout=5)
            resp.raise_for_status()
            return resp.json()
        return self._get_local_bot().tickets.list_tickets(status=status, session_token=session_token)

    def update_ticket(
        self, ticket_code: str, status: str, resolution_notes: Optional[str] = None
    ) -> Dict[str, Any]:
        if self.is_backend_online():
            resp = requests.patch(
                f"{self.base_url}/api/tickets/{ticket_code}",
                json={"status": status, "resolution_notes": resolution_notes},
                headers=self._headers(),
                timeout=10,
            )
            resp.raise_for_status()
            return resp.json()
        return self._get_local_bot().tickets.update_ticket_status(
            ticket_code=ticket_code, status=status, resolution_notes=resolution_notes
        )

    def upload_document(self, filename: str, data: bytes) -> Dict[str, Any]:
        if self.is_backend_online():
            resp = requests.post(
                f"{self.base_url}/api/documents/upload",
                files={"file": (filename, data)},
                headers=self._headers(),
                timeout=60,
            )
            resp.raise_for_status()
            return resp.json()
        bot = self._get_local_bot()
        loaded = bot.rag.add_document_bytes(filename, data)
        record = bot.db.upsert_knowledge_document(
            filename=loaded.filename,
            file_type=loaded.file_type,
            file_size_bytes=loaded.file_size_bytes,
            chunk_count=len(loaded.chunks),
            content_hash=loaded.content_hash,
            uploaded_by="admin",
        )
        return {
            "status": "indexed",
            "id": record.id,
            "filename": loaded.filename,
            "chunk_count": len(loaded.chunks),
            "total_indexed_chunks": len(bot.rag.chunks),
        }

    def get_analytics(self) -> Dict[str, Any]:
        if self.is_backend_online():
            resp = requests.get(f"{self.base_url}/api/admin/analytics", timeout=10)
            resp.raise_for_status()
            return resp.json()
        bot = self._get_local_bot()
        analytics = bot.db.get_analytics_summary()
        analytics["intent_evaluation"] = bot.intent_classifier.evaluation_report
        analytics["knowledge_documents"] = bot.db.list_knowledge_documents()
        analytics["system_info"] = {
            "embedding_backend": bot.rag.embedding_backend,
            "indexed_chunks": len(bot.rag.chunks),
            "llm_configured": bool(bot.settings.openai_api_key),
        }
        return analytics

    def retrain_intent_model(self) -> Dict[str, Any]:
        if self.is_backend_online():
            resp = requests.post(
                f"{self.base_url}/api/admin/retrain-intent",
                headers=self._headers(),
                timeout=60,
            )
            resp.raise_for_status()
            return resp.json()
        return self._get_local_bot().intent_classifier.train_and_evaluate()
