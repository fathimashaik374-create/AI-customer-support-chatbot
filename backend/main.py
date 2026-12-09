"""FastAPI Backend for AI-Powered Customer Support Chatbot."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from src.chatbot import CustomerSupportChatbot
from src.config import get_settings
from src.document_loader import DocumentValidationError

settings = get_settings()
limiter = Limiter(key_func=get_remote_address)

_chatbot_instance: Optional[CustomerSupportChatbot] = None


def get_chatbot() -> CustomerSupportChatbot:
    global _chatbot_instance
    if _chatbot_instance is None:
        _chatbot_instance = CustomerSupportChatbot()
    return _chatbot_instance


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_chatbot()
    yield


app = FastAPI(
    title="AI-Powered Customer Support Chatbot API",
    description="Production-style FastAPI backend for NLP Intent Classification, FAISS RAG, Ticket Escalation, and Analytics.",
    version="1.0.0",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def verify_admin_header(x_admin_key: Optional[str] = Header(default=None)) -> None:
    """Protect admin mutation endpoints when ADMIN_API_KEY is explicitly configured."""
    configured = settings.admin_api_key
    if configured and configured != "change-me-admin-key":
        if x_admin_key != configured:
            raise HTTPException(status_code=401, detail="Invalid or missing X-Admin-Key.")


# --- Pydantic Schemas ---
class ChatRequest(BaseModel):
    session_token: str = Field(..., min_length=4, max_length=128)
    message: str = Field(..., min_length=1, max_length=2000)
    conversation_id: Optional[int] = None


class CreateConversationRequest(BaseModel):
    session_token: str = Field(..., min_length=4, max_length=128)
    title: str = Field(default="New Support Conversation", min_length=1, max_length=200)


class FeedbackRequest(BaseModel):
    message_id: int
    rating: str = Field(..., pattern="^(positive|negative)$")
    comment: Optional[str] = Field(default=None, max_length=1000)


class CreateTicketRequest(BaseModel):
    session_token: str = Field(..., min_length=4, max_length=128)
    conversation_id: Optional[int] = None
    customer_name: str = Field(..., min_length=2, max_length=120)
    customer_email: str = Field(..., min_length=5, max_length=255)
    subject: str = Field(..., min_length=4, max_length=200)
    description: str = Field(..., min_length=10, max_length=4000)
    intent: Optional[str] = Field(default=None, max_length=64)
    priority: str = Field(default="medium", pattern="^(low|medium|high|urgent)$")


class UpdateTicketRequest(BaseModel):
    status: str = Field(..., pattern="^(open|in_progress|resolved|closed)$")
    resolution_notes: Optional[str] = Field(default=None, max_length=2000)


# --- Endpoints ---
@app.get("/health")
def health_check() -> Dict[str, Any]:
    bot = get_chatbot()
    report = bot.intent_classifier.evaluation_report or {}
    return {
        "status": "ok",
        "embedding_backend": bot.rag.embedding_backend,
        "indexed_chunks": len(bot.rag.chunks),
        "best_intent_model": report.get("best_model"),
        "llm_configured": bool(settings.openai_api_key),
    }


@app.post("/api/chat")
@limiter.limit(f"{settings.rate_limit_per_minute}/minute")
def chat(request: Request, payload: ChatRequest) -> Dict[str, Any]:
    bot = get_chatbot()
    try:
        return bot.handle_message(
            session_token=payload.session_token,
            user_message=payload.message,
            conversation_id=payload.conversation_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/conversations")
def list_conversations(session_token: str = Query(..., min_length=4)) -> List[Dict[str, Any]]:
    bot = get_chatbot()
    return bot.db.list_user_conversations(session_token=session_token)


@app.post("/api/conversations")
def create_conversation(payload: CreateConversationRequest) -> Dict[str, Any]:
    bot = get_chatbot()
    user = bot.db.get_or_create_user(session_token=payload.session_token)
    conv = bot.db.create_conversation(user_id=user.id, title=payload.title)
    return {
        "id": conv.id,
        "title": conv.title,
        "status": conv.status,
        "created_at": conv.created_at.isoformat(),
    }


@app.get("/api/conversations/{conversation_id}/messages")
def get_messages(conversation_id: int) -> List[Dict[str, Any]]:
    bot = get_chatbot()
    conv = bot.db.get_conversation(conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return bot.db.get_conversation_messages(conversation_id)


@app.post("/api/feedback")
def submit_feedback(payload: FeedbackRequest) -> Dict[str, Any]:
    bot = get_chatbot()
    try:
        return bot.db.save_feedback(
            message_id=payload.message_id,
            rating=payload.rating,
            comment=payload.comment,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/tickets")
@limiter.limit("15/minute")
def create_ticket(request: Request, payload: CreateTicketRequest) -> Dict[str, Any]:
    bot = get_chatbot()
    try:
        return bot.tickets.create_ticket(
            session_token=payload.session_token,
            customer_name=payload.customer_name,
            customer_email=payload.customer_email,
            subject=payload.subject,
            description=payload.description,
            conversation_id=payload.conversation_id,
            intent=payload.intent,
            priority=payload.priority,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/tickets")
def list_tickets(
    status: Optional[str] = Query(default=None),
    session_token: Optional[str] = Query(default=None),
) -> List[Dict[str, Any]]:
    bot = get_chatbot()
    return bot.tickets.list_tickets(status=status, session_token=session_token)


@app.get("/api/tickets/{ticket_code}")
def get_ticket(ticket_code: str) -> Dict[str, Any]:
    bot = get_chatbot()
    ticket = bot.tickets.get_ticket(ticket_code)
    if ticket is None:
        raise HTTPException(status_code=404, detail="Ticket not found.")
    return ticket


@app.patch("/api/tickets/{ticket_code}", dependencies=[Depends(verify_admin_header)])
def update_ticket(ticket_code: str, payload: UpdateTicketRequest) -> Dict[str, Any]:
    bot = get_chatbot()
    try:
        return bot.tickets.update_ticket_status(
            ticket_code=ticket_code,
            status=payload.status,
            resolution_notes=payload.resolution_notes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/documents/upload", dependencies=[Depends(verify_admin_header)])
async def upload_document(file: UploadFile = File(...)) -> Dict[str, Any]:
    bot = get_chatbot()
    raw_bytes = await file.read()
    try:
        loaded = bot.rag.add_document_bytes(file.filename or "upload.txt", raw_bytes)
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
            "file_type": loaded.file_type,
            "file_size_bytes": loaded.file_size_bytes,
            "chunk_count": len(loaded.chunks),
            "total_indexed_chunks": len(bot.rag.chunks),
        }
    except DocumentValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/documents")
def list_documents() -> List[Dict[str, Any]]:
    bot = get_chatbot()
    return bot.db.list_knowledge_documents()


@app.get("/api/admin/analytics")
def get_admin_analytics() -> Dict[str, Any]:
    bot = get_chatbot()
    analytics = bot.db.get_analytics_summary()
    analytics["intent_evaluation"] = bot.intent_classifier.evaluation_report
    analytics["knowledge_documents"] = bot.db.list_knowledge_documents()
    analytics["system_info"] = {
        "embedding_backend": bot.rag.embedding_backend,
        "indexed_chunks": len(bot.rag.chunks),
        "llm_configured": bool(settings.openai_api_key),
    }
    return analytics


@app.post("/api/admin/retrain-intent", dependencies=[Depends(verify_admin_header)])
def retrain_intent_model() -> Dict[str, Any]:
    bot = get_chatbot()
    return bot.intent_classifier.train_and_evaluate()
