"""Module 7: Database Schema, Relationships, Indexes, and CRUD Operations."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    create_engine,
    desc,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

from src.config import get_settings


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Base declarative class for SQLAlchemy ORM models."""


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_token: Mapped[str] = mapped_column(String(128), unique=True, index=True, nullable=False)
    name: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    email: Mapped[Optional[str]] = mapped_column(String(255), index=True, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    conversations: Mapped[List["Conversation"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    support_tickets: Mapped[List["SupportTicket"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    title: Mapped[str] = mapped_column(String(200), default="New Support Conversation", nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="active", index=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )

    user: Mapped["User"] = relationship(back_populates="conversations")
    messages: Mapped[List["Message"]] = relationship(
        back_populates="conversation", cascade="all, delete-orphan", order_by="Message.id"
    )
    support_tickets: Mapped[List["SupportTicket"]] = relationship(back_populates="conversation")
    feedback_entries: Mapped[List["Feedback"]] = relationship(
        back_populates="conversation", cascade="all, delete-orphan"
    )

    __table_args__ = (Index("ix_conversations_user_updated", "user_id", "updated_at"),)


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversation_id: Mapped[int] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    role: Mapped[str] = mapped_column(String(24), index=True, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    intent: Mapped[Optional[str]] = mapped_column(String(64), index=True, nullable=True)
    intent_confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    grounded: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    escalated: Mapped[bool] = mapped_column(Boolean, default=False, index=True, nullable=False)
    response_time_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    sources_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, index=True, nullable=False
    )

    conversation: Mapped["Conversation"] = relationship(back_populates="messages")
    feedback: Mapped[Optional["Feedback"]] = relationship(
        back_populates="message", uselist=False, cascade="all, delete-orphan"
    )

    __table_args__ = (Index("ix_messages_conv_created", "conversation_id", "created_at"),)


class KnowledgeDocument(Base):
    __tablename__ = "knowledge_documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    filename: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    file_type: Mapped[str] = mapped_column(String(16), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    uploaded_by: Mapped[str] = mapped_column(String(64), default="system", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)


class SupportTicket(Base):
    __tablename__ = "support_tickets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticket_code: Mapped[str] = mapped_column(String(32), unique=True, index=True, nullable=False)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    conversation_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("conversations.id", ondelete="SET NULL"), index=True, nullable=True
    )
    customer_name: Mapped[str] = mapped_column(String(120), nullable=False)
    customer_email: Mapped[str] = mapped_column(String(255), index=True, nullable=False)
    subject: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    intent: Mapped[Optional[str]] = mapped_column(String(64), index=True, nullable=True)
    priority: Mapped[str] = mapped_column(String(24), default="medium", index=True, nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="open", index=True, nullable=False)
    resolution_notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, index=True, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )

    user: Mapped["User"] = relationship(back_populates="support_tickets")
    conversation: Mapped[Optional["Conversation"]] = relationship(back_populates="support_tickets")


class Feedback(Base):
    __tablename__ = "feedback"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    message_id: Mapped[int] = mapped_column(
        ForeignKey("messages.id", ondelete="CASCADE"), unique=True, index=True, nullable=False
    )
    conversation_id: Mapped[int] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    rating: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    comment: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, index=True, nullable=False
    )

    message: Mapped["Message"] = relationship(back_populates="feedback")
    conversation: Mapped["Conversation"] = relationship(back_populates="feedback_entries")


class DatabaseManager:
    """Encapsulates engine setup, session lifecycle, CRUD operations, and analytics queries."""

    def __init__(self, database_url: Optional[str] = None) -> None:
        settings = get_settings()
        self.database_url = database_url or settings.database_url
        connect_args = {"check_same_thread": False} if self.database_url.startswith("sqlite") else {}
        self.engine = create_engine(
            self.database_url,
            connect_args=connect_args,
            pool_pre_ping=True,
        )
        self.SessionLocal = sessionmaker(bind=self.engine, autoflush=False, autocommit=False)
        Base.metadata.create_all(self.engine)

    def get_session(self) -> Session:
        return self.SessionLocal()

    def close(self) -> None:
        """Dispose underlying SQLAlchemy connection pool (required on Windows before temp cleanup)."""
        self.engine.dispose()

    # --- Users ---
    def get_or_create_user(
        self, session_token: str, name: Optional[str] = None, email: Optional[str] = None
    ) -> User:
        with self.get_session() as db:
            user = db.query(User).filter(User.session_token == session_token).first()
            if user is None:
                user = User(session_token=session_token, name=name, email=email)
                db.add(user)
                db.commit()
                db.refresh(user)
            else:
                updated = False
                if name and not user.name:
                    user.name = name
                    updated = True
                if email and not user.email:
                    user.email = email
                    updated = True
                if updated:
                    db.commit()
                    db.refresh(user)
            return user

    # --- Conversations ---
    def create_conversation(self, user_id: int, title: str = "New Support Conversation") -> Conversation:
        with self.get_session() as db:
            conv = Conversation(user_id=user_id, title=title[:200])
            db.add(conv)
            db.commit()
            db.refresh(conv)
            return conv

    def get_conversation(self, conversation_id: int) -> Optional[Conversation]:
        with self.get_session() as db:
            return db.query(Conversation).filter(Conversation.id == conversation_id).first()

    def list_user_conversations(self, session_token: str, limit: int = 20) -> List[Dict[str, Any]]:
        with self.get_session() as db:
            user = db.query(User).filter(User.session_token == session_token).first()
            if not user:
                return []
            convs = (
                db.query(Conversation)
                .filter(Conversation.user_id == user.id)
                .order_by(desc(Conversation.updated_at))
                .limit(limit)
                .all()
            )
            results = []
            for c in convs:
                msg_count = db.query(func.count(Message.id)).filter(Message.conversation_id == c.id).scalar() or 0
                results.append(
                    {
                        "id": c.id,
                        "title": c.title,
                        "status": c.status,
                        "message_count": msg_count,
                        "created_at": c.created_at.isoformat(),
                        "updated_at": c.updated_at.isoformat(),
                    }
                )
            return results

    def update_conversation_title_if_default(self, conversation_id: int, new_title: str) -> None:
        with self.get_session() as db:
            conv = db.query(Conversation).filter(Conversation.id == conversation_id).first()
            if conv and conv.title == "New Support Conversation":
                conv.title = (new_title[:75] + "...") if len(new_title) > 78 else new_title
                conv.updated_at = utc_now()
                db.commit()

    def mark_conversation_status(self, conversation_id: int, status: str) -> None:
        with self.get_session() as db:
            conv = db.query(Conversation).filter(Conversation.id == conversation_id).first()
            if conv:
                conv.status = status
                conv.updated_at = utc_now()
                db.commit()

    # --- Messages ---
    def add_message(
        self,
        conversation_id: int,
        role: str,
        content: str,
        intent: Optional[str] = None,
        intent_confidence: Optional[float] = None,
        grounded: bool = True,
        escalated: bool = False,
        response_time_ms: Optional[float] = None,
        sources: Optional[List[Dict[str, Any]]] = None,
    ) -> Message:
        with self.get_session() as db:
            msg = Message(
                conversation_id=conversation_id,
                role=role,
                content=content,
                intent=intent,
                intent_confidence=intent_confidence,
                grounded=grounded,
                escalated=escalated,
                response_time_ms=response_time_ms,
                sources_json=json.dumps(sources) if sources else None,
            )
            db.add(msg)
            conv = db.query(Conversation).filter(Conversation.id == conversation_id).first()
            if conv:
                conv.updated_at = utc_now()
            db.commit()
            db.refresh(msg)
            return msg

    def get_conversation_messages(self, conversation_id: int) -> List[Dict[str, Any]]:
        with self.get_session() as db:
            msgs = (
                db.query(Message)
                .filter(Message.conversation_id == conversation_id)
                .order_by(Message.id)
                .all()
            )
            out: List[Dict[str, Any]] = []
            for m in msgs:
                fb = db.query(Feedback).filter(Feedback.message_id == m.id).first()
                out.append(
                    {
                        "id": m.id,
                        "conversation_id": m.conversation_id,
                        "role": m.role,
                        "content": m.content,
                        "intent": m.intent,
                        "intent_confidence": m.intent_confidence,
                        "grounded": m.grounded,
                        "escalated": m.escalated,
                        "response_time_ms": m.response_time_ms,
                        "sources": json.loads(m.sources_json) if m.sources_json else [],
                        "feedback": {"rating": fb.rating, "comment": fb.comment} if fb else None,
                        "created_at": m.created_at.isoformat(),
                    }
                )
            return out

    # --- Knowledge Documents ---
    def upsert_knowledge_document(
        self,
        filename: str,
        file_type: str,
        file_size_bytes: int,
        chunk_count: int,
        content_hash: str,
        uploaded_by: str = "system",
    ) -> KnowledgeDocument:
        with self.get_session() as db:
            doc = db.query(KnowledgeDocument).filter(KnowledgeDocument.filename == filename).first()
            if doc is None:
                doc = KnowledgeDocument(
                    filename=filename,
                    file_type=file_type,
                    file_size_bytes=file_size_bytes,
                    chunk_count=chunk_count,
                    content_hash=content_hash,
                    uploaded_by=uploaded_by,
                )
                db.add(doc)
            else:
                doc.file_type = file_type
                doc.file_size_bytes = file_size_bytes
                doc.chunk_count = chunk_count
                doc.content_hash = content_hash
                doc.uploaded_by = uploaded_by
            db.commit()
            db.refresh(doc)
            return doc

    def list_knowledge_documents(self) -> List[Dict[str, Any]]:
        with self.get_session() as db:
            docs = db.query(KnowledgeDocument).order_by(desc(KnowledgeDocument.created_at)).all()
            return [
                {
                    "id": d.id,
                    "filename": d.filename,
                    "file_type": d.file_type,
                    "file_size_bytes": d.file_size_bytes,
                    "chunk_count": d.chunk_count,
                    "content_hash": d.content_hash,
                    "uploaded_by": d.uploaded_by,
                    "created_at": d.created_at.isoformat(),
                }
                for d in docs
            ]

    # --- Feedback ---
    def save_feedback(
        self, message_id: int, rating: str, comment: Optional[str] = None
    ) -> Dict[str, Any]:
        if rating not in {"positive", "negative"}:
            raise ValueError("Rating must be 'positive' or 'negative'.")
        with self.get_session() as db:
            msg = db.query(Message).filter(Message.id == message_id).first()
            if msg is None:
                raise ValueError(f"Message {message_id} not found.")
            fb = db.query(Feedback).filter(Feedback.message_id == message_id).first()
            if fb is None:
                fb = Feedback(
                    message_id=message_id,
                    conversation_id=msg.conversation_id,
                    rating=rating,
                    comment=comment.strip() if comment else None,
                )
                db.add(fb)
            else:
                fb.rating = rating
                fb.comment = comment.strip() if comment else None
            db.commit()
            db.refresh(fb)
            return {
                "id": fb.id,
                "message_id": fb.message_id,
                "conversation_id": fb.conversation_id,
                "rating": fb.rating,
                "comment": fb.comment,
                "created_at": fb.created_at.isoformat(),
            }

    # --- Admin Analytics ---
    def get_analytics_summary(self) -> Dict[str, Any]:
        with self.get_session() as db:
            total_conversations = db.query(func.count(Conversation.id)).scalar() or 0
            total_questions = (
                db.query(func.count(Message.id)).filter(Message.role == "user").scalar() or 0
            )
            avg_response_ms = (
                db.query(func.avg(Message.response_time_ms))
                .filter(Message.role == "assistant", Message.response_time_ms.isnot(None))
                .scalar()
            )
            unresolved_count = (
                db.query(func.count(Message.id))
                .filter(
                    Message.role == "assistant",
                    (Message.grounded == False) | (Message.escalated == True),  # noqa: E712
                )
                .scalar()
                or 0
            )

            # Feedback CSAT
            total_feedback = db.query(func.count(Feedback.id)).scalar() or 0
            positive_feedback = (
                db.query(func.count(Feedback.id)).filter(Feedback.rating == "positive").scalar()
                or 0
            )
            negative_feedback = total_feedback - positive_feedback
            csat_pct = round((positive_feedback / total_feedback) * 100, 1) if total_feedback > 0 else None

            # Intent distribution (from user messages)
            intent_rows = (
                db.query(Message.intent, func.count(Message.id))
                .filter(Message.role == "user", Message.intent.isnot(None))
                .group_by(Message.intent)
                .all()
            )
            intent_distribution = [
                {"intent": row[0], "count": row[1]}
                for row in sorted(intent_rows, key=lambda r: r[1], reverse=True)
            ]

            # Frequently asked questions (top user message texts)
            faq_rows = (
                db.query(Message.content, Message.intent, func.count(Message.id).label("cnt"))
                .filter(Message.role == "user")
                .group_by(Message.content, Message.intent)
                .order_by(desc("cnt"))
                .limit(10)
                .all()
            )
            frequent_questions = [
                {"question": r[0], "intent": r[1] or "unknown", "count": r[2]} for r in faq_rows
            ]

            # Unresolved queries (assistant flagged ungrounded/escalated -> pair with preceding user msg)
            assistant_unresolved = (
                db.query(Message)
                .filter(
                    Message.role == "assistant",
                    (Message.grounded == False) | (Message.escalated == True),  # noqa: E712
                )
                .order_by(desc(Message.created_at))
                .limit(25)
                .all()
            )
            unresolved_queries: List[Dict[str, Any]] = []
            for am in assistant_unresolved:
                prev_user = (
                    db.query(Message)
                    .filter(
                        Message.conversation_id == am.conversation_id,
                        Message.role == "user",
                        Message.id < am.id,
                    )
                    .order_by(desc(Message.id))
                    .first()
                )
                unresolved_queries.append(
                    {
                        "conversation_id": am.conversation_id,
                        "question": prev_user.content if prev_user else "(Unknown)",
                        "intent": am.intent or "unknown",
                        "grounded": am.grounded,
                        "escalated": am.escalated,
                        "timestamp": am.created_at.isoformat(),
                    }
                )

            # Usage time series (daily and monthly computed in Python for SQLite + PostgreSQL parity)
            user_msgs = db.query(Message.created_at).filter(Message.role == "user").all()
            daily_counts: Dict[str, int] = {}
            monthly_counts: Dict[str, int] = {}
            for (dt,) in user_msgs:
                day_key = dt.strftime("%Y-%m-%d")
                month_key = dt.strftime("%Y-%m")
                daily_counts[day_key] = daily_counts.get(day_key, 0) + 1
                monthly_counts[month_key] = monthly_counts.get(month_key, 0) + 1

            daily_usage = [{"date": k, "questions": daily_counts[k]} for k in sorted(daily_counts)]
            monthly_usage = [{"month": k, "questions": monthly_counts[k]} for k in sorted(monthly_counts)]

            # Support ticket statistics
            ticket_status_rows = (
                db.query(SupportTicket.status, func.count(SupportTicket.id))
                .group_by(SupportTicket.status)
                .all()
            )
            ticket_priority_rows = (
                db.query(SupportTicket.priority, func.count(SupportTicket.id))
                .group_by(SupportTicket.priority)
                .all()
            )
            total_tickets = sum(r[1] for r in ticket_status_rows)

            # Recent feedback comments
            recent_fb_rows = (
                db.query(Feedback).order_by(desc(Feedback.created_at)).limit(20).all()
            )
            recent_feedback = [
                {
                    "id": fb.id,
                    "message_id": fb.message_id,
                    "conversation_id": fb.conversation_id,
                    "rating": fb.rating,
                    "comment": fb.comment,
                    "created_at": fb.created_at.isoformat(),
                }
                for fb in recent_fb_rows
            ]

            return {
                "total_conversations": total_conversations,
                "total_questions": total_questions,
                "avg_response_time_ms": round(float(avg_response_ms), 2) if avg_response_ms else 0.0,
                "unresolved_count": unresolved_count,
                "total_feedback": total_feedback,
                "positive_feedback": positive_feedback,
                "negative_feedback": negative_feedback,
                "csat_score_pct": csat_pct,
                "total_tickets": total_tickets,
                "ticket_by_status": {r[0]: r[1] for r in ticket_status_rows},
                "ticket_by_priority": {r[0]: r[1] for r in ticket_priority_rows},
                "intent_distribution": intent_distribution,
                "frequent_questions": frequent_questions,
                "unresolved_queries": unresolved_queries,
                "daily_usage": daily_usage,
                "monthly_usage": monthly_usage,
                "recent_feedback": recent_feedback,
            }
