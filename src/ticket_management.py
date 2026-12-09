"""Module 6: Human Agent Escalation & Support Ticket Management."""

from __future__ import annotations

import secrets
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import desc

from src.database import DatabaseManager, SupportTicket, utc_now

VALID_PRIORITIES = {"low", "medium", "high", "urgent"}
VALID_STATUSES = {"open", "in_progress", "resolved", "closed"}

ESCALATION_PHRASES = (
    "talk to a human",
    "speak to a human",
    "human agent",
    "real person",
    "representative",
    "speak to a manager",
    "supervisor",
    "create a ticket",
    "open a ticket",
    "file a complaint",
    "escalate",
)


def generate_ticket_code() -> str:
    """Generate a unique human-readable support ticket ID."""
    date_part = datetime.now(timezone.utc).strftime("%Y%m%d")
    rand_part = secrets.token_hex(3).upper()
    return f"TKT-{date_part}-{rand_part}"


def should_offer_escalation(
    user_text: str,
    intent: str,
    intent_confidence: float,
    rag_grounded: bool,
) -> bool:
    """Determine if a query cannot be resolved cleanly and warrants human escalation."""
    lowered = user_text.lower()
    if any(phrase in lowered for phrase in ESCALATION_PHRASES):
        return True
    if intent == "complaint":
        return True
    if not rag_grounded and intent != "greeting":
        return True
    if intent_confidence < 0.30 and not rag_grounded:
        return True
    return False


class TicketManager:
    """CRUD and workflow logic for customer support tickets."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self.db = db_manager

    def create_ticket(
        self,
        session_token: str,
        customer_name: str,
        customer_email: str,
        subject: str,
        description: str,
        conversation_id: Optional[int] = None,
        intent: Optional[str] = None,
        priority: str = "medium",
    ) -> Dict[str, Any]:
        """Validate inputs, persist a support ticket, and return ticket details."""
        clean_name = customer_name.strip()
        clean_email = customer_email.strip()
        clean_subject = subject.strip()
        clean_desc = description.strip()
        clean_priority = priority.lower().strip()

        if len(clean_name) < 2:
            raise ValueError("Customer name must be at least 2 characters.")
        if "@" not in clean_email or "." not in clean_email.split("@")[-1]:
            raise ValueError("Please provide a valid email address.")
        if len(clean_subject) < 4:
            raise ValueError("Subject must be at least 4 characters.")
        if len(clean_desc) < 10:
            raise ValueError("Description must be at least 10 characters.")
        if clean_priority not in VALID_PRIORITIES:
            clean_priority = "medium"

        user = self.db.get_or_create_user(
            session_token=session_token, name=clean_name, email=clean_email
        )
        ticket_code = generate_ticket_code()

        with self.db.get_session() as session:
            ticket = SupportTicket(
                ticket_code=ticket_code,
                user_id=user.id,
                conversation_id=conversation_id,
                customer_name=clean_name,
                customer_email=clean_email,
                subject=clean_subject[:200],
                description=clean_desc,
                intent=intent,
                priority=clean_priority,
                status="open",
            )
            session.add(ticket)
            session.commit()
            session.refresh(ticket)

            if conversation_id is not None:
                self.db.mark_conversation_status(conversation_id, "escalated")

            return self._serialize(ticket)

    def get_ticket(self, ticket_code: str) -> Optional[Dict[str, Any]]:
        """Look up a support ticket by its ticket_code."""
        with self.db.get_session() as session:
            ticket = (
                session.query(SupportTicket)
                .filter(SupportTicket.ticket_code == ticket_code.strip().upper())
                .first()
            )
            return self._serialize(ticket) if ticket else None

    def list_tickets(
        self,
        status: Optional[str] = None,
        session_token: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """List tickets filtered optionally by status or user session."""
        with self.db.get_session() as session:
            query = session.query(SupportTicket)
            if status and status in VALID_STATUSES:
                query = query.filter(SupportTicket.status == status)
            if session_token:
                user = self.db.get_or_create_user(session_token)
                query = query.filter(SupportTicket.user_id == user.id)
            tickets = query.order_by(desc(SupportTicket.created_at)).limit(limit).all()
            return [self._serialize(t) for t in tickets]

    def update_ticket_status(
        self,
        ticket_code: str,
        status: str,
        resolution_notes: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Update ticket status and optional admin resolution notes."""
        clean_status = status.lower().strip()
        if clean_status not in VALID_STATUSES:
            raise ValueError(f"Invalid status '{status}'. Must be one of {sorted(VALID_STATUSES)}.")

        with self.db.get_session() as session:
            ticket = (
                session.query(SupportTicket)
                .filter(SupportTicket.ticket_code == ticket_code.strip().upper())
                .first()
            )
            if ticket is None:
                raise ValueError(f"Ticket '{ticket_code}' not found.")
            ticket.status = clean_status
            if resolution_notes is not None:
                ticket.resolution_notes = resolution_notes.strip()
            ticket.updated_at = utc_now()
            session.commit()
            session.refresh(ticket)
            return self._serialize(ticket)

    @staticmethod
    def _serialize(ticket: SupportTicket) -> Dict[str, Any]:
        return {
            "id": ticket.id,
            "ticket_code": ticket.ticket_code,
            "user_id": ticket.user_id,
            "conversation_id": ticket.conversation_id,
            "customer_name": ticket.customer_name,
            "customer_email": ticket.customer_email,
            "subject": ticket.subject,
            "description": ticket.description,
            "intent": ticket.intent,
            "priority": ticket.priority,
            "status": ticket.status,
            "resolution_notes": ticket.resolution_notes,
            "created_at": ticket.created_at.isoformat(),
            "updated_at": ticket.updated_at.isoformat(),
        }
