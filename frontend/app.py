"""Module 1 & 9: Streamlit Customer Support Chat Interface."""

from __future__ import annotations

import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from frontend.admin_dashboard import render_admin_dashboard
from frontend.api_client import BackendClient

SUGGESTED_QUESTIONS = [
    "What is your return policy?",
    "How can I track my order?",
    "What payment methods are supported?",
    "How can I cancel my order?",
    "How can I contact customer support?",
    "How long does delivery take?",
]


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2rem;
            max-width: 1180px;
        }
        .hero-banner {
            background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #2563eb 100%);
            color: #ffffff;
            padding: 1.25rem 1.5rem;
            border-radius: 14px;
            margin-bottom: 1rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
        }
        .hero-banner h2 {
            margin: 0 0 0.25rem 0;
            font-size: 1.55rem;
            font-weight: 700;
            color: #ffffff;
        }
        .hero-banner p {
            margin: 0;
            opacity: 0.92;
            font-size: 0.95rem;
        }
        .meta-pill {
            display: inline-block;
            background-color: #eef2ff;
            color: #1e40af;
            border: 1px solid #c7d2fe;
            border-radius: 999px;
            padding: 0.15rem 0.65rem;
            font-size: 0.78rem;
            font-weight: 600;
            margin-right: 0.4rem;
            margin-top: 0.25rem;
        }
        .ticket-card {
            background-color: #f8fafc;
            border-left: 4px solid #2563eb;
            padding: 0.75rem 1rem;
            border-radius: 8px;
            margin-bottom: 0.5rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def get_client() -> BackendClient:
    return BackendClient()


def init_session_state() -> None:
    if "session_token" not in st.session_state:
        st.session_state.session_token = f"cust-{uuid.uuid4().hex[:12]}"
    if "active_conversation_id" not in st.session_state:
        st.session_state.active_conversation_id = None
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "show_ticket_form" not in st.session_state:
        st.session_state.show_ticket_form = False
    if "last_intent" not in st.session_state:
        st.session_state.last_intent = None


def format_timestamp(iso_str: str) -> str:
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return dt.strftime("%b %d, %H:%M")
    except Exception:
        return iso_str[:16]


def render_customer_chat(client: BackendClient) -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <h2>NovaMart AI Customer Support</h2>
            <p>Ask questions about orders, returns, shipping, payments, or products. Responses are grounded in NovaMart's sample knowledge base.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar: Conversation Memory & Tickets
    with st.sidebar:
        st.subheader("Conversation History")
        if st.button("New / Clear Chat", use_container_width=True, type="primary"):
            conv = client.create_conversation(st.session_state.session_token)
            st.session_state.active_conversation_id = conv["id"]
            st.session_state.show_ticket_form = False
            st.rerun()

        try:
            conversations = client.list_conversations(st.session_state.session_token)
        except Exception:
            conversations = []

        if conversations:
            for conv in conversations:
                label = f"{conv['title'][:30]} ({conv['message_count']} msgs)"
                is_active = conv["id"] == st.session_state.active_conversation_id
                btn_type = "secondary" if not is_active else "primary"
                if st.button(label, key=f"conv_{conv['id']}", use_container_width=True, type=btn_type):
                    st.session_state.active_conversation_id = conv["id"]
                    st.rerun()
        else:
            st.caption("No past conversations in this session yet.")

        st.divider()
        st.subheader("My Support Tickets")
        if st.button("Open Support Ticket Form", use_container_width=True):
            st.session_state.show_ticket_form = not st.session_state.show_ticket_form

        try:
            my_tickets = client.list_tickets(session_token=st.session_state.session_token)
        except Exception:
            my_tickets = []

        for tkt in my_tickets[:5]:
            st.markdown(
                f"""
                <div class="ticket-card">
                    <strong>{tkt['ticket_code']}</strong> · <code>{tkt['status']}</code><br/>
                    <small>{tkt['subject']}</small>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Suggested questions bar
    st.caption("Quick Questions:")
    cols = st.columns(3)
    for idx, question in enumerate(SUGGESTED_QUESTIONS):
        with cols[idx % 3]:
            if st.button(question, key=f"sugg_{idx}", use_container_width=True):
                st.session_state.pending_prompt = question

    # Load messages for active conversation
    messages: List[Dict[str, Any]] = []
    if st.session_state.active_conversation_id is not None:
        try:
            messages = client.get_messages(st.session_state.active_conversation_id)
        except Exception:
            messages = []

    # Welcome message if empty conversation
    if not messages:
        with st.chat_message("assistant"):
            st.write(
                "Hello! I am the NovaMart AI Support Assistant. I can answer questions using "
                "our sample company knowledge base (returns, refunds, shipping, payments, "
                "order tracking, and product details). If I cannot resolve your issue, you can "
                "open a support ticket for human review."
            )

    # Render chat history
    for msg in messages:
        role = msg["role"]
        with st.chat_message(role):
            st.write(msg["content"])
            ts = format_timestamp(msg["created_at"])

            if role == "user":
                intent_label = (msg.get("intent") or "").replace("_", " ").title()
                conf = msg.get("intent_confidence")
                conf_str = f" ({conf:.0%})" if conf is not None else ""
                st.caption(f"Sent {ts} · Detected intent: {intent_label}{conf_str}")
            else:
                meta_parts = [f"Replied {ts}"]
                if msg.get("response_time_ms") is not None:
                    meta_parts.append(f"{msg['response_time_ms']:.0f} ms")
                if not msg.get("grounded", True):
                    meta_parts.append("Knowledge gap detected")
                st.caption(" · ".join(meta_parts))

                sources = msg.get("sources") or []
                if sources:
                    with st.expander(f"Retrieved Knowledge Sources ({len(sources)})"):
                        for s in sources:
                            st.markdown(
                                f"- **{s['source']}** (chunk #{s['chunk_index']}, similarity `{s['score']:.2f}`)\n  > {s['excerpt']}"
                            )

                # Feedback controls (Module 9)
                existing_fb = msg.get("feedback")
                if existing_fb:
                    badge = "👍 Helpful" if existing_fb["rating"] == "positive" else "👎 Needs Improvement"
                    comment_txt = f" — \"{existing_fb['comment']}\"" if existing_fb.get("comment") else ""
                    st.caption(f"Your feedback: {badge}{comment_txt}")
                else:
                    fb_col1, fb_col2, fb_col3 = st.columns([1, 1, 4])
                    with fb_col1:
                        if st.button("👍 Helpful", key=f"up_{msg['id']}"):
                            client.submit_feedback(msg["id"], "positive")
                            st.rerun()
                    with fb_col2:
                        if st.button("👎 Not Helpful", key=f"down_{msg['id']}"):
                            st.session_state[f"show_comment_{msg['id']}"] = True
                    with fb_col3:
                        if st.session_state.get(f"show_comment_{msg['id']}"):
                            with st.form(key=f"fb_form_{msg['id']}"):
                                comment = st.text_input(
                                    "Optional feedback comment",
                                    placeholder="Tell us what was missing or inaccurate...",
                                )
                                if st.form_submit_button("Submit Feedback"):
                                    client.submit_feedback(msg["id"], "negative", comment)
                                    st.session_state[f"show_comment_{msg['id']}"] = False
                                    st.rerun()

                if msg.get("escalated"):
                    if st.button("Create Support Ticket", key=f"esc_{msg['id']}", type="secondary"):
                        st.session_state.show_ticket_form = True
                        st.session_state.last_intent = msg.get("intent")
                        st.rerun()

    # Human Agent Escalation Form (Module 6)
    if st.session_state.show_ticket_form:
        with st.expander("Create Support Ticket for Human Review", expanded=True):
            st.info(
                "Submitting this form saves a support ticket in the database and returns a Ticket ID. "
                "No external live chat agent is connected automatically."
            )
            with st.form("support_ticket_form"):
                t_col1, t_col2 = st.columns(2)
                with t_col1:
                    cust_name = st.text_input("Your Name *")
                    cust_email = st.text_input("Email Address *")
                with t_col2:
                    priority = st.selectbox("Priority", ["medium", "low", "high", "urgent"])
                    subject = st.text_input("Subject *", placeholder="e.g., Missing package for order #12345")
                description = st.text_area(
                    "Issue Description *",
                    placeholder="Please include your order ID (if applicable) and details of your issue.",
                )
                submitted = st.form_submit_button("Submit Support Ticket", type="primary")
                if submitted:
                    try:
                        created = client.create_ticket(
                            {
                                "session_token": st.session_state.session_token,
                                "conversation_id": st.session_state.active_conversation_id,
                                "customer_name": cust_name,
                                "customer_email": cust_email,
                                "subject": subject,
                                "description": description,
                                "intent": st.session_state.last_intent,
                                "priority": priority,
                            }
                        )
                        st.success(
                            f"Support ticket created! Ticket ID: **{created['ticket_code']}** | "
                            f"Status: **{created['status']}**"
                        )
                        st.session_state.show_ticket_form = False
                    except Exception as exc:
                        st.error(f"Could not create ticket: {exc}")

    # Chat input handling
    typed_prompt = st.chat_input("Ask a question about orders, returns, shipping, payments, or products...")
    prompt = typed_prompt or st.session_state.pending_prompt
    if st.session_state.pending_prompt is not None:
        st.session_state.pending_prompt = None

    if prompt:
        with st.chat_message("user"):
            st.write(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Analyzing intent and searching knowledge base..."):
                try:
                    resp = client.send_chat(
                        session_token=st.session_state.session_token,
                        message=prompt,
                        conversation_id=st.session_state.active_conversation_id,
                    )
                    st.session_state.active_conversation_id = resp["conversation_id"]
                    st.session_state.last_intent = resp["intent"]
                    if resp.get("should_escalate"):
                        st.session_state.show_ticket_form = True
                    st.rerun()
                except Exception as exc:
                    st.error(f"Unable to process message: {exc}")


def main() -> None:
    st.set_page_config(
        page_title="AI Customer Support Chatbot",
        page_icon="💬",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()
    init_session_state()
    client = get_client()

    with st.sidebar:
        st.title("Support Portal")
        page = st.radio(
            "Navigation",
            ["Customer Chat", "Admin Dashboard"],
            label_visibility="collapsed",
        )
        try:
            health = client.health()
            mode_label = "FastAPI Backend" if health.get("mode") == "fastapi" else "Embedded Engine"
            st.caption(
                f"Status: Online ({mode_label}) · Chunks: {health.get('indexed_chunks', 0)} · "
                f"LLM: {'Connected' if health.get('llm_configured') else 'Local Extractive RAG'}"
            )
        except Exception as exc:
            st.warning(f"Backend status check failed: {exc}")
        st.divider()

    if page == "Customer Chat":
        render_customer_chat(client)
    else:
        render_admin_dashboard(client)


if __name__ == "__main__":
    main()
