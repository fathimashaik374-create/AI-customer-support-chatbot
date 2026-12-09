"""Module 8: Interactive Admin Analytics Dashboard using Streamlit & Plotly."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from frontend.api_client import BackendClient
from src.config import get_settings


def render_admin_dashboard(client: BackendClient) -> None:
    """Render the complete Admin Analytics, Ticket Management, Knowledge Base & Model Evaluation view."""
    st.title("Admin Analytics & Operations Dashboard")
    st.caption("Real-time chatbot telemetry, intent classification evaluation, knowledge base management, and ticket workflows.")

    settings = get_settings()
    if "admin_authenticated" not in st.session_state:
        st.session_state.admin_authenticated = False

    if not st.session_state.admin_authenticated:
        with st.form("admin_login_form"):
            st.subheader("Admin Access")
            passcode = st.text_input("Enter Admin Passcode", type="password", help="Configured via ADMIN_PASSCODE in .env")
            if st.form_submit_button("Unlock Dashboard", type="primary"):
                if passcode == settings.admin_passcode:
                    st.session_state.admin_authenticated = True
                    st.rerun()
                else:
                    st.error("Incorrect passcode.")
        return

    top_col1, top_col2 = st.columns([5, 1])
    with top_col2:
        if st.button("Refresh Data", use_container_width=True):
            st.rerun()

    try:
        data: Dict[str, Any] = client.get_analytics()
    except Exception as exc:
        st.error(f"Failed to load analytics: {exc}")
        return

    # KPI Cards
    kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
    kpi1.metric("Total Conversations", data.get("total_conversations", 0))
    kpi2.metric("Total Questions", data.get("total_questions", 0))
    kpi3.metric("Avg Response Time", f"{data.get('avg_response_time_ms', 0):.0f} ms")
    csat = data.get("csat_score_pct")
    kpi4.metric("CSAT Score", f"{csat:.1f}%" if csat is not None else "N/A")
    kpi5.metric("Support Tickets", data.get("total_tickets", 0))

    tab_analytics, tab_tickets, tab_kb, tab_model = st.tabs(
        [
            "Usage & Intent Analytics",
            "Ticket Management",
            "Knowledge Base Upload",
            "Intent Model Evaluation",
        ]
    )

    # --- Tab 1: Analytics ---
    with tab_analytics:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Intent Distribution")
            intent_dist = data.get("intent_distribution", [])
            if intent_dist:
                df_intent = pd.DataFrame(intent_dist)
                fig_intent = px.bar(
                    df_intent,
                    x="intent",
                    y="count",
                    color="intent",
                    title="Customer Questions by Predicted Intent",
                )
                fig_intent.update_layout(showlegend=False, xaxis_title="Intent", yaxis_title="Count")
                st.plotly_chart(fig_intent, use_container_width=True)
            else:
                st.info("No intent data recorded yet. Send messages in Customer Chat to populate analytics.")

        with c2:
            st.subheader("Customer Feedback Breakdown")
            pos = data.get("positive_feedback", 0)
            neg = data.get("negative_feedback", 0)
            if pos + neg > 0:
                fig_fb = px.pie(
                    names=["Positive", "Negative"],
                    values=[pos, neg],
                    hole=0.45,
                    color_discrete_sequence=["#16a34a", "#dc2626"],
                    title="Customer Satisfaction Ratio",
                )
                st.plotly_chart(fig_fb, use_container_width=True)
            else:
                st.info("No customer feedback submitted yet.")

        u1, u2 = st.columns(2)
        with u1:
            st.subheader("Daily Chatbot Usage")
            daily = data.get("daily_usage", [])
            if daily:
                df_daily = pd.DataFrame(daily)
                fig_daily = px.line(
                    df_daily,
                    x="date",
                    y="questions",
                    markers=True,
                    title="Questions per Day",
                )
                st.plotly_chart(fig_daily, use_container_width=True)
            else:
                st.info("No daily usage data yet.")

        with u2:
            st.subheader("Monthly Chatbot Usage")
            monthly = data.get("monthly_usage", [])
            if monthly:
                df_monthly = pd.DataFrame(monthly)
                fig_monthly = px.bar(
                    df_monthly,
                    x="month",
                    y="questions",
                    title="Questions per Month",
                )
                st.plotly_chart(fig_monthly, use_container_width=True)
            else:
                st.info("No monthly usage data yet.")

        q1, q2 = st.columns(2)
        with q1:
            st.subheader("Frequently Asked Questions")
            faqs = data.get("frequent_questions", [])
            if faqs:
                st.dataframe(pd.DataFrame(faqs), use_container_width=True, hide_index=True)
            else:
                st.info("No customer questions logged yet.")

        with q2:
            st.subheader(f"Unresolved / Escalated Questions ({data.get('unresolved_count', 0)})")
            unresolved = data.get("unresolved_queries", [])
            if unresolved:
                st.dataframe(pd.DataFrame(unresolved), use_container_width=True, hide_index=True)
            else:
                st.success("No unresolved questions currently flagged.")

        st.subheader("Recent Feedback Comments")
        recent_fb = data.get("recent_feedback", [])
        if recent_fb:
            st.dataframe(pd.DataFrame(recent_fb), use_container_width=True, hide_index=True)
        else:
            st.caption("No feedback entries yet.")

    # --- Tab 2: Ticket Management ---
    with tab_tickets:
        st.subheader("Support Ticket Statistics & Queue")
        t_status = data.get("ticket_by_status", {})
        t_priority = data.get("ticket_by_priority", {})
        tc1, tc2 = st.columns(2)
        with tc1:
            if t_status:
                fig_ts = px.bar(
                    x=list(t_status.keys()),
                    y=list(t_status.values()),
                    labels={"x": "Status", "y": "Tickets"},
                    title="Tickets by Status",
                )
                st.plotly_chart(fig_ts, use_container_width=True)
            else:
                st.info("No tickets created yet.")
        with tc2:
            if t_priority:
                fig_tp = px.pie(
                    names=list(t_priority.keys()),
                    values=list(t_priority.values()),
                    title="Tickets by Priority",
                )
                st.plotly_chart(fig_tp, use_container_width=True)

        status_filter = st.selectbox("Filter by Status", ["All", "open", "in_progress", "resolved", "closed"])
        tickets = client.list_tickets(status=None if status_filter == "All" else status_filter)
        if tickets:
            st.dataframe(pd.DataFrame(tickets), use_container_width=True, hide_index=True)
            st.markdown("#### Update Ticket Status")
            with st.form("update_ticket_form"):
                selected_code = st.selectbox("Ticket ID", [t["ticket_code"] for t in tickets])
                new_status = st.selectbox("New Status", ["open", "in_progress", "resolved", "closed"])
                notes = st.text_area("Resolution Notes")
                if st.form_submit_button("Update Ticket", type="primary"):
                    try:
                        updated = client.update_ticket(selected_code, new_status, notes)
                        st.success(f"Updated {updated['ticket_code']} -> {updated['status']}")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Failed to update ticket: {exc}")
        else:
            st.info("No matching support tickets found.")

    # --- Tab 3: Knowledge Base ---
    with tab_kb:
        st.subheader("Upload Company Documents (PDF, TXT, DOCX)")
        st.caption(f"Maximum file size: {settings.max_upload_size_mb} MB. Uploaded files are validated, chunked, and indexed into FAISS.")
        uploaded_file = st.file_uploader("Choose a document", type=["pdf", "txt", "docx"])
        if uploaded_file is not None and st.button("Index Document into Knowledge Base", type="primary"):
            try:
                res = client.upload_document(uploaded_file.name, uploaded_file.getvalue())
                st.success(
                    f"Indexed **{res['filename']}** ({res['chunk_count']} chunks). "
                    f"Total indexed chunks: {res['total_indexed_chunks']}."
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Upload failed: {exc}")

        st.subheader("Indexed Knowledge Documents")
        docs = data.get("knowledge_documents", [])
        if docs:
            st.dataframe(pd.DataFrame(docs), use_container_width=True, hide_index=True)

    # --- Tab 4: Model Evaluation ---
    with tab_model:
        st.subheader("Intent Classification Model Evaluation")
        eval_report = data.get("intent_evaluation")
        if eval_report:
            st.write(
                f"**Best Model:** `{eval_report['best_model']}` · "
                f"**Test Macro F1:** `{eval_report['best_test_f1_macro']}` · "
                f"**Dataset:** `{eval_report['total_samples']}` samples "
                f"({eval_report['train_samples']} train / {eval_report['test_samples']} test, "
                f"{eval_report['num_classes']} classes)"
            )
            rows = []
            for model_name, metrics in eval_report["models"].items():
                rows.append(
                    {
                        "Model": model_name,
                        "CV F1 Macro (5-fold)": f"{metrics['cv_f1_macro_mean']:.4f} ± {metrics['cv_f1_macro_std']:.4f}",
                        "Test Accuracy": metrics["test_accuracy"],
                        "Test Precision (Macro)": metrics["test_precision_macro"],
                        "Test Recall (Macro)": metrics["test_recall_macro"],
                        "Test F1 (Macro)": metrics["test_f1_macro"],
                        "Test F1 (Weighted)": metrics["test_f1_weighted"],
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            best_metrics = eval_report["models"][eval_report["best_model"]]
            cm = best_metrics["confusion_matrix"]
            labels = eval_report["class_labels"]
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=cm,
                    x=labels,
                    y=labels,
                    colorscale="Blues",
                    text=cm,
                    texttemplate="%{text}",
                )
            )
            fig_cm.update_layout(
                title=f"Confusion Matrix — {eval_report['best_model']}",
                xaxis_title="Predicted Intent",
                yaxis_title="True Intent",
                height=520,
            )
            st.plotly_chart(fig_cm, use_container_width=True)
        else:
            st.warning("Evaluation report not found.")

        if st.button("Retrain & Re-evaluate Intent Models"):
            with st.spinner("Training Logistic Regression, Naive Bayes, and SVM..."):
                client.retrain_intent_model()
            st.success("Intent classification models retrained and evaluated.")
            st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="Admin Dashboard — AI Support Chatbot",
        page_icon="📊",
        layout="wide",
    )
    render_admin_dashboard(BackendClient())


if __name__ == "__main__":
    main()
