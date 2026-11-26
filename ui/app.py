"""Streamlit chat UI. It is a thin client: all logic lives behind the FastAPI service.

Run:  streamlit run ui/app.py --server.port 8510
"""

import os
import uuid

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8010")

st.set_page_config(page_title="DeskMate — M365 IT support", page_icon="💬", layout="centered")

# Each browser tab gets its own session id so the API keeps separate memory.
if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex[:12]
    st.session_state.messages = []  # [{"role", "content", "citations"}]
    st.session_state.ticket = None


def show_citations(citations: list[dict]) -> None:
    """Render sources under an answer; cited ones first."""
    if not citations:
        return
    ordered = sorted(citations, key=lambda c: not c["cited"])
    with st.expander(f"Sources ({len(ordered)})", expanded=True):
        for c in ordered:
            mark = "✅ cited" if c["cited"] else "retrieved"
            st.markdown(f"**[{c['n']}] [{c['title']}]({c['url']})** · {c['product']} · score {c['score']:.2f} · {mark}")


# ---- sidebar ----------------------------------------------------------------
with st.sidebar:
    st.header("DeskMate")
    st.caption("Answers come only from Microsoft Learn troubleshooting articles (CC BY 4.0).")
    try:
        health = requests.get(f"{API_URL}/health", timeout=60).json()
        st.success(f"API online · {health['provider']} · {health['model']}")
        st.caption(f"{health['chunks']} chunks indexed · prompt {health['prompt_version']}")
    except requests.RequestException:
        st.error(f"API not reachable at {API_URL}")
    if st.button("New conversation"):
        st.session_state.clear()
        st.rerun()
    st.subheader("Recent tickets")
    try:
        for t in requests.get(f"{API_URL}/tickets", params={"limit": 5}, timeout=30).json():
            st.markdown(f"**#{t['id']}** {t['product']} · {t['severity']}  \n{t['summary'][:80]}")
    except requests.RequestException:
        pass

st.title("💬 DeskMate")
st.caption("Microsoft 365 IT support for Outlook, Teams, OneDrive and SharePoint")

# ---- replay history -----------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        show_citations(msg.get("citations", []))
        if msg.get("meta"):
            st.caption(msg["meta"])

# ---- new question -------------------------------------------------------------
if question := st.chat_input("Describe your Microsoft 365 problem…"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching Microsoft Learn articles…"):
            reply = requests.post(
                f"{API_URL}/chat",
                json={"message": question, "session_id": st.session_state.session_id},
                timeout=600,
            ).json()
        st.markdown(reply["answer"])
        show_citations(reply["citations"])
        meta = f"top retrieval score {reply['top_score']:.2f} · {reply['latency_ms'] / 1000:.1f}s"
        st.caption(meta)
    st.session_state.messages.append(
        {"role": "assistant", "content": reply["answer"], "citations": reply["citations"], "meta": meta}
    )

# ---- escalation -----------------------------------------------------------------
if st.session_state.messages:
    if st.button("🎫 Raise ticket", help="Let the LLM fill a support ticket from this chat"):
        with st.spinner("Filling the ticket…"):
            st.session_state.ticket = requests.post(
                f"{API_URL}/ticket", json={"session_id": st.session_state.session_id}, timeout=600
            ).json()
    if st.session_state.ticket:
        t = st.session_state.ticket
        st.success(f"Ticket #{t['id']} created ({t['source']})")
        st.json({k: t[k] for k in ("product", "category", "severity", "summary", "steps_tried")})
