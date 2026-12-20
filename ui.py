import os
import requests
import streamlit as st

BASE_API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
API_URL = BASE_API_URL if BASE_API_URL.endswith("/query") else f"{BASE_API_URL}/query"

st.set_page_config(page_title="PolicyGuard RAG", page_icon="🛡️", layout="centered")
st.title("🛡️ PolicyGuard RAG")
st.caption("Citation-enforced ADGM regulatory compliance assistant (ObliQA, Docs 1–15)")

# Keep text area synced with clickable sample questions
if "query_text" not in st.session_state:
    st.session_state.query_text = ""

# 1. Clickable sample questions
st.markdown("**Try a sample question:**")
col1, col2, col3 = st.columns(3)
with col1:
    if st.button("📋 Record Keeping", use_container_width=True):
        st.session_state.query_text = (
            "What are the obligations of an relevant  Person regarding record keeping?"
        )
with col2:
    if st.button("🧾 CDD Copies", use_container_width=True):
        st.session_state.query_text = (
            "What criteria must a certification process meet for retaining certified copies?"
        )
with col3:
    if st.button("🚫 Out-of-Scope Test", use_container_width=True):
        st.session_state.query_text = (
            "What are the current interest rates on personal auto loans?"
        )

# 2. Query input
query = st.text_area(
    "Ask a compliance question",
    value=st.session_state.query_text,
    placeholder="e.g., What are the obligations of a Relevant Person regarding record keeping?",
    height=90,
)

# 3. Advanced Settings (keeps the UI clean for non-technical users)
with st.expander("⚙️ Advanced Settings"):
    top_n = st.slider(
        "Top passages to retrieve (k)",
        min_value=1,
        max_value=10,
        value=8,
        help="Number of top ADGM passages sent to the LLM. Higher values give broader context but may add noise or slightly increase latency.",
    )

# 4. Submit & audit-friendly display
if st.button("Ask PolicyGuard", type="primary"):
    cleaned = query.strip()
    if not cleaned:
        st.warning("Please enter a compliance question first.")
    elif len(cleaned.split()) < 3:
        st.info(
            "💡 Your query is very short—try asking a specific question "
            "(e.g., *'What are the record-keeping obligations for an Authorised Person?'*)."
        )
    else:
        with st.spinner("Searching 7,969 ADGM passages and verifying verbatim citations..."):
            try:
                resp = requests.post(
                    API_URL,
                    json={"query": cleaned, "top_n": top_n},
                    timeout=60,
                )
                resp.raise_for_status()
                data = resp.json()
            except requests.exceptions.ConnectionError:
                st.error(
                    f"Backend unavailable at `{API_URL}`. "
                    "Start FastAPI with: `uvicorn app:app --host 127.0.0.1 --port 8000 --reload`"
                )
                st.stop()
            except Exception as exc:
                st.error(f"API error: {exc}")
                st.stop()

        insufficient = data.get("insufficient_evidence", False)
        warnings = data.get("warnings") or []
        citations = data.get("citations") or []

        if insufficient:
            st.error("Refused — Insufficient regulatory evidence in retrieved passages.")
            if warnings:
                st.markdown("**Why it was refused:**")
                for w in warnings:
                    st.markdown(f"- {w}")
            else:
                st.caption(
                    "No retrieved passages directly supported a fully grounded answer, "
                    "or the query falls outside ADGM Docs 1–15."
                )
        else:
            st.success("Grounded answer returned")

        st.subheader("Answer")
        st.write(data.get("answer", ""))

        if citations:
            st.subheader(f"Verified Citations ({len(citations)})")
            for c in citations:
                with st.expander(
                    f"Document {c['document_id']} — Passage {c['passage_id']}",
                    expanded=True,
                ):
                    st.markdown(f"> {c['quote']}")

        if warnings and not insufficient:
            with st.expander(f"⚠️ Verification Warnings ({len(warnings)})"):
                for w in warnings:
                    st.markdown(f"- {w}")