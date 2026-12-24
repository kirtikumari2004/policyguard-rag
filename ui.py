import os
import streamlit as st

st.set_page_config(page_title="PolicyGuard RAG", page_icon="🛡️", layout="centered")

# Pull GEMINI_API_KEY (and optional Langfuse keys) from Streamlit Secrets when deployed
for key in ("GEMINI_API_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_HOST"):
    if key not in os.environ and key in st.secrets:
        os.environ[key] = st.secrets[key]


@st.cache_resource(show_spinner="Loading ADGM index, embedding model, and reranker...")
def load_retriever():
    from src.retrieve import HybridRetriever
    return HybridRetriever(use_reranker=True)


retriever = load_retriever()

from src.pipeline import run_policyguard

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
            "What are the obligations of a Relevant Person regarding record keeping?"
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
                result = run_policyguard(cleaned, retriever=retriever, top_n=top_n)
                data = result.model_dump() if hasattr(result, "model_dump") else dict(result)
            except Exception as exc:
                st.error(f"Pipeline error: {exc}")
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

st.divider()
st.caption(
    "Built with Hybrid BM25 + ChromaDB • Gemini • Citation Verification • "
    "[View Code on GitHub](https://github.com/kirtikumari2004/policyguard-rag)"
)