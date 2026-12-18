import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000/query"

st.set_page_config(page_title="PolicyGuard RAG", page_icon="🛡️", layout="centered")
st.title("🛡️ PolicyGuard RAG")
st.caption("Citation-enforced financial regulatory compliance assistant (ObliQA)")

query = st.text_area(
    "Ask a compliance question",
    placeholder="What are the obligations of a Relevant Person regarding record keeping?",
    height=90,
)
top_n = st.slider("Top passages to retrieve", min_value=1, max_value=10, value=5)

if st.button("Ask PolicyGuard", type="primary"):
    if not query.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Searching regulations and verifying citations..."):
            try:
                resp = requests.post(
                    API_URL,
                    json={"query": query.strip(), "top_n": top_n},
                    timeout=60,
                )
                resp.raise_for_status()
                data = resp.json()

                if data.get("insufficient_evidence"):
                    st.error("Refused — Insufficient regulatory evidence in retrieved passages.")
                else:
                    st.success("Grounded answer returned")

                st.subheader("Answer")
                st.write(data.get("answer", ""))

                citations = data.get("citations", [])
                if citations:
                    st.subheader(f"Verified Citations ({len(citations)})")
                    for c in citations:
                        with st.expander(f"Document {c['document_id']} — Passage {c['passage_id']}"):
                            st.markdown(f"> {c['quote']}")
            except Exception as exc:
                st.error(f"API error: {exc}. Make sure FastAPI is running on {API_URL}.")