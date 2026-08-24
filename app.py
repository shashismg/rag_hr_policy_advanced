"""Streamlit UI for querying the ingested HR policy document.

Run with: uv run streamlit run app.py
"""

import streamlit as st
from dotenv import load_dotenv

from retrieve import answer_question
from config import QDRANT_PATH

load_dotenv()

st.set_page_config(page_title="AtliqAI HR Policy Assistant", page_icon="📄")
st.title("📄 AtliqAI HR Policy Assistant")
st.caption("Ask a question about AtliqAI's HR policies. Answers are grounded in hr_policies.txt.")

if not QDRANT_PATH.exists():
    st.error("No ingested data found. Run `uv run ingest.py` first to build the index.")
    st.stop()

question = st.text_input("Your question", placeholder="e.g. How many sick leaves am I entitled to?")

if st.button("Ask", type="primary") and question.strip():
    with st.spinner("Retrieving relevant policy sections and generating answer..."):
        result = answer_question(question)

    st.subheader("Answer")
    st.write(result["answer"])

    with st.expander(f"Retrieved policy excerpts ({len(result['chunks'])})"):
        for c in result["chunks"]:
            st.markdown(f"**{c['heading']}**  \n:gray[score: {c['score']:.3f}]")
            st.write(c["text"])
            st.divider()
