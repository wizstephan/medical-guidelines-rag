"""A small web page for asking questions. It calls the FastAPI service.

streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import os

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.set_page_config(page_title="WHO guidelines assistant", page_icon="🩺", layout="centered")
st.title("🩺 WHO guidelines assistant")
st.caption(
    "Answers only from public WHO guidelines (hypertension 2021, physical activity 2020), "
    "in English or French, with the page each fact comes from. Not medical advice."
)

with st.sidebar:
    pipeline = st.radio(
        "Pipeline",
        ["improved", "naive"],
        help="improved = keyword + meaning search, reranker and a 'not in the documents' check. "
        "naive = meaning search only.",
    )
    st.markdown("**Try:**")
    examples = [
        "At what blood pressure should drug treatment start for adults without other conditions?",
        "How much physical activity is recommended for adults aged 18 to 64?",
        "Combien de minutes d'activité physique par jour pour les enfants et adolescents ?",
        "What is the recommended dose of paracetamol for a fever?",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state["q"] = ex

question = st.text_input("Your question", key="q")
if st.button("Ask", type="primary") and question.strip():
    with st.spinner("Searching the guidelines..."):
        try:
            r = httpx.post(
                f"{API_URL}/ask", json={"question": question, "pipeline": pipeline}, timeout=120
            )
            r.raise_for_status()
            data = r.json()
        except Exception as exc:
            st.error(f"The API did not answer: {exc}")
            st.stop()
    (st.success if data["found"] else st.warning)(data["answer"])
    if data["citations"]:
        st.subheader("Sources")
        for c in data["citations"]:
            icon = "✅" if c["verified"] else "⚠️"
            st.markdown(f"{icon} **{c['title']}**, page {c['page']}  \n> {c['quote']}")
    st.caption(f"{data['retriever']} · {data['latency_s']} s")
