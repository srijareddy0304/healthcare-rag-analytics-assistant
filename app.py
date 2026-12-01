import streamlit as st
from src.data_loader import load_data
from src.documents import build_documents
from src.local_rag import LocalRAG

st.set_page_config(page_title="Healthcare RAG Assistant", page_icon="🩺", layout="wide")
st.title("Healthcare Analytics Assistant")
st.caption("Synthetic adherence and claims data only — not for clinical use.")
patients, claims = load_data()
documents = build_documents(patients, claims)

with st.sidebar:
    mode = st.radio("Mode", ["Local TF-IDF", "OpenAI + ChromaDB"])
    top_k = st.slider("Retrieved records", 1, 8, 4)
    st.info("Do not enter real patient information.")

question = st.text_input("Ask about adherence or claims", placeholder="Which patients have low medication adherence?")
if st.button("Ask", type="primary", disabled=not question.strip()):
    try:
        if mode == "Local TF-IDF":
            result = LocalRAG(documents).answer(question, top_k)
        else:
            from src.openai_rag import answer_with_openai
            result = answer_with_openai(question, documents, top_k)
        st.subheader("Answer")
        st.write(result["answer"])
        st.subheader("Retrieved evidence")
        for idx, source in enumerate(result["sources"], 1):
            with st.expander(f"Source {idx} — {source['metadata'].get('patient_id', 'record')}"):
                st.write(source["text"])
                if source.get("score") is not None:
                    st.caption(f"TF-IDF similarity: {source['score']:.3f}")
    except Exception as exc:
        st.error(str(exc))

left, right = st.columns(2)
with left:
    st.metric("Synthetic patients", len(patients))
    st.dataframe(patients, use_container_width=True, hide_index=True)
with right:
    st.metric("Synthetic claims", len(claims))
    st.dataframe(claims, use_container_width=True, hide_index=True)
