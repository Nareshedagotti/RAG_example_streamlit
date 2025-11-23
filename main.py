# app.py
import streamlit as st

from vectorstore import load_vectorstore, save_vectorstore
from rag_pipeline import build_rag_index, answer_question_with_rag


st.set_page_config(page_title="Gemini RAG Demo", layout="wide")


def init_session_state():
    if "vectorstore" not in st.session_state:
        st.session_state.vectorstore = None
    if "docs_loaded" not in st.session_state:
        st.session_state.docs_loaded = False


def main():
    init_session_state()

    st.title("📄🔍 RAG over your documents (LangChain + Gemini)")
    st.write("Upload docs in the sidebar and ask questions about them.")

    # Sidebar: upload + build index
    with st.sidebar:
        st.header("Upload documents")
        uploaded_files = st.file_uploader(
            "Upload PDF or TXT files",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
        )

        build_btn = st.button("Build / Rebuild Index")

        if build_btn:
            if not uploaded_files:
                st.warning("Please upload at least one file.")
            else:
                with st.spinner("Building RAG index..."):
                    vs = build_rag_index(uploaded_files)
                    st.session_state.vectorstore = vs
                    st.session_state.docs_loaded = True
                    # optional: persist to disk
                    save_vectorstore(vs)
                st.success("Index built!")

        st.markdown("---")
        if st.button("Load existing index from disk"):
            vs = load_vectorstore()
            if vs is None:
                st.error("No saved index found on disk.")
            else:
                st.session_state.vectorstore = vs
                st.session_state.docs_loaded = True
                st.success("Loaded index from disk.")

    # Main area: query
    st.subheader("Ask a question")
    question = st.text_input(
        "Ask something about your uploaded documents:",
        placeholder="e.g., Summarize the key points of the PDF...",
    )

    if st.button("Run RAG query"):
        if not st.session_state.docs_loaded or st.session_state.vectorstore is None:
            st.error("Please upload documents and build/load the index first.")
        elif not question.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Thinking..."):
                answer, docs = answer_question_with_rag(
                    st.session_state.vectorstore, question
                )
            st.markdown("### Answer")
            st.write(answer)

            with st.expander("Show retrieved context chunks"):
                for i, d in enumerate(docs, start=1):
                    st.markdown(f"**Chunk {i} — {d.metadata.get('source','')}**")
                    st.write(d.page_content)


if __name__ == "__main__":
    main()
