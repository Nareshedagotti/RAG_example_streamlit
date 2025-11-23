# rag_pipeline.py
from typing import Tuple, List
from io import BytesIO

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from config import CHUNK_SIZE, CHUNK_OVERLAP
from vectorstore import build_vectorstore
from embeddings_llm import generate_answer


def extract_text_from_pdf(file_bytes: BytesIO) -> str:
    reader = PdfReader(file_bytes)
    texts = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        texts.append(page_text)
    return "\n".join(texts)


def extract_text_from_txt(file_bytes: BytesIO) -> str:
    return file_bytes.read().decode("utf-8", errors="ignore")


def load_documents(uploaded_files) -> List[Document]:
    """
    uploaded_files: list of streamlit UploadedFile
    """
    docs: List[Document] = []
    for f in uploaded_files:
        name = f.name
        suffix = name.lower().split(".")[-1]

        if suffix == "pdf":
            raw_text = extract_text_from_pdf(f)
        elif suffix in ("txt", "md"):
            raw_text = extract_text_from_txt(f)
        else:
            # Fallback: try treating as text
            raw_text = extract_text_from_txt(f)

        doc = Document(page_content=raw_text, metadata={"source": name})
        docs.append(doc)
    return docs


def chunk_documents(docs: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
    )
    return splitter.split_documents(docs)


def build_rag_index(uploaded_files):
    """
    Full pipeline:
      files -> raw docs -> chunks -> vectorstore
    """
    docs = load_documents(uploaded_files)
    chunks = chunk_documents(docs)
    vs = build_vectorstore(chunks)
    return vs


def answer_question_with_rag(vs, question: str, k: int = 4) -> Tuple[str, List[Document]]:
    # Option 1: use vectorstore directly (simplest & most robust)
    docs = vs.similarity_search(question, k=k)

    # If you prefer retriever style, you could also do:
    # retriever = vs.as_retriever(search_kwargs={"k": k})
    # docs = retriever.invoke(question)

    context = "\n\n".join(
        [f"[{i+1}] {d.metadata.get('source', '')}\n{d.page_content}" for i, d in enumerate(docs)]
    )

    answer = generate_answer(question, context)
    return answer, docs
