# vectorstore.py
from typing import List, Optional
import os

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from embeddings_llm import GoogleGeminiEmbeddings

VECTORSTORE_DIR = "faiss_store"


def build_vectorstore(docs: List[Document]) -> FAISS:
    embeddings = GoogleGeminiEmbeddings()
    vs = FAISS.from_documents(docs, embeddings)
    return vs


def save_vectorstore(vs: FAISS, path: str = VECTORSTORE_DIR) -> None:
    os.makedirs(path, exist_ok=True)
    vs.save_local(path)


def load_vectorstore(path: str = VECTORSTORE_DIR) -> Optional[FAISS]:
    if not os.path.exists(path):
        return None
    embeddings = GoogleGeminiEmbeddings()
    return FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)
