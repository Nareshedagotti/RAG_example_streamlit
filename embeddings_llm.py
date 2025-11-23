# embeddings_llm.py
from typing import List
from langchain_core.embeddings import Embeddings

from config import client, EMBEDDING_MODEL, LLM_MODEL


class GoogleGeminiEmbeddings(Embeddings):
    """
    LangChain-compatible embeddings using Google Gemini embed_content.
    """

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        # Batch embedding
        result = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=texts,
        )
        # Each item in result.embeddings is a ContentEmbedding with .values (the vector)
        return [emb.values for emb in result.embeddings]

    def embed_query(self, text: str) -> List[float]:
        result = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=[text],
        )
        return result.embeddings[0].values


def generate_answer(question: str, context: str) -> str:
    """
    Call Gemini LLM with retrieved context + user question.
    """
    prompt = f"""
You are a helpful assistant answering questions based ONLY on the provided context.

Context:
{context}

Question:
{question}

If the answer is not in the context, say you don't find it in the document.
    """.strip()

    response = client.models.generate_content(
        model=LLM_MODEL,
        contents=prompt,
    )
    # response.text is the combined text output
    return response.text
