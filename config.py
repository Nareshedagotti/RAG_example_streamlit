# config.py
import os
from google import genai
import streamlit as st

api_key = st.secrets.get("GEMINI_API_KEY")


client = genai.Client(api_key=api_key)  # picks up API key from env

EMBEDDING_MODEL = "gemini-embedding-001"
LLM_MODEL = "gemini-2.5-flash"

# Chunking params
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
