# config.py
import os
from google import genai
from dotenv import load_dotenv

# Load variables from .env
load_dotenv()

# Pick key from env
api_key = os.getenv("GEMINI_API_KEY") 


client = genai.Client(api_key=api_key)  # picks up API key from env

EMBEDDING_MODEL = "gemini-embedding-001"
LLM_MODEL = "gemini-2.5-flash"

# Chunking params
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
