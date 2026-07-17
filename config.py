import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

VECTOR_DB_PATH = "data/vector_store"

COLLECTION_NAME = "pdf_documents"

LLM_MODEL = "llama-3.1-8b-instant"