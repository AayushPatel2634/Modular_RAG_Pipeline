###simple rag pipline with groq LLM

from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv

# Load variables from .env into the system environment
load_dotenv()

###initialize groq LLM(set your API key in environment)
GROQ_API_KEY=os.getenv("GROQ_API_KEY")

llm=ChatGroq(groq_api_key =GROQ_API_KEY, model_name = "llama-3.1-8b-instant", temperature = 0.1, max_tokens= 1024)

