from src.embeddings.embedding_manager import EmbeddingManager
from src.vectorstore.vector_store import VectorStore
from src.retriveal.retriever import RAGRetriever
from src.LLM.groq_client import llm
from src.pipelines.advanced_rag import rag_advanced


embedding_manager = EmbeddingManager()

vector_store = VectorStore()

retriever = RAGRetriever(
    vector_store,
    embedding_manager
)

llm = llm()

rag = rag_advanced(
    retriever,
    llm
)

question = input("Ask : ")

answer = rag.query(question)

print(answer)