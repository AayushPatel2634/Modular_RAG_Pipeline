from src.embeddings.embedding_manager import embedding_manager
from src.vectorstore.vector_store import VectorStore
from src.retriveal.retriever import RAGRetriever
from src.LLM.groq_client import llm
from src.pipelines.advanced_rag import rag_advanced
from src.ingestion.text_loader import load_text_documents
from src.ingestion.pdf_loader import load_pdf_documents


def load_and_index_documents(vector_store):
    """Populate the vector store if it is empty."""
    try:
        if vector_store.collection.count() > 0:
            print("Vector store already contains indexed documents.")
            return

        text_docs = load_text_documents()
        pdf_docs = load_pdf_documents()
        documents = text_docs + pdf_docs

        if not documents:
            print("No documents found in data folders to index.")
            return

        texts = [doc.page_content for doc in documents]
        embeddings = embedding_manager.generate_embeddings(texts)
        vector_store.add_documents(documents, embeddings)
    except Exception as exc:
        print(f"Error indexing documents: {exc}")


vector_store = VectorStore()
load_and_index_documents(vector_store)
retriever = RAGRetriever(vector_store, embedding_manager)

question = input("Ask: ")
result = rag_advanced(
    question,
    retriever,
    llm,
    top_k=3,
    min_score=0.1,
    return_context=True,
)

print("Answer:", result["answer"])
print("Sources:", result["sources"])
print("Confidence:", result["confidence"])
if "context" in result:
    print("Context preview:", result["context"][:300])