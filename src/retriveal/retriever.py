
from src.vectorstore.vector_store import VectorStore
from src.embeddings.embedding_manager import EmbeddingManager, embedding_manager


class RAGRetriever:
    """Handles the query based retrieval from the vector store"""

    def __init__(self, vector_store: VectorStore, embedding_manager: EmbeddingManager):
        """
        Initializes the RAG retriever

        args:
            vector_store: vector store containing document embeddings
            embedding_manager: Manager for generating query embeddings

        """
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager

    def retrieve(self, query: str, top_k: int = 5, score_threshold: float = 0.0): # List[dict[str,Any]]:
        """ 
        Retrieve relevant document from the query

        args:
            query: the search query string
            top_k: number of top results to return
            score_threshold: Minimum similarity score threshold

        """

        print(f"Retrieving documents for query: {query}")
        print(f"Top_k: {top_k}, score threshold: {score_threshold}")

        #generate query embedding

        query_embedding = self.embedding_manager.generate_embeddings([query])[0]

        #search in vector store

        try:
            results = self.vector_store.collection.query(
                query_embeddings =[query_embedding.tolist()],
                n_results = top_k
            )

            #process results

            retrieved_docs = []
            if results ['documents'] and results ['documents'][0]:
                documents = results ['documents'][0]
                metadatas = results ['metadatas'][0]
                distances = results ['distances'][0]
                ids = results ['ids'][0]

                for i, (doc_id, document, metadata, distance) in enumerate(zip(ids, documents, metadatas, distances)):
                    #convert distance to similarity score (chromadb uses cosine distance)

                    similarity_score = 1 - distance

                    if similarity_score >= score_threshold:
                        retrieved_docs.append({
                            'id' : doc_id,
                            'content' : document,
                            'metadata' : metadata,
                            'similarity_score' : similarity_score,
                            'distance' : distance,
                            'rank' : i + 1
                        })
                
                print(f"Retrieved {len(retrieved_docs)} documents (after filtering)")
            
            else:
                print("No document found")

            return retrieved_docs
        
        except Exception as e:
            print(f"Error during retrieval: {e}")
            return []

vector_store = VectorStore()
rag_retriever = RAGRetriever(vector_store, embedding_manager)
