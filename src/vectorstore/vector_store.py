import os
from pathlib import Path
import numpy as np
import chromadb
import uuid
from typing import List, Any

class VectorStore:
    """Manages document embeddings in chromadb vector store"""

    def __init__(self, collection_name: str = "pdf_documents", persist_directory: str | None = None):
        """
        Initializes the vector store manager

        args:
        collection_name: str : name of the collection in chromadb to store document embeddings
        persist_directory: str : directory path to persist the vector store data
        """
        self.collection_name = collection_name
        if persist_directory is None:
            project_root = Path(__file__).resolve().parents[2]
            self.persist_directory = str(project_root / "data" / "vector_store")
        else:
            self.persist_directory = persist_directory
        self.client = None
        self.collection = None
        self._initialize_vector_store()


    def _initialize_vector_store(self):
        """initalizes the chromadb client and collection for storing document embeddings"""

        try:

            #create persistant chromadb client
            os.makedirs(self.persist_directory, exist_ok=True)
            self.client = chromadb.PersistentClient(path = self.persist_directory)

            #get or create collection
            self.collection = self.client.get_or_create_collection(
                name = self.collection_name,
                metadata = {"description": "pdf document embedding for RAG"}
            )
            print(f"Vector store initialized successfullly.Collection: {self.collection_name}")
            print(f"Existinig documents in collection: {self.collection.count()}")

        except Exception as e:
            print(f"error initializing vector store: {e}")
            raise


    def add_documents(self, documents: List[Any], embeddings: np.ndarray):
        """
        Adds documents and their embeddings to the vector store
        
        args:
            documents: List[Any]: List of document objects to add
            embeddings: np.ndarray: Array of embeddings for the documents

        """

        if len(documents) != len(embeddings):
            raise ValueError("Number of documents and embeddings must be the same")
        

        print(f"Adding {len(documents)} documents to vector store")

        #prepare data for chromadb collection

        ids = []
        metadatas = []
        documents_texts = []
        embeddings_list = []

        #Generate unique ids
        for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
            doc_id = f"docs_{uuid.uuid4().hex[:8]}_{i}"
            ids.append(doc_id)

            #prepare metadata
            metadata = dict(doc.metadata)
            metadata["doc_index"] = i
            metadata["count_length"] = len(doc.page_content)
            metadatas.append(metadata)

            #document content
            documents_texts.append(doc.page_content)

            #embeddings
            embeddings_list.append(embedding.tolist())

        try:
            self.collection.add(
                ids = ids,
                metadatas = metadatas,
                documents = documents_texts,
                embeddings = embeddings_list
            )
            print(f"succesfully added {len(documents)} documents to vectore store.")
            print(f"total documents in collection: {self.collection.count()}")

        except Exception as e:
            print(f"error adding documents to vector store: {e}")
            raise
        
