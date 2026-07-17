import numpy as np
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings 
import uuid
from typing import List, Dict, Any, Tuple
from sklearn.metrics.pairwise import cosine_similarity

class EmbeddingManager:
    """handles document embedding generation using sentence transformer"""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"): #hugging face model name
        """
        Initializes the embedding manager

        args:
        model_name: str : name of the sentence transformer model(hugging face) to use for embedding generation
        """
        self.model_name = model_name
        self.model = None
        self._load_model()

    def _load_model(self):
        """ loads the sentence transformer model for embedding generation"""
        try:
            print(f"Load embedding model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            print(f"Model loaded successfully, Embedding dimention: {self.model.get_embedding_dimension()}")
        except Exception as e:
            print(f"error loading model: {self.model_name}, error: {e}")
            raise

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Generates embeddings for a list of texts

        args:
        texts: List[str] : list of texts strings to generate embeddings for

        returns:
        np.ndarray : numpy array of embeddings with shape (len(texts), embedding_dimension)
        """
        if not self.model:
            raise ValueError("Model not loaded, cannot generate embeddings")
        
        print(f"Generating embeddings for {len(texts)} texts")
        
        embeddings = self.model.encode(texts, show_progress_bar=True)
        print(f"Embeddings generated successfully, shape: {embeddings.shape}")
        return embeddings
    
###initialize the embedding manager

embedding_manager = EmbeddingManager()
embedding_manager 