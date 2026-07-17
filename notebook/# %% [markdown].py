# %% [markdown]
# Data Ingestion

# %%
from langchain_core.documents import Document

# %%
doc = Document(
    page_content = "This is a test document.",
    metadata = {
            "source": "test_document.txt",
            "page": 10,
            "author": "aayush patel",
            "date": "2023-10-01"
    }
)
doc

# %%
###creation a simple text file
import os 
os.makedirs("../data/test_files", exist_ok=True)

# %%
sample_text = { 
    "../data/test_files/python_intro.txt" : """Python Programming Introduction
    
    Python is high-level, interpreted programming language known for its simplicity and readability. It supports multiple programming paradigms,
    including procedural, object-oriented, and functional programming. Python is widely used in web development, data analysis, artificial intelligence,
    scientific computing, and more.

    key features:
    -easy to learn and use
    -extensive standard library
    -cross-platform compatibility
    -strong community support

    python is widely used in webdevelopment, data science, artificial intelligence and automation.""",

    "../data/test_files/machine_learning.txt" : """Machine learning Basics

    Machine Learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed. 
    It foceses on developing computer programs that can access data and use it to learn for themselves.

    Types of Machine Learning:
    -Supervised Learning: The model is trained on labeled data, where the input-output pairs are provided.
    -Unsupervised Learning: The model is trained on unlabeled data
    -Reinforcement Learning: The model learns by interacting with an environment and receiving feedback in the form of rewards or penalties.

    Application includes image recognition, speech processing, natural language processing, and more. Python's versatility and ease of use make it a 
    popular choice for both beginners and experienced developers.

    """
}


for file_path, content in sample_text.items():
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(content)

print("Sample text files created successfully.")

# %%
###TextLoader

from langchain_community.document_loaders import TextLoader

loader = TextLoader("../data/test_files/python_intro.txt",encoding="utf-8")
documents = loader.load()
print(documents)



# %%
### DirectoryLoader

from langchain_community.document_loaders import DirectoryLoader
from langchain_community.document_loaders import TextLoader

### load all text files from the directory
dir_loader = DirectoryLoader(    
    "../data/test_files",
    glob = "**/*.txt", #pattern to match all text files in the directory 
    loader_cls=TextLoader, #loader class to use for loading the files
    loader_kwargs={"encoding": "utf-8"},
    show_progress=False
)
documents = dir_loader.load()
documents

# %%
###PDF loader

from langchain_community.document_loaders import DirectoryLoader
from langchain_community.document_loaders import PyPDFLoader,PyMuPDFLoader

### load all PDF files from the directory
dir_loader = DirectoryLoader(    
    "../data/books_pdf",
    glob = "**/*.pdf", #pattern to match all PDF files in the directory
    loader_cls=PyMuPDFLoader, #loader class to use for loading the files,
    show_progress=False
)
Chunks = dir_loader.load()
Chunks

# %% [markdown]
# ###Embedding and vectorDB

# %%
import numpy as np
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings 
import uuid
from typing import List, Dict, Any, Tuple
from sklearn.metrics.pairwise import cosine_similarity



# %%
import numpy as np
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


# %% [markdown]
# Vectore Store

# %%
import os
import numpy as np
import chromadb
import uuid
from typing import List, Any

class VectorStore:
    """Manages document embeddings in chromadb vector store"""

    def __init__(self, collection_name: str = "pdf_documents", persist_directory: str = "../data/vector_store"):
        """
        Initializes the vector store manager

        args:
        collection_name: str : name of the collection in chromadb to store document embeddings
        persist_directory: str : directory path to persist the vector store data
        """
        self.collection_name = collection_name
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
        

vectorstore = VectorStore()
vectorstore
            


# %%
Chunks

# %%
#Convert text in embeddings
texts = [doc.page_content for doc in Chunks]

#Generate embeddings for the texts
embeddings = embedding_manager.generate_embeddings(texts)

#Store it in vectore database
vectorstore.add_documents(Chunks, embeddings)

# %%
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

rag_retriever = RAGRetriever(vectorstore,embedding_manager)
rag_retriever


# %%
rag_retriever.retrieve("The Evolution of Java")

# %% [markdown]
# Integration Vectordb context pipline with LLM output

# %%
###simple rag pipline with groq LLM

from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv

# Load variables from .env into the system environment
load_dotenv()

###initialize groq LLM(set your API key in environment)
GROQ_API_KEY=os.getenv("GROQ_API_KEY")

llm=ChatGroq(groq_api_key =GROQ_API_KEY, model_name = "llama-3.1-8b-instant", temperature = 0.1, max_tokens= 1024)

#Simple RAG function: retrieve context + generate response
def rag_simple(query, retriever, llm, top_k=3):
    ##retrieve the context
    results = retriever.retrieve(query, top_k=top_k)
    context = "\n\n".join([doc['content'] for doc in results]) if results else ""
    if not context:
        return "no relevant context found to answer the question"
    
    ##generate the answer using groq llm

    prompt=f"""use the following context to answer the question concisely.
        context:
        {context}
        
        question:{query}   

        Answer:"""
    
    response = llm.invoke([prompt.format(context=context,query=query)])
    return response.content



# %%
answer = rag_simple("what is java",rag_retriever, llm)
print(answer)

# %% [markdown]
# Enhanced RAG pipline feature 

# %%
#----Enhanced RAG pipline feature----

def rag_advanced(query, retriever, llm, top_k=5, min_score=0.2, return_context=False):
    """
    RAG pipline with extra features:
    - Return answers ,sources ,confidence score and optionally full context.
    """

    results = retriever.retrieve(query, top_k=top_k , score_threshold=min_score)
    if not results:
        return {"answer":"no relevant context found", "sources":[] , "confidence":0.0 , "context": ''}
    
    #prepare context and sources
    context = "\n\n".join([doc['content'] for doc in results])
    sources = [{
        'source':doc['metadata'].get('source_file', doc['metadata'].get('source','unknown')),
        'page':doc['metadata'].get('page','unknown'),
        'score':doc['similarity_score'],
        'preview':doc['content'][:300]+'...'
    } for doc in results]
    confidence = max(doc['similarity_score'] for doc in results)


    #Generate answer
    prompt = f"use the following context to answer the question concisely.\ncontext:\n{context}\n\nQuestion: {query}\n\nAnswer:"

    response = llm.invoke([prompt.format(context=context,query=query)])

    output = {
        "answer" : response.content,
        "sources" : sources ,
        "confidence" : confidence
    }

    if return_context:
        output['context']= context
    return output


#example
result = rag_advanced("what is java",rag_retriever,llm, top_k=3,min_score=0.1,return_context=True)
print('answer:', result['answer'])
print('sources:', result['sources'])
print('confidence:', result['confidence'])
print('context preview:', result['context'][:300])


# %%
#Advance RAG pipeline: Streaming ,Citation ,History ,Summeriazation...
from typing import List, Dict, Any
import time

class ADVANCERAGPipeline:

    def __init__(self, retriever, llm):
        self.retriever = retriever
        self.llm = llm
        self.history = [] #store query history

    def query(self, question: str, top_k: int=5, min_score: float=0.2, stream: bool= False, summerize: bool=False):
        #Retrieve relevant document
        results = self.retriever.retrieve(question, top_k=top_k, score_threshold=min_score)
        if not results:
            answer = "no relevant context found"
            sources = []
            context = ""
        else:
            context = "\n\n".join([doc['content'] for doc in results])
            sources = [{
                'source': doc['metadata'].get('source_file',doc['metadata'].get('source','unknown')),
                'page': doc['metadata'].get('page','unknown'),
                'score': doc['similarity_score'],
                'preview': doc['content'][:120]+ '...'
                
            }for doc in results]

            #streaming answer stimulation
            prompt = f"""use the following context to answer the question concisely.\ncontext:\n{context}\n\nQuestion: {question}"""
            if stream:
                print("streaming answer:")
                for i in range(0, len(prompt), 80):
                    print(prompt[i:i+80], end='', flush= True)
                    time.sleep(0.05)
                print()
            response=self.llm.invoke([prompt.format(context=context, question= question)])
            answer= response.content

        #add citation to answer
        citations =[f"[{i+1}] {src['source']}(page{src['page']})" for i ,src in enumerate(sources)]
        answer_with_citation= answer + "\n\ncitation:\n" + "\n".join(citations) if citations else answer

        #optionally summerize answer
        if summerize and answer:
            summery_prompt = f"summerize the following answer in 2 sentences:\n{answer}"
            summery_resp = self.llm.invoke([summery_prompt])
            summary = summery_resp.content

        #store query history
        self.history.append({
            'question':question,
            'answer': answer,
            'sources': sources,
            'summary':summary,
        })

        return {
            'question': question,
            'answer': answer_with_citation,
            'sources':sources,
            'summary':summary, 
            'history':self.history

        }
#Example usage
adv_rag = ADVANCERAGPipeline(rag_retriever, llm)
result = adv_rag.query('what is java', top_k=3, min_score=0.1, stream=True, summerize=True)
print("\n Final answer:", result['answer'])
print("summary:", result['summary'])
print("History:", result['history'][-1])




