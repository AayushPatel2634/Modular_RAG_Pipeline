# 🚀 Production RAG System

A modular Retrieval-Augmented Generation (RAG) system built from scratch using Python, LangChain, ChromaDB, Sentence Transformers, and Groq LLM.

This project demonstrates the complete RAG pipeline including document ingestion, embedding generation, vector database indexing, semantic search, context retrieval, and LLM-powered question answering.

---

# 📌 Features

- Document Loading
  - Text Loader
  - PDF Loader

- Embedding Generation
  - Sentence Transformers
  - all-MiniLM-L6-v2

- Vector Database
  - ChromaDB
  - Persistent Storage

- Semantic Search
  - Top-K Retrieval
  - Similarity Filtering

- LLM Integration
  - Groq API
  - Llama 3.1

- RAG Pipelines
  - Simple RAG
  - Advanced RAG
  - Streaming RAG

- Source Citation

- Confidence Score

- Query History

- Modular Project Architecture

---

# 🏗 Project Architecture

```
PDF Documents
      │
      ▼
Document Loader
      │
      ▼
Text Chunking
      │
      ▼
Sentence Transformer
      │
      ▼
Embeddings
      │
      ▼
ChromaDB
      │
      ▼
Retriever
      │
      ▼
Prompt Builder
      │
      ▼
Groq LLM
      │
      ▼
Final Answer
```

---

# 📂 Project Structure

```
RAG_Project/
│
├── app.py
├── config.py
├── README.md
├── requirements.txt
│
├── data/
│   ├── books_pdf/
│   ├── test_files/
│   └── vector_store/
│
├── src/
│   ├── ingestion/
│   ├── embeddings/
│   ├── vectorstore/
│   ├── retrieval/
│   ├── llm/
│   ├── pipelines/
│   └── utils/
│
└── notebooks/
```

---

# 🛠 Technologies Used

- Python
- LangChain
- ChromaDB
- Sentence Transformers
- HuggingFace
- Groq API
- Llama 3.1
- NumPy
- PyMuPDF
- dotenv

---

# ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/yourusername/rag-from-scratch.git

cd rag-from-scratch
```

Create virtual environment

```bash
python -m venv venv
```

Activate environment

Windows

```bash
venv\Scripts\activate
```

Linux / macOS

```bash
source venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# 🔑 Environment Variables

Create a `.env` file

```
GROQ_API_KEY=your_api_key
```

---

Note: Users needs to build the vector database after cloning the project. 

# ▶️ Running the Project

```bash
python app.py
```

Example

```
Question:
What is Machine Learning?

Answer:
Machine Learning is a subset of Artificial Intelligence...
```

---

# 📚 Modules

### Document Ingestion

Loads text and PDF documents into LangChain Documents.

---

### Embedding Generation

Converts text into dense vector embeddings using Sentence Transformers.

---

### Vector Store

Stores embeddings inside ChromaDB for semantic retrieval.

---

### Retriever

Finds the most relevant documents using vector similarity search.

---

### RAG Pipeline

Combines retrieved context with the user query and generates an answer using Groq LLM.

---

# 📊 Future Improvements

- Hybrid Search (BM25 + Dense Retrieval)
- Reranking Models
- Metadata Filtering
- Multi-Query Retrieval
- Parent Document Retriever
- FAISS Support
- Pinecone Support
- Weaviate Support
- Qdrant Support
- Streaming Responses
- Conversation Memory
- FastAPI Backend
- Streamlit Frontend
- Docker Deployment
- Kubernetes Deployment

---

# 🎯 Learning Objectives

This project demonstrates practical implementation of:

- Retrieval-Augmented Generation (RAG)
- Vector Databases
- Semantic Search
- Embedding Models
- Prompt Engineering
- LLM Integration
- Modular Python Architecture
- Production-ready Project Structure

---

# 🤝 Contributing

Contributions, issues, and feature requests are welcome.

Feel free to fork the repository and submit a pull request.

---

# 📜 License

This project is licensed under the MIT License.

---

# 👨‍💻 Author

**Aayush Patel**

GitHub: https://github.com/AayushPatel2634

LinkedIn: https://www.linkedin.com/in/aayush-patel-66399b415/
