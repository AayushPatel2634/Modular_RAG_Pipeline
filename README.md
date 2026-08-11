# RAG Project

A lightweight Retrieval-Augmented Generation (RAG) application built with Python, LangChain, ChromaDB, Sentence Transformers, and Groq.

This project loads documents from local text and PDF files, converts them into embeddings, stores them in a persistent vector database, and answers questions using a retrieval pipeline with a Groq LLM.

## Features

- Text and PDF ingestion
- Embedding generation with SentenceTransformers
- ChromaDB persistent vector storage
- Query retrieval with similarity search
- Advanced RAG answer generation
- Source confidence and context preview
- Modular project structure for experimentation

## Project structure

```text
RAG/
├── main.py
├── config.py
├── README.md
├── requirements.txt
├── pyproject.toml
├── data/
│   ├── books_pdf/
│   ├── test_files/
│   └── vector_store/
├── src/
│   ├── embeddings/
│   ├── ingestion/
│   ├── LLM/
│   ├── pipelines/
│   ├── retriveal/
│   └── vectorstore/
└── notebook/
```

## Tech stack

- Python
- LangChain
- ChromaDB
- SentenceTransformers
- Hugging Face Hub
- Groq LLM API
- PyMuPDF / PDF loaders

## Setup

1. Clone the repository.
2. Create and activate a virtual environment.

```bash
python -m venv .venv
.venv\Scripts\activate
```

3. Install dependencies.

```bash
pip install -r requirements.txt
```

4. Create a `.env` file in the project root with your Groq API key.

```env
GROQ_API_KEY=your_api_key_here
```

5. Ensure the project has data in the folders below:

- `data/test_files/`
- `data/books_pdf/`

## Running the app

Run the main application:

```bash
python main.py
```

The app will:

- initialize the embedding model
- initialize the persistent vector store
- automatically load and index available documents if the collection is empty
- ask for a question
- retrieve relevant context
- generate an answer with the Groq model

## Example

```text
Ask: what is java
```

Output includes:

- answer
- sources
- confidence
- context preview

## Data flow

```text
Documents -> Loader -> Embeddings -> ChromaDB -> Retriever -> LLM -> Final answer
```

## Important behavior

The vector store is persistent, so documents are indexed once and reused on later runs.

If the collection is empty, the app will automatically attempt to index local documents. If there are no files in the configured folders, no context will be found.

## Troubleshooting

### No relevant context found

This usually means the vector store is empty.

Check:

- `data/test_files` contains `.txt` files
- `data/books_pdf` contains `.pdf` files
- `data/vector_store` is writable
- the app has run once and indexed the documents

### Model download warnings

The app may display a warning about unauthenticated Hugging Face requests. This is not fatal. It only affects rate limits and download speed.

You can optionally set a Hugging Face token:

```env
HF_TOKEN=your_token_here
```

### Groq errors

Verify that your Groq API key is valid and included in `.env`:

```env
GROQ_API_KEY=your_api_key_here
```

## Notes

- The project uses a persistent Chroma collection named `pdf_documents`.
- The embedding model is `all-MiniLM-L6-v2`.
- Retrieval quality depends on the quality and quantity of indexed documents.

## License

This project is for learning and experimentation purposes.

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
