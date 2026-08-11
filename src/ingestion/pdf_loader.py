from pathlib import Path
from langchain_community.document_loaders import DirectoryLoader, PyMuPDFLoader


def load_pdf_documents(directory: str | None = None):
    """Load all PDF documents from the project data folder."""
    project_root = Path(__file__).resolve().parents[2]
    folder = Path(directory) if directory else project_root / "data" / "books_pdf"
    dir_loader = DirectoryLoader(
        str(folder),
        glob="**/*.pdf",
        loader_cls=PyMuPDFLoader,
        show_progress=False,
    )
    return dir_loader.load()


if __name__ == "__main__":
    documents = load_pdf_documents()
    print(f"Loaded {len(documents)} PDF documents")
    for doc in documents[:2]:
        print(doc.metadata)
