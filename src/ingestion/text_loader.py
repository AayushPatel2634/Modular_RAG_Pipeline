from pathlib import Path
from langchain_community.document_loaders import DirectoryLoader, TextLoader


def load_text_documents(directory: str | None = None):
    """Load all text documents from the project data folder."""
    project_root = Path(__file__).resolve().parents[2]
    folder = Path(directory) if directory else project_root / "data" / "test_files"
    dir_loader = DirectoryLoader(
        str(folder),
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=False,
    )
    return dir_loader.load()


if __name__ == "__main__":
    documents = load_text_documents()
    print(f"Loaded {len(documents)} text documents")
    for doc in documents[:2]:
        print(doc.metadata)
