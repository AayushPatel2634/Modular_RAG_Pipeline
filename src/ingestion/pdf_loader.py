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