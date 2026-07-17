from langchain_community.document_loaders import DirectoryLoader
from langchain_community.document_loaders import TextLoader

### load all text files from the directory
### DirectoryLoader
dir_loader = DirectoryLoader(    
    "../data/test_files",
    glob = "**/*.txt", #pattern to match all text files in the directory 
    loader_cls=TextLoader, #loader class to use for loading the files
    loader_kwargs={"encoding": "utf-8"},
    show_progress=False
)
documents = dir_loader.load()

###TextLoader

loader = TextLoader("../data/test_files/python_intro.txt",encoding="utf-8")
documents = loader.load()