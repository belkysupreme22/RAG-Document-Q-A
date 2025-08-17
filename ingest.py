import os
import argparse
from langchain.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from helpers.vectorstore import HuggingFaceEmbeddings, FAISS

def load_documents(data_path):
    docs = []
    # Load all text files
    loader = DirectoryLoader(data_path, glob="**/*.txt", loader_cls=TextLoader)
    docs.extend(loader.load())
    # Load all PDFs
    loader = DirectoryLoader(data_path, glob="**/*.pdf", loader_cls=PyPDFLoader)
    docs.extend(loader.load())
    return docs

def main(dataset):
    data_path = os.path.join("data", dataset)
    if not os.path.exists(data_path):
        raise ValueError(f"No dataset found at {data_path}")

    docs = load_documents(data_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectordb = FAISS.from_documents(chunks, embeddings)

    save_path = os.path.join("indexes", dataset)
    os.makedirs(save_path, exist_ok=True)
    vectordb.save_local(save_path)
    print(f"✅ Indexed {len(chunks)} chunks into {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, help="Name of dataset folder inside data/")
    args = parser.parse_args()
    main(args.dataset)
