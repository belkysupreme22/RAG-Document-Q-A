import os
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# Initialize embeddings once (use HuggingFace model)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

def get_vectordb(index_path: str):
    """
    Load a FAISS vector store from disk or return None if it doesn't exist.

    Args:
        index_path (str): Path to the FAISS index directory.

    Returns:
        FAISS or None: Loaded FAISS vector store or None if not found.
    """
    if not isinstance(index_path, str):
        raise TypeError("index_path must be a string")

    if os.path.exists(index_path) and os.path.isdir(index_path):
        # Safe deserialization since we control the index
        vectordb = FAISS.load_local(
            index_path,
            embeddings,
            allow_dangerous_deserialization=True
        )
        return vectordb
    else:
        # Optionally, log a warning or info
        print(f"[INFO] FAISS index not found at {index_path}")
        return None
