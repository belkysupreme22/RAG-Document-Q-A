from langchain_community.vectorstores import FAISS
from langchain.schema import BaseRetriever, Document
from sentence_transformers import CrossEncoder
from helpers.vectorstore import get_vectordb
from pydantic import Field
from typing import List

# Reranker model
reranker_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

class RerankRetriever(BaseRetriever):
    """LangChain-compatible retriever that applies reranking."""
    base_retriever: BaseRetriever = Field(...)

    def get_relevant_documents(self, query: str) -> List[Document]:
        docs = self.base_retriever.get_relevant_documents(query)
        if not docs:
            return []
        scores = reranker_model.predict([(query, d.page_content) for d in docs])
        reranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in reranked]

def create_retriever(vectordb_or_path):
    # Load FAISS if given a path
    if isinstance(vectordb_or_path, str):
        vectordb = get_vectordb(vectordb_or_path)
    elif isinstance(vectordb_or_path, FAISS):
        vectordb = vectordb_or_path
    else:
        raise ValueError("create_retriever() requires FAISS object or path string")

    base_retriever = vectordb.as_retriever(search_kwargs={"k": 5})
    return RerankRetriever(base_retriever=base_retriever)
