import os
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from helpers.retriever import create_retriever

def create_qa_chain(vectordb):
    """
    Returns a RetrievalQA chain using Groq LLM.
    """
    retriever = create_retriever(vectordb)

    llm = ChatGroq(
        groq_api_key=os.getenv("GROQ_API_KEY"),
        model_name="llama-3.1-8b-instant",
        temperature=0
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff"
    )

    return qa_chain
