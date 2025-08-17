import os
import streamlit as st
from dotenv import load_dotenv
from helpers.vectorstore import HuggingFaceEmbeddings, FAISS
from helpers.chain import create_qa_chain
from helpers.retriever import create_retriever
from helpers.splitter import split_documents
from langchain.document_loaders import PyPDFLoader, TextLoader

# ---------- Config ----------
st.set_page_config(page_title="RAG-Document Q&A", layout="wide")
load_dotenv()

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# ---------- Session State ----------
if "uploaded_docs" not in st.session_state:
    st.session_state.uploaded_docs = []

if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None

if "docs_processed" not in st.session_state:
    st.session_state.docs_processed = False

if "current_query" not in st.session_state:
    st.session_state.current_query = ""
    
if "current_response" not in st.session_state:
    st.session_state.current_response = ""

# ---------- Sidebar: Document Management ----------
with st.sidebar:
    st.subheader("Document Management")
    
    # Restrict multiple uploads: only allow if no document exists
    if not st.session_state.uploaded_docs:
        uploaded_files = st.file_uploader(
            "Upload a PDF or TXT file",
            type=["pdf", "txt"],
            accept_multiple_files=False,
            key="file_uploader"
        )
        
        if uploaded_files:
            file_path = os.path.join(UPLOAD_DIR, uploaded_files.name)
            with open(file_path, "wb") as f:
                f.write(uploaded_files.getbuffer())
            st.session_state.uploaded_docs.append(uploaded_files.name)
            st.session_state.docs_processed = False
    else:
        st.info("You must remove the existing document before uploading a new one.")

    # Show uploaded document
    st.subheader("Uploaded Document")
    docs_to_remove = []
    
    for name in st.session_state.uploaded_docs:
        cols = st.columns([0.8, 0.2])
        cols[0].write(f"📄 {name}")
        if cols[1].button("Remove", key=f"remove_{name}"):
            st.info("Removing document...")
            docs_to_remove.append(name)
            file_path = os.path.join(UPLOAD_DIR, name)
            if os.path.exists(file_path):
                os.remove(file_path)
            # Reset all states when documents are removed
            st.session_state.current_query = ""
            st.session_state.current_response = ""
            st.session_state.qa_chain = None
            st.session_state.docs_processed = False

    # Remove document from session state
    for name in docs_to_remove:
        st.session_state.uploaded_docs.remove(name)

# ---------- Document Processing ----------
if st.session_state.uploaded_docs and not st.session_state.docs_processed:
    with st.spinner("Processing document..."):
        try:
            all_docs = []
            for file_name in st.session_state.uploaded_docs:
                file_path = os.path.join(UPLOAD_DIR, file_name)
                if file_name.endswith(".pdf"):
                    loader = PyPDFLoader(file_path)
                else:
                    loader = TextLoader(file_path)
                all_docs.extend(loader.load())

            chunks = split_documents(all_docs)
            embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            vectordb = FAISS.from_documents(chunks, embeddings)
            st.session_state.qa_chain = create_qa_chain(vectordb)
            st.session_state.docs_processed = True
            st.success("Document processed successfully!")
        except Exception as e:
            st.error(f"Error processing document: {str(e)}")
            st.session_state.docs_processed = False

# ---------- Main Chat Interface ----------
st.title("Document Q&A Assistant")

# Default content when no documents are uploaded
if not st.session_state.uploaded_docs:
    st.info("Please upload a document in the sidebar to get started")
    st.subheader("How to use:")
    st.markdown("""
    1. Upload a PDF or text document using the sidebar
    2. Wait for the document to be processed (you'll see a success message)
    3. Ask questions about your document in the chat below
    """)
    st.stop()

# Display current conversation
if st.session_state.current_query or st.session_state.current_response:
    with st.chat_message("user"):
        st.write(st.session_state.current_query)
    
    if st.session_state.current_response:
        with st.chat_message("assistant"):
            st.write(st.session_state.current_response)

# Chat input - visible at bottom
if st.session_state.uploaded_docs and st.session_state.docs_processed:
    query = st.chat_input("Ask about your document...")
    
    if query:
        st.session_state.current_query = query
        st.session_state.current_response = ""
        
        with st.spinner("Thinking..."):
            try:
                response = st.session_state.qa_chain.run(query)
                st.session_state.current_response = response
            except Exception as e:
                error_msg = str(e)
                if "quota" in error_msg.lower():
                    st.error("API quota exceeded. Please try again later.")
                else:
                    st.error(f"Error generating response: {error_msg}")
                st.session_state.current_response = error_msg
        # Force UI update after processing
        st.rerun()
