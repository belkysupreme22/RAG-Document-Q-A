# Naive RAG Chatbot

A simple Retrieval-Augmented Generation (RAG) chatbot built with LangChain, FAISS, and Streamlit.

---

## Features ✨

- Load PDFs or TXT documents  
- Chunk and embed documents (`all-MiniLM-L6-v2`)  
- Dense vector retrieval with FAISS  
- Optional reranking with Cross-Encoder (`ms-marco-MiniLM-L-6-v2`)  
- Q&A generation via Groq Llama 3  
- Streamlit web interface  

---

## Tech Stack 🛠️

- **Framework:** LangChain (Python)  
- **LLM:** Groq Llama 3 8B  
- **Embeddings:** HuggingFace all-MiniLM-L6-v2  
- **Vector Store:** FAISS  
- **Reranker:** Sentence-Transformers CrossEncoder  
- **UI:** Streamlit  

---

## Setup 🚀

```bash
git clone <your-repo>
cd rag-naive
python -m venv .venv
# Activate the virtual environment:
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# Add your GROQ_API_KEY in .env
```

---

## Running the App 🏃‍♂️

Start the chatbot interface:

```bash
streamlit run app.py
```

---

## Usage

1. Upload your document in the sidebar (supports one file at a time: PDF or TXT)
2. Wait for processing to complete
3. Ask questions in the chat interface

---

## How It Works ⚡

1. **Ingestion:** Load and clean documents
2. **Chunking:** Split into smaller overlapping chunks
3. **Embedding & Indexing:** Convert chunks to vectors with HuggingFace embeddings, store in FAISS
4. **Retrieval & Reranking:** Find relevant chunks, optionally rerank with Cross-Encoder
5. **Generation:** LLM generates grounded answers based on top chunks

---

## Example Query

**Q:** What are the main features of this project?  
**A:** The project supports interactive Q&A over PDFs or text files using a RAG pipeline with FAISS, Groq LLM, and optional reranking.

---

## Notes 📝

- Supports one document at a time
- API quota limits may apply for