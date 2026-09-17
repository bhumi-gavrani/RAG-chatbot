"""
DocQA — Chat with your PDF (RAG-based Q&A chatbot)
A beginner-friendly Retrieval-Augmented Generation project.

Pipeline: PDF -> text extraction -> chunking -> embeddings -> vector store
          -> retrieve relevant chunks -> LLM generates grounded answer
"""

import os
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_classic.chains import RetrievalQA

load_dotenv()

st.set_page_config(page_title="DocQA - Chat with your PDF", page_icon="📄")
st.title("📄 DocQA — Ask Questions About Your Document")
st.caption(
    "Upload a PDF and ask questions in plain English. "
    "Answers are grounded in the document using RAG (Retrieval-Augmented Generation)."
)

# --- API key setup ---
# Get a FREE key at https://console.groq.com (Groq gives free, fast LLM inference)
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    try:
        GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
    except Exception:
        GROQ_API_KEY = None

if not GROQ_API_KEY:
    st.warning(
        "No GROQ_API_KEY found. Add it to a local `.env` file, or to "
        "Streamlit Cloud's 'Secrets' when you deploy. Get a free key at "
        "console.groq.com"
    )

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")


@st.cache_resource(show_spinner="Reading and indexing your document...")
def build_vectorstore(_file, filename):
    """Extract text, chunk it, embed it, and store it in a vector DB."""
    reader = PdfReader(_file)
    raw_text = ""
    for page in reader.pages:
        text = page.extract_text()
        if text:
            raw_text += text + "\n"

    if not raw_text.strip():
        return None, 0

    # Chunking: split into overlapping pieces so context isn't lost at chunk edges
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_text(raw_text)

    # Embeddings: local, free, no API key needed (downloads a small model once)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # Vector store: holds chunks + their embeddings for similarity search
    vectordb = Chroma.from_texts(chunks, embeddings, collection_name=filename.replace(" ", "_"))
    return vectordb, len(chunks)


if uploaded_file and GROQ_API_KEY:
    vectordb, num_chunks = build_vectorstore(uploaded_file, uploaded_file.name)

    if vectordb is None:
        st.error("Couldn't extract text from this PDF (it may be a scanned image). Try another file.")
    else:
        st.success(f"Indexed {num_chunks} chunks from '{uploaded_file.name}'. Ask away!")

        llm = ChatGroq(groq_api_key=GROQ_API_KEY, model_name="openai/gpt-oss-120b", temperature=0)

        # RetrievalQA: retrieves top-k relevant chunks, then asks the LLM to
        # answer using ONLY that retrieved context (this is what makes it RAG,
        # not just "ask ChatGPT")
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=vectordb.as_retriever(search_kwargs={"k": 4}),
            return_source_documents=True,
        )

        query = st.text_input("Ask a question about your document:")
        if query:
            with st.spinner("Thinking..."):
                result = qa_chain.invoke({"query": query})

            st.markdown("### Answer")
            st.write(result["result"])

            with st.expander("Show retrieved source chunks (this is the 'R' in RAG)"):
                for i, doc in enumerate(result["source_documents"]):
                    st.markdown(f"**Chunk {i + 1}:**")
                    st.write(doc.page_content[:500] + "...")

elif not uploaded_file:
    st.info("Upload a PDF to get started.")
