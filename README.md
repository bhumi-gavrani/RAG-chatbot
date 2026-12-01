# 📄 DocQA — Chat with Your PDF (RAG Chatbot)

A Retrieval-Augmented Generation (RAG) app that answers questions about any PDF you upload, using only the content of that document as its source of truth.

## Live Demo
(https://rag-chatbot-ohvwcpzuqscfdplhmtmxz6.streamlit.app/)

## Problem & Approach
Reading long documents (textbooks, policies, reports) to find one answer wastes time. This app lets a user upload a PDF and ask questions in plain English — the system retrieves the most relevant passages and has an LLM generate an answer grounded in them, rather than hallucinating from general knowledge.

## Features
- Upload any PDF and index it in seconds
- Ask natural-language questions, get grounded answers
- Shows the exact source chunks used to generate each answer (transparency)
- Fully free to run — no paid API required

## Tech Stack
| Layer | Technology |
|---|---|
| Frontend/UI | Streamlit |
| PDF parsing | pypdf |
| Chunking | LangChain RecursiveCharacterTextSplitter |
| Embeddings | HuggingFace `sentence-transformers/all-MiniLM-L6-v2` (local, free) |
| Vector store | ChromaDB |
| LLM | Groq (`llama-3.1-8b-instant`) — free tier, very fast |
| Deployment | Streamlit Community Cloud |

## Architecture
```
PDF upload
   -> pypdf extracts raw text
   -> RecursiveCharacterTextSplitter splits into ~1000-char overlapping chunks
   -> HuggingFace embeddings convert each chunk into a vector
   -> ChromaDB stores vectors for similarity search
   -> User query -> embedded -> top-4 similar chunks retrieved
   -> Retrieved chunks + query sent to Groq LLM
   -> LLM generates an answer grounded in the retrieved context
```

## Getting Started (local)

1. **Clone/copy this folder**, then create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Get a free Groq API key:** go to [console.groq.com](https://console.groq.com), sign up, create an API key.

4. **Set up your environment file:**
   ```bash
   cp .env.example .env
   # then paste your key into .env
   ```

5. **Run it:**
   ```bash
   streamlit run app.py
   ```

## Deploying it live (so your resume link actually works)

1. Push this folder to a new GitHub repo.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub.
3. Click "New app", select your repo and `app.py`.
4. Under **Advanced settings → Secrets**, add:
   ```
   GROQ_API_KEY = "your_key_here"
   ```
5. Deploy. You now have a live URL to put on your resume.

## Results / Evaluation
After you test it, fill this in honestly with real numbers, e.g.:
- Tested on a 40-page PDF, correctly answered X/10 factual questions
- Average response time: ~X seconds
- Chunk size 1000 / overlap 150 chosen after testing — explain why in the interview

## What to Say in the Interview (mapped to real questions asked)

**"What is RAG and why not just prompt the LLM directly?"**
→ An LLM alone only knows what it was trained on and can hallucinate. RAG retrieves actual passages from your document first, then makes the LLM answer using only that retrieved context — so answers are grounded and traceable to a source.

**"What's a vector database vs a regular database?"**
→ A regular DB matches on exact values (SQL WHERE clauses). A vector DB stores numerical embeddings and finds results by *semantic similarity* — so "car" and "automobile" match even without the exact word.

**"What is an embedding?"**
→ A numerical vector representation of text where similar meanings end up close together in vector space, produced by an embedding model.

**"How did you handle documents too long for the context window?"**
→ Chunking — I split the document into ~1000-character overlapping pieces so each chunk stays small enough to fit in the model's context, and overlap prevents losing meaning at chunk boundaries.

**"How would you evaluate if your RAG system's answers are correct?"**
→ Manually tested against a set of known question-answer pairs from the document; in production you'd track retrieval precision (are the right chunks retrieved?) and answer faithfulness (does the answer only use retrieved content?).

**"What would you improve for production?"**
→ Add re-ranking of retrieved chunks, hybrid search (keyword + semantic), citation of exact page numbers, and a feedback loop to catch wrong answers.

---
*Starter kit — customize the business framing (e.g. "internal support-doc assistant") and add your own testing results before presenting this as your project.*
