# Agentic AI RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot built with Python, LangGraph, Pinecone, and FastAPI. It answers questions strictly based on the "Agentic AI" ebook.

## 🏗 Architecture
- **Ingestion:** PyPDFLoader + OpenAI Embeddings -> Pinecone Vector DB
- **Graph Logic:** LangGraph (StateGraph with Retrieve/Generate nodes)
- **API:** FastAPI
- **LLM:** GPT-4o-mini

## 🚀 Setup & Installation

### 1. Clone the repository
```bash
git clone <Copy from url bar>
cd Agenti_AI