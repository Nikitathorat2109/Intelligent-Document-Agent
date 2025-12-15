# Intelligent Document Analysis Agent

A Multi-Agent system powered by **LangGraph** and **Groq (Llama 3)** capable of ingesting PDF, DOCX, and CSV files to perform retrieval-augmented generation (RAG) for answering user queries.

## 🚀 Features
- **Multi-Format Support**: Upload PDF, CSV, or Word documents.
- **RAG Architecture**: Vector search using FAISS and HuggingFace embeddings.
- **Agentic Workflow**: Uses LangGraph to manage retrieval and generation states.
- **Fast Inference**: Powered by Groq API.

## 🛠️ Installation

1. **Clone the repository** (or create the folder structure provided).

2. **Create a Virtual Environment** (Recommended):
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # Mac/Linux
   source venv/bin/activate