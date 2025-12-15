import os
from typing import List, TypedDict
from dotenv import load_dotenv

# LangChain Imports
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader, CSVLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document

# LangGraph Imports
from langgraph.graph import StateGraph, END

# Load environment variables
load_dotenv()

# Verify API Key
if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY not found in .env file")

# --- GLOBAL SETTINGS ---
# UPDATED MODEL: Replaced decommissioned 'llama3-8b-8192' with 'llama-3.3-70b-versatile'
LLM_MODEL = "llama-3.3-70b-versatile" 
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

class AgentState(TypedDict):
    """The state of our graph workflow."""
    question: str
    context: List[Document]
    answer: str

class DocumentProcessor:
    def __init__(self):
        self.vector_store = None
        self.embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        self.llm = ChatGroq(model=LLM_MODEL, temperature=0)
        self.workflow_app = self._build_workflow()

    def process_files(self, files) -> str:
        """Ingests raw files, splits them, and indexes them into FAISS."""
        documents = []
        if not files:
            return "No files provided."

        for file in files:
            file_path = file.name
            filename = os.path.basename(file_path)
            
            try:
                if filename.lower().endswith(".pdf"):
                    loader = PyPDFLoader(file_path)
                    documents.extend(loader.load())
                elif filename.lower().endswith(".docx"):
                    loader = Docx2txtLoader(file_path)
                    documents.extend(loader.load())
                elif filename.lower().endswith(".csv"):
                    loader = CSVLoader(file_path)
                    documents.extend(loader.load())
            except Exception as e:
                return f"Error loading {filename}: {str(e)}"

        if not documents:
            return "No valid text extracted from documents."

        # Chunking
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200
        )
        splits = text_splitter.split_documents(documents)

        # Indexing
        if self.vector_store is None:
            self.vector_store = FAISS.from_documents(splits, self.embeddings)
        else:
            self.vector_store.add_documents(splits)

        return f"✅ Successfully processed {len(splits)} chunks from {len(files)} file(s)."

    def _retrieve(self, state: AgentState):
        """Node: Retrieve relevant documents."""
        if self.vector_store is None:
            return {"context": []}
        
        # Retrieve top 3 chunks
        retriever = self.vector_store.as_retriever(search_kwargs={"k": 3})
        docs = retriever.invoke(state["question"])
        return {"context": docs}

    def _generate(self, state: AgentState):
        """Node: Generate answer using LLM."""
        context = state["context"]
        question = state["question"]

        if not context:
            return {"answer": "I don't have any document context. Please upload a file first."}

        context_text = "\n\n".join([doc.page_content for doc in context])
        
        template = """You are an expert document analyst. Use the provided context to answer the question.
        If the answer is not in the context, state that clearly.
        
        Context:
        {context}
        
        Question: 
        {question}
        
        Answer:"""
        
        prompt = ChatPromptTemplate.from_template(template)
        chain = prompt | self.llm
        response = chain.invoke({"context": context_text, "question": question})
        
        return {"answer": response.content}

    def _build_workflow(self):
        """Builds the LangGraph workflow."""
        workflow = StateGraph(AgentState)
        
        # Add Nodes
        workflow.add_node("retrieve", self._retrieve)
        workflow.add_node("generate", self._generate)
        
        # Set Entry and Exit
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "generate")
        workflow.add_edge("generate", END)
        
        return workflow.compile()

    def run_agent(self, question: str):
        """Entry point for the frontend to ask a question."""
        if not question.strip():
            return "Please enter a question."
            
        inputs = {"question": question}
        result = self.workflow_app.invoke(inputs)
        return result["answer"]

# Singleton instance
backend_processor = DocumentProcessor()