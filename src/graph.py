import os
import sys
from pathlib import Path
from typing import List, TypedDict

# --- STEP 1: ROBUST ENV LOADING ---
# This function handles the hidden Windows characters (BOM) automatically
def force_load_env(filepath):
    print(f"DEBUG: Reading .env from: {filepath}")
    
    if not filepath.exists():
        print(f"CRITICAL ERROR: .env file not found at {filepath}")
        return

    try:
        # utf-8-sig removes the invisible \ufeff character
        with open(filepath, 'r', encoding='utf-8-sig') as f:
            lines = f.readlines()
            for line in lines:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                if '=' in line:
                    key, value = line.split('=', 1)
                    key = key.strip()
                    value = value.strip().strip('"').strip("'")
                    os.environ[key] = value
    except Exception as e:
        print(f"ERROR reading .env file: {e}")

# Find the .env file one level up
current_dir = Path(__file__).resolve().parent
env_path = current_dir.parent / '.env'
force_load_env(env_path)

# --- STEP 2: VERIFY KEYS ---
openai_key = os.getenv("OPENAI_API_KEY")
pinecone_key = os.getenv("PINECONE_API_KEY")
index_name = os.getenv("PINECONE_INDEX_NAME", "agentic-ai-index")

if not openai_key:
    print("CRITICAL ERROR: OPENAI_API_KEY is missing from .env!")
    sys.exit(1)

if not pinecone_key:
    print("CRITICAL ERROR: PINECONE_API_KEY is missing from .env!")
    sys.exit(1)

# --- STEP 3: IMPORTS ---
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langgraph.graph import START, END, StateGraph

# --- STEP 4: INITIALIZE COMPONENTS ---
# We pass keys explicitly to ensure they work
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=openai_key
)

vectorstore = PineconeVectorStore(
    index_name=index_name, 
    embedding=embeddings,
    pinecone_api_key=pinecone_key
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

llm = ChatOpenAI(
    model="gpt-4o-mini", 
    temperature=0,
    api_key=openai_key
)

# --- STEP 5: DEFINE GRAPH ---
class GraphState(TypedDict):
    question: str
    context: List[Document]
    answer: str
    score: float

def retrieve(state: GraphState):
    """Retrieve documents from Pinecone."""
    print(f"--- RETRIEVING: {state['question']} ---")
    documents = retriever.invoke(state["question"])
    return {"context": documents}

def generate(state: GraphState):
    """Generate answer using LLM."""
    print("--- GENERATING ---")
    question = state["question"]
    documents = state["context"]
    
    context_str = "\n\n".join([doc.page_content for doc in documents])
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an assistant for question-answering tasks. 
        Use the following pieces of retrieved context to answer the question. 
        If the answer is not in the context, strictly say 'I do not know the answer based on the provided document.' 
        Keep the answer concise.
        
        Context:
        {context}"""),
        ("human", "{question}"),
    ])
    
    chain = prompt | llm
    response = chain.invoke({"question": question, "context": context_str})
    
    confidence = 0.95 if documents else 0.0
    return {"answer": response.content, "score": confidence}

workflow = StateGraph(GraphState)
workflow.add_node("retrieve", retrieve)
workflow.add_node("generate", generate)
workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", END)

app_graph = workflow.compile()