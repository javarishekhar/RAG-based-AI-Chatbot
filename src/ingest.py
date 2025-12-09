import os
import sys
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec
import time

# --- STEP 1: DEFINE PATHS ---
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
env_path = project_root / '.env'
pdf_path = project_root / "data" / "Ebook-Agentic-AI.pdf"

# --- STEP 2: ROBUST ENV LOADING (BOM Fix) ---
def force_load_env(filepath):
    """Manually reads the .env file, handling Windows BOM/encoding issues."""
    print(f"DEBUG: Reading .env from: {filepath}")
    
    if not filepath.exists():
        print(f"CRITICAL ERROR: .env file not found at {filepath}")
        return

    try:
        # utf-8-sig automatically removes the BOM (\ufeff) if present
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
                    
                    # Set in environment
                    os.environ[key] = value
                    
                    # Debug print to confirm clean key
                    if "API_KEY" in key:
                        print(f"DEBUG: Set Key: '{key}' (Val Length: {len(value)})")
                        
    except Exception as e:
        print(f"ERROR reading .env file: {e}")

# Load the keys immediately
force_load_env(env_path)

# --- STEP 3: VERIFY KEYS ---
PINECONE_KEY = os.getenv("PINECONE_API_KEY")
OPENAI_KEY = os.getenv("OPENAI_API_KEY")
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "agentic-ai-index")

# Debugging the exact retrieval
if not OPENAI_KEY:
    print("\nERROR: OPENAI_API_KEY is None. Keys in environment:")
    # Print keys that look like API keys to help debug
    for k in os.environ.keys():
        if "API" in k:
            print(f" - {k}")

if not PINECONE_KEY or not OPENAI_KEY:
    print("\nCRITICAL ERROR: API Keys are missing.")
    sys.exit(1)

# --- STEP 4: CHECK PDF ---
print(f"DEBUG: Looking for PDF at: {pdf_path}")
if not pdf_path.exists():
    print(f"CRITICAL ERROR: PDF file not found at {pdf_path}")
    print("Action: Please move 'Ebook-Agentic-AI.pdf' into the 'data' folder.")
    sys.exit(1)

# --- STEP 5: PINE CONE SETUP ---
def setup_pinecone():
    """Check if index exists, create if not."""
    try:
        pc = Pinecone(api_key=PINECONE_KEY)
        existing_indexes = [i.name for i in pc.list_indexes()]
        
        if INDEX_NAME not in existing_indexes:
            print(f"Creating index: {INDEX_NAME}...")
            pc.create_index(
                name=INDEX_NAME,
                dimension=1536,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1")
            )
            while not pc.describe_index(INDEX_NAME).status["ready"]:
                time.sleep(1)
            print(f"Index '{INDEX_NAME}' created successfully.")
        else:
            print(f"Index '{INDEX_NAME}' already exists.")
    except Exception as e:
        print(f"Error connecting to Pinecone: {e}")
        sys.exit(1)

# --- STEP 6: INGESTION LOGIC ---
def ingest_documents():
    print(f"Loading PDF...")
    loader = PyPDFLoader(str(pdf_path))
    docs = loader.load()
    print(f"Loaded {len(docs)} pages.")
    
    print("Splitting text...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True
    )
    splits = text_splitter.split_documents(docs)
    print(f"Created {len(splits)} chunks.")

    print("Upserting to Pinecone...")
    try:
        embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            api_key=OPENAI_KEY
        )
        
        PineconeVectorStore.from_documents(
            documents=splits,
            embedding=embeddings,
            index_name=INDEX_NAME,
            pinecone_api_key=PINECONE_KEY
        )
        print("SUCCESS: Ingestion complete!")
    except Exception as e:
        print(f"Error uploading to Pinecone: {e}")

if __name__ == "__main__":
    setup_pinecone()
    ingest_documents()