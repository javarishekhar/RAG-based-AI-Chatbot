import os
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List
from pathlib import Path

# Import the graph logic
from graph import app_graph

app = FastAPI(title="Agentic AI RAG Bot")

# --- SERVING STATIC FILES ---
# This tells FastAPI where your "static" folder is relative to this script
current_dir = Path(__file__).resolve().parent
static_dir = current_dir / "static"

# Mount the static directory (optional, but good practice for CSS/Images)
app.mount("/static", StaticFiles(directory=static_dir), name="static")

# --- Pydantic Models ---
class QueryRequest(BaseModel):
    query: str

class SourceDoc(BaseModel):
    content: str
    page: int

class QueryResponse(BaseModel):
    answer: str
    confidence_score: float
    sources: List[SourceDoc]

# --- Endpoints ---

@app.get("/", response_class=HTMLResponse)
async def read_root():
    """Serves the Chat UI."""
    with open(static_dir / "index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/chat", response_model=QueryResponse)
async def chat(request: QueryRequest):
    try:
        inputs = {"question": request.query}
        result = app_graph.invoke(inputs)
        
        # Parse Sources
        sources = []
        if result.get("context"):
            for doc in result["context"]:
                # Handle metadata safely
                page = doc.metadata.get("page", 0) + 1
                # Clean up content for display
                clean_content = doc.page_content.replace("\n", " ")[:200] + "..."
                sources.append(SourceDoc(content=clean_content, page=page))

        return QueryResponse(
            answer=result["answer"],
            confidence_score=result.get("score", 0.0),
            sources=sources
        )

    except Exception as e:
        # Print error to terminal for debugging
        print(f"SERVER ERROR: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)