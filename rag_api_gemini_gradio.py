"""
RAG API + Gradio UI with Gemini and Pinecone
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel
from typing import List, Dict
import os
from pinecone import Pinecone, ServerlessSpec
import google.genai as genai
from google.genai import types
from PyPDF2 import PdfReader
import docx
import io
from dotenv import load_dotenv
import gradio as gr

# Load environment
load_dotenv()

# FastAPI setup
app = FastAPI(
    title="RAG API with Gemini + Gradio",
    description="Upload documents, query them, and interact via Gradio",
    version="1.1.0"
)

# Config
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
INDEX_NAME = "gemini-rag"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

if not PINECONE_API_KEY or not GEMINI_API_KEY:
    raise ValueError("PINECONE_API_KEY or GEMINI_API_KEY not set")

# Clients
pc = Pinecone(api_key=PINECONE_API_KEY)
client = genai.Client(api_key=GEMINI_API_KEY)

def get_embedding(text: str):
    """Get embedding from Gemini"""
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text
    )
    return response.embeddings[0].values

def setup_index():
    existing = [idx['name'] for idx in pc.list_indexes()]
    if INDEX_NAME not in existing:
        pc.create_index(
            name=INDEX_NAME,
            dimension=3072,
            metric='cosine',
            spec=ServerlessSpec(cloud='aws', region='us-east-1')
        )
    return pc.Index(INDEX_NAME)

index = setup_index()

# Pydantic models
class QueryRequest(BaseModel):
    question: str
    top_k: int = 3

class QueryResponse(BaseModel):
    answer: str
    sources: List[Dict]

class UploadResponse(BaseModel):
    message: str
    filename: str
    chunks_added: int

# File utils
def extract_text_from_file(file: UploadFile) -> str:
    content = file.file.read()
    if file.filename.endswith(".txt"):
        return content.decode("utf-8")
    elif file.filename.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(content))
        return "\n".join([p.extract_text() for p in reader.pages])
    elif file.filename.endswith(".docx"):
        doc = docx.Document(io.BytesIO(content))
        return "\n".join([p.text for p in doc.paragraphs])
    else:
        raise HTTPException(status_code=400, detail="Unsupported file type")

def chunk_text(text: str) -> List[str]:
    chunks, start = [], 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk)
        start = end - CHUNK_OVERLAP
    return chunks

# API endpoints
@app.get("/")
def root():
    return {"message": "RAG API with Gemini + Gradio", "endpoints": ["/upload", "/query", "/health"]}

@app.get("/health")
def health():
    try:
        stats = index.describe_index_stats()
        return {"status": "healthy", "total_vectors": stats.total_vector_count}
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}

@app.post("/upload", response_model=UploadResponse)
async def upload_file(file: UploadFile = File(...)):
    text = extract_text_from_file(file)
    if not text.strip():
        raise HTTPException(status_code=400, detail="Empty file")
    chunks = chunk_text(text)
    vectors = []
    for i, chunk in enumerate(chunks):
        emb = get_embedding(chunk)
        vectors.append({"id": f"{file.filename}_{i}", "values": emb, "metadata": {"text": chunk, "filename": file.filename, "chunk_index": i}})
    # Upsert in batches
    batch_size = 20
    for i in range(0, len(vectors), batch_size):
        index.upsert(vectors=vectors[i:i+batch_size])
    return UploadResponse(message="File processed", filename=file.filename, chunks_added=len(chunks))

@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    query_emb = get_embedding(request.question)
    results = index.query(vector=query_emb, top_k=request.top_k, include_metadata=True)
    if not results['matches']:
        return QueryResponse(answer="No relevant information found.", sources=[])
    context = "\n\n".join([f"[{i+1}] {m['metadata']['text']}" for i, m in enumerate(results['matches'])])
    sources = [{"chunk_id": m['id'], "filename": m['metadata']['filename'], "score": float(m['score']), "text": m['metadata']['text'][:200]+"..."} for m in results['matches']]

    # Generate answer using Gemini directly
    prompt = f"Answer the question based on context below. If unknown, say so clearly.\n\nContext:\n{context}\n\nQuestion: {request.question}\nAnswer:"

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    answer = response.text

    return QueryResponse(answer=answer, sources=sources)

# Gradio UI
async def gradio_query(question: str):
    # create the request object
    request = QueryRequest(question=question, top_k=3)

    # await the FastAPI async function
    response = await query_documents(request)
    return response.answer, "\n".join([s["text"] for s in response.sources])

with gr.Blocks() as demo:
    gr.Markdown("## RAG Gemini + Pinecone Demo")
    txt = gr.Textbox(label="Enter your question")
    btn = gr.Button("Ask")
    answer = gr.Textbox(label="Answer")
    sources = gr.Textbox(label="Sources")
    btn.click(gradio_query, inputs=txt, outputs=[answer, sources])

# Mount Gradio on FastAPI
app = gr.mount_gradio_app(app, demo, path="/ui")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8010)