"""
Simple RAG API with Gemini and Pinecone
Supports TXT, PDF, DOCX and JSON uploads
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel
from typing import List, Dict
import os
import io
import json
from pinecone import Pinecone, ServerlessSpec
import google.genai as genai
from PyPDF2 import PdfReader
import docx
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

# ==============================
# Load Environment Variables
# ==============================
load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not PINECONE_API_KEY:
    raise ValueError("PINECONE_API_KEY not set")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not set")

# ==============================
# App Initialization
# ==============================
app = FastAPI(
    title="RAG API with Gemini",
    version="2.0.0"
)

INDEX_NAME = "gemini-rag"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# ==============================
# Initialize Services
# ==============================
pc = Pinecone(api_key=PINECONE_API_KEY)
client = genai.Client(api_key=GEMINI_API_KEY)
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# ==============================
# Setup Pinecone Index
# ==============================
def setup_index():
    existing_indexes = [idx.name for idx in pc.list_indexes()]

    if INDEX_NAME not in existing_indexes:
        pc.create_index(
            name=INDEX_NAME,
            dimension=384,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )

    return pc.Index(INDEX_NAME)

index = setup_index()

# ==============================
# Models
# ==============================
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

# ==============================
# Helper Functions
# ==============================
def extract_text_from_file(file: UploadFile):
    content = file.file.read()

    if file.filename.endswith(".txt"):
        return content.decode("utf-8")

    elif file.filename.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(content))
        return "\n".join([page.extract_text() or "" for page in reader.pages])

    elif file.filename.endswith(".docx"):
        doc = docx.Document(io.BytesIO(content))
        return "\n".join([p.text for p in doc.paragraphs])

    elif file.filename.endswith(".json"):
        return json.loads(content.decode("utf-8"))

    else:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type (.txt, .pdf, .docx, .json only)"
        )

def chunk_text(text: str) -> List[str]:
    chunks = []
    start = 0

    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk)
        start = end - CHUNK_OVERLAP

    return chunks

def get_embedding(text: str) -> List[float]:
    return embedding_model.encode(text).tolist()

# ==============================
# Endpoints
# ==============================
@app.get("/")
def root():
    return {"message": "RAG API Running"}

@app.post("/upload", response_model=UploadResponse)
async def upload_file(file: UploadFile = File(...)):

    try:
        data = extract_text_from_file(file)

        # ==========================
        # JSON HANDLING
        # ==========================
        if file.filename.endswith(".json"):

            chunks = []

            if isinstance(data, list):
                for item in data:
                    text_repr = json.dumps(item, ensure_ascii=False)

                    if len(text_repr) > CHUNK_SIZE:
                        chunks.extend(chunk_text(text_repr))
                    else:
                        chunks.append(text_repr)

            elif isinstance(data, dict):
                text_repr = json.dumps(data, ensure_ascii=False)
                chunks = chunk_text(text_repr)

            else:
                raise HTTPException(400, "Invalid JSON format")

        # ==========================
        # TEXT HANDLING
        # ==========================
        else:
            if not isinstance(data, str) or not data.strip():
                raise HTTPException(400, "File is empty")

            chunks = chunk_text(data)

        if not chunks:
            raise HTTPException(400, "No chunks created")

        # ==========================
        # Embedding + Pinecone
        # ==========================
        vectors = []

        for i, chunk in enumerate(chunks):
            embedding = get_embedding(chunk)

            vectors.append({
                "id": f"{file.filename}_{i}",
                "values": embedding,
                "metadata": {
                    "text": chunk,
                    "filename": file.filename,
                    "chunk_index": i
                }
            })

        batch_size = 100
        for i in range(0, len(vectors), batch_size):
            index.upsert(vectors=vectors[i:i+batch_size])

        return UploadResponse(
            message="Upload successful",
            filename=file.filename,
            chunks_added=len(chunks)
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):

    try:
        query_embedding = get_embedding(request.question)

        results = index.query(
            vector=query_embedding,
            top_k=request.top_k,
            include_metadata=True
        )

        if not results.matches:
            return QueryResponse(
                answer="No relevant information found.",
                sources=[]
            )

        context_parts = []
        sources = []

        for i, match in enumerate(results.matches):
            context_parts.append(f"[{i+1}] {match.metadata['text']}")

            sources.append({
                "chunk_id": match.id,
                "filename": match.metadata["filename"],
                "score": float(match.score),
                "text_preview": match.metadata["text"][:200]
            })

        context = "\n\n".join(context_parts)

        prompt = f"""
Use the context below to answer the question.
If answer not found, say so clearly.

Context:
{context}

Question:
{request.question}

Answer:
"""

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        return QueryResponse(
            answer=response.text,
            sources=sources
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/clear")
def clear_db():
    index.delete(delete_all=True)
    return {"message": "Database cleared"}


@app.get("/stats")
def stats():
    stats = index.describe_index_stats()
    return {
        "total_vectors": stats.total_vector_count,
        "dimension": stats.dimension
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8010)
