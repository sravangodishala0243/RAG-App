import os
import io
import json
import uvicorn
import docx
import gradio as gr
from typing import List, Dict
from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel
from pinecone import Pinecone, ServerlessSpec
import google.genai as genai
from PyPDF2 import PdfReader
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

# ==============================
# Configuration & Init
# ==============================
load_dotenv()
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

pc = Pinecone(api_key=PINECONE_API_KEY)
client = genai.Client(api_key=GEMINI_API_KEY)
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

INDEX_NAME = "gemini-rag"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Setup Pinecone
if INDEX_NAME not in [idx.name for idx in pc.list_indexes()]:
    pc.create_index(
        name=INDEX_NAME,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )
index = pc.Index(INDEX_NAME)

app = FastAPI(title="RAG API with Gemini")

# ==============================
# Core Logic (Shared by API & UI)
# ==============================

def process_file_content(file_name: str, content: bytes):
    """Extracts text, chunks it, and upserts to Pinecone."""
    if file_name.endswith(".txt"):
        text = content.decode("utf-8")
    elif file_name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(content))
        text = "\n".join([page.extract_text() or "" for page in reader.pages])
    elif file_name.endswith(".docx"):
        doc = docx.Document(io.BytesIO(content))
        text = "\n".join([p.text for p in doc.paragraphs])
    elif file_name.endswith(".json"):
        text = json.dumps(json.loads(content.decode("utf-8")))
    else:
        return None, "Unsupported format"

    # Chunking
    chunks = []
    for i in range(0, len(text), CHUNK_SIZE - CHUNK_OVERLAP):
        chunk = text[i : i + CHUNK_SIZE]
        if chunk.strip(): chunks.append(chunk)

    # Embedding & Upsert
    vectors = []
    for i, chunk in enumerate(chunks):
        embedding = embedding_model.encode(chunk).tolist()
        vectors.append({
            "id": f"{file_name}_{i}",
            "values": embedding,
            "metadata": {"text": chunk, "filename": file_name}
        })

    index.upsert(vectors=vectors)
    return len(chunks), None

@app.post("/query")
def perform_query(question: str):
    """Searches Pinecone and generates answer via Gemini."""
    query_emb = embedding_model.encode(question).tolist()
    results = index.query(vector=query_emb, top_k=3, include_metadata=True)

    if not results.matches:
        return "No relevant context found.", "No sources."

    context = "\n\n".join([m.metadata['text'] for m in results.matches])
    sources = "\n".join([f"- {m.metadata['filename']} (Score: {m.score:.2f})" for m in results.matches])

    prompt = f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"

    # Note: Using gemini-2.0-flash as it's the current stable version
    response = client.models.generate_content(model="gemini-2.0-flash", contents=prompt)
    return response.text, sources

# ==============================
# FastAPI Routes
# ==============================

@app.post("/upload")
async def api_upload(file: UploadFile = File(...)):
    content = await file.read()
    count, err = process_file_content(file.filename, content)
    if err: raise HTTPException(400, err)
    return {"message": "Success", "chunks": count}

@app.get("/stats")
def get_stats():
    return index.describe_index_stats().to_dict()

# ==============================
# Gradio UI Design
# ==============================

def ui_upload(file_obj):
    if file_obj is None: return "No file uploaded."
    # Gradio delivers a file path in the temp directory
    with open(file_obj.name, "rb") as f:
        content = f.read()
        name = os.path.basename(file_obj.name)
        count, err = process_file_content(name, content)
    return f"Uploaded {name}. Created {count} chunks." if not err else err

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🤖 Gemini RAG Assistant")

    with gr.Tabs():
        with gr.TabItem("Query"):
            query_input = gr.Textbox(label="Your Question", placeholder="What is the document about?")
            query_btn = gr.Button("Ask Gemini", variant="primary")
            ans_output = gr.Textbox(label="Response")
            src_output = gr.Markdown(label="Sources")

            query_btn.click(perform_query, inputs=query_input, outputs=[ans_output, src_output])

        with gr.TabItem("Upload Documents"):
            file_input = gr.File(label="Upload TXT, PDF, or DOCX", file_types=[".pdf", ".txt", ".docx"])
            upload_btn = gr.Button("Process & Index")
            status_output = gr.Textbox(label="Status")

            upload_btn.click(ui_upload, inputs=file_input, outputs=status_output)

# Mount Gradio to FastAPI
app = gr.mount_gradio_app(app, demo, path="/")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)