import os
import json
import shutil
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from google import genai

from src.ingest import ingest_pdf
from src.retriever import retrieve_and_rerank

load_dotenv()
app = FastAPI(title="Hybrid RAG Knowledge Assistant")
ai_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL_ID = "gemini-3.5-flash-lite"

os.makedirs("docs", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

class ChatRequest(BaseModel):
    message: str
    history: list[dict] = []

@app.get("/")
def home():
    return FileResponse("static/index.html")

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    save_path = os.path.join("docs", file.filename)
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    chunk_count = ingest_pdf(save_path)
    return {"filename": file.filename, "chunks_indexed": chunk_count}

def rewrite_query(message: str, history: list[dict]) -> str:
    if not history:
        return message
    recent = "\n".join(f"{m['role']}: {m['content']}" for m in history[-4:])
    prompt = (
        "Rewrite the user's latest question into a standalone search query using the chat history. "
        "Return ONLY the rewritten query.\n\n"
        f"History:\n{recent}\n\nLatest question: {message}"
    )
    resp = ai_client.models.generate_content(model=MODEL_ID, contents=prompt)
    return resp.text.strip() or message

@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    standalone_query = rewrite_query(req.message, req.history)
    contexts = retrieve_and_rerank(standalone_query, initial_k=10, top_k=3)

    context_block = "\n\n".join(
        f"[{c['meta']['source']} - Page {c['meta']['page']}]\n{c['text']}"
        for c in contexts
    )

    system_prompt = (
        "You are a strict document assistant. Answer the user's question ONLY using the provided context. "
        "Cite sources inline like [filename.pdf, Page X]. "
        "If the answer is not in the context, reply: 'I could not find that in the uploaded documents.'\n\n"
        f"Context:\n{context_block}"
    )

    def event_generator():
        try:
            yield f"data: {json.dumps({'type': 'sources', 'sources': contexts})}\n\n"
            stream = ai_client.models.generate_content_stream(
                model=MODEL_ID,
                contents=[system_prompt, req.message],
            )
            for chunk in stream:
                if chunk.text:
                    yield f"data: {json.dumps({'type': 'token', 'text': chunk.text})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'token', 'text': f'Error: {str(e)}'})}\n\n"
        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")