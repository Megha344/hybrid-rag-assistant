import os
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

embed_model = SentenceTransformer("BAAI/bge-small-en-v1.5")
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="knowledge_base")

def ingest_pdf(file_path: str, chunk_size: int = 600, overlap: int = 100) -> int:
    reader = PdfReader(file_path)
    filename = os.path.basename(file_path)
    chunks, metadatas, ids = [], [], []

    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        for i in range(0, len(text), chunk_size - overlap):
            chunk = text[i : i + chunk_size].strip()
            if len(chunk) > 40:
                chunks.append(chunk)
                metadatas.append({"source": filename, "page": page_num})
                ids.append(f"{filename}_p{page_num}_c{i}")

    if not chunks:
        return 0

    embeddings = embed_model.encode(chunks, normalize_embeddings=True).tolist()
    collection.upsert(
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids,
    )
    return len(chunks)