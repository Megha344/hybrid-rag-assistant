import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder

embed_model = SentenceTransformer("BAAI/bge-small-en-v1.5")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="knowledge_base")

def retrieve_and_rerank(query: str, initial_k: int = 10, top_k: int = 3) -> list[dict]:
    if collection.count() == 0:
        return []

    q_emb = embed_model.encode([query], normalize_embeddings=True).tolist()
    results = collection.query(
        query_embeddings=q_emb,
        n_results=min(initial_k, collection.count()),
    )

    docs = results["documents"][0]
    metas = results["metadatas"][0]
    if not docs:
        return []

    pairs = [[query, doc] for doc in docs]
    scores = reranker.predict(pairs)

    ranked = sorted(zip(scores, docs, metas), key=lambda x: x[0], reverse=True)
    return [
        {"text": doc, "meta": meta, "score": round(float(score), 3)}
        for score, doc, meta in ranked[:top_k]
    ]