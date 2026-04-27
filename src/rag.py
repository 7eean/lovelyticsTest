from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import DOCS_DIR, RAG_INDEX_PATH


@dataclass
class RetrievedChunk:
    source: str
    score: float
    text: str


def _chunk_text(text: str, chunk_size: int = 950, overlap: int = 180) -> List[str]:
    clean = " ".join(text.split())
    chunks: List[str] = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(clean):
        chunk = clean[start : start + chunk_size]
        if len(chunk.strip()) > 120:
            chunks.append(chunk.strip())
        start += step
    return chunks


def build_rag_index() -> Dict:
    documents = []
    for path in sorted(DOCS_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        for idx, chunk in enumerate(_chunk_text(text), start=1):
            documents.append({"source": f"{path.name}#chunk-{idx}", "text": chunk})
    if not documents:
        raise FileNotFoundError(f"No markdown documents found in {DOCS_DIR}")
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=9000)
    matrix = vectorizer.fit_transform([d["text"] for d in documents])
    artifact = {"vectorizer": vectorizer, "matrix": matrix, "documents": documents}
    RAG_INDEX_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(artifact, RAG_INDEX_PATH)
    return artifact


def load_or_build_rag_index() -> Dict:
    if not RAG_INDEX_PATH.exists():
        return build_rag_index()
    return joblib.load(RAG_INDEX_PATH)


def retrieve(question: str, top_k: int = 4) -> List[RetrievedChunk]:
    index = load_or_build_rag_index()
    query_vector = index["vectorizer"].transform([question])
    scores = cosine_similarity(query_vector, index["matrix"]).ravel()
    best_idx = scores.argsort()[::-1][:top_k]
    return [
        RetrievedChunk(source=index["documents"][i]["source"], score=float(scores[i]), text=index["documents"][i]["text"])
        for i in best_idx
        if scores[i] > 0
    ]


def answer_knowledge_question(question: str, top_k: int = 4) -> str:
    chunks = retrieve(question, top_k=top_k)
    if not chunks:
        return "I could not find enough evidence in the financial knowledge base to answer confidently."
    lines = ["### Knowledge base answer", "", "The answer below is grounded in the provided financial markdown documents:", ""]
    for chunk in chunks:
        snippet = chunk.text[:720].rsplit(" ", 1)[0]
        lines.append(f"- **Source:** `{chunk.source}` · relevance `{chunk.score:.2f}`  ")
        lines.append(f"  {snippet}...")
        lines.append("")
    lines.append("_Production note: this prototype uses local TF-IDF retrieval. The interface is designed so this component can be upgraded to Databricks Vector Search, FAISS, Chroma, Azure AI Search, or an embeddings service without changing the agent contract._")
    return "\n".join(lines)
