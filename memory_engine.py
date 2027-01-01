import json
import os
import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

INDEX_FILE = "my_memory.index"
CHUNKS_FILE = "my_chunks.json"

# Load real semantic embedding model (80MB, fast on CPU)
embedder = SentenceTransformer("all-MiniLM-L6-v2")
VECTOR_DIM = 384

def read_and_chunk_file(file_path, chunk_size=150):
    text = ""
    if file_path.endswith(".pdf"):
        reader = PdfReader(file_path)
        for page in reader.pages:
            text += (page.extract_text() or "") + "\n"
    else:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()

    words = text.split()
    chunks = [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size - 30)]
    return [c for c in chunks if len(c.strip()) > 30]

def memorize_file(file_path):
    chunks = read_and_chunk_file(file_path)
    if not chunks:
        return 0, 0

    if os.path.exists(INDEX_FILE) and os.path.exists(CHUNKS_FILE):
        index = faiss.read_index(INDEX_FILE)
        with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
            stored_chunks = json.load(f)
    else:
        index = faiss.IndexFlatIP(VECTOR_DIM)
        stored_chunks = []

    vectors = embedder.encode(chunks, normalize_embeddings=True).astype("float32")
    index.add(vectors)
    stored_chunks.extend(chunks)

    faiss.write_index(index, INDEX_FILE)
    with open(CHUNKS_FILE, "w", encoding="utf-8") as f:
        json.dump(stored_chunks, f)

    return len(chunks), len(stored_chunks)

def recall_memory(question, top_k=2):
    if not os.path.exists(INDEX_FILE) or not os.path.exists(CHUNKS_FILE):
        return ""

    index = faiss.read_index(INDEX_FILE)
    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        stored_chunks = json.load(f)

    if not stored_chunks:
        return ""

    q_vec = embedder.encode([question], normalize_embeddings=True).astype("float32")
    scores, indices = index.search(q_vec, top_k)

    # Only return memory if similarity score is genuinely relevant (> 0.35)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if score > 0.35 and 0 <= idx < len(stored_chunks):
            results.append(stored_chunks[idx])
    return "\n".join(results)
