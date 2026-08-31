"""
TOOL 2: Policy Lookup
This is literally your Stage 1 RAG pipeline, wrapped as a callable
'tool' the agent can invoke. Note the difference from the calculator:
this one searches unstructured text, not structured rows.

(Using TF-IDF here in the sandbox demo for simplicity - on your machine,
this should import build_index()/retrieve() from your Stage 1
rag_pipeline.py, which uses the real sentence-transformers embeddings.)
"""
import os
import glob
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def _load_and_chunk_docs(docs_folder):
    chunk_store = []
    for filepath in glob.glob(os.path.join(docs_folder, "*.txt")):
        filename = os.path.basename(filepath)
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()
        words = text.split()
        chunk_size, overlap = 60, 12
        start = 0
        chunk_id = 0
        while start < len(words):
            chunk = " ".join(words[start:start + chunk_size])
            chunk_store.append({"source": filename, "chunk_id": chunk_id, "text": chunk})
            start += (chunk_size - overlap)
            chunk_id += 1
    return chunk_store


_docs_folder = os.path.join(os.path.dirname(__file__), "docs")
_chunk_store = _load_and_chunk_docs(_docs_folder)
# stop_words='english' filters out common filler words (is, the, of, what...)
# before computing similarity. Without this, an irrelevant query like
# "What is the capital of France?" can still score above the threshold
# just from sharing words like "is"/"the"/"of" with the policy documents -
# a real false-positive bug this test suite caught.
_vectorizer = TfidfVectorizer(stop_words="english")
_chunk_vectors = _vectorizer.fit_transform([c["text"] for c in _chunk_store])


def lookup_policy(question: str) -> str:
    """
    Searches company policy documents and returns the top-3 most
    relevant chunks (not just 1) - this gives the LLM enough context
    to synthesize a complete answer in a single call, instead of
    getting a truncated chunk and trying again with a reworded query.
    """
    query_vector = _vectorizer.transform([question])
    scores = cosine_similarity(query_vector, _chunk_vectors)[0]
    top_indices = scores.argsort()[::-1][:3]

    results = []
    for idx in top_indices:
        if scores[idx] >= 0.1:
            chunk = _chunk_store[idx]
            results.append(f"From {chunk['source']}: {chunk['text']}")

    if not results:
        return "No relevant policy information found."

    return "\n\n".join(results)


if __name__ == "__main__":
    print(lookup_policy("What is the work from home policy?"))
    print()
    print(lookup_policy("What is the meal allowance for international travel?"))
