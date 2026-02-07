
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

def answer_query(question):
    texts = np.load("chroma_store/doc_texts.npy", allow_pickle=True)
    embeddings = np.load("chroma_store/doc_embeddings.npy")

    model = SentenceTransformer("all-MiniLM-L6-v2")
    query_embedding = model.encode([question])

    scores = cosine_similarity(query_embedding, embeddings)
    idx = scores.argmax()

    return texts[idx][:300], float(scores[0][idx])
