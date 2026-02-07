from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from pypdf import PdfReader
import os

docs_path = "data/docs"
store_path = "chroma_store"

os.makedirs(store_path, exist_ok=True)

texts = []

for file in os.listdir(docs_path):
    if file.endswith(".pdf"):
        reader = PdfReader(os.path.join(docs_path, file))
        for page in reader.pages:
            text = page.extract_text()
            if text:
                texts.append(text)

model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(texts)

np.save(os.path.join(store_path, "doc_embeddings.npy"), embeddings)
np.save(os.path.join(store_path, "doc_texts.npy"), texts)

print("PDF ingestion completed successfully")
