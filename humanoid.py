import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from product_quantizer import ProductQuantizer
import pickle

_data_cache = {}

def load_pickle_cached(path):
    path = str(path)
    if path not in _data_cache:
        with open(path, "rb") as f:
            _data_cache[path] = pickle.load(f)
    return _data_cache[path]

base = Path("human")

embeddings = load_pickle_cached(base / "human_embeddings.pkl")
answers    = load_pickle_cached(base / "human_answers.pkl")
prompts    = load_pickle_cached(base / "human_prompts.pkl")
codebook_data = load_pickle_cached(base / "codebook_data.pkl")
codes         = load_pickle_cached(base / "codes.pkl")


sentence_transformer = SentenceTransformer("all-MiniLM-L6-v2")

def find_nearest_quantized_embedding_index_human(query, codebook_data, codes):
    M = codebook_data["M"]
    subvector_dim = codebook_data["subvector_dim"]
    codebooks = codebook_data["codebooks"]
    N = codes.shape[0]
    D = subvector_dim * M

    assert query.shape[0] == D, f"Query vector has incorrect dimension: got {query.shape[0]}, expected {D}"

    min_dist = float('inf')
    nearest_idx = -1

    for i in range(N):
        recon = np.zeros(D, dtype=np.float32)
        for m in range(M):
            recon[m*subvector_dim:(m+1)*subvector_dim] = codebooks[m][codes[i, m]]
        dist = np.linalg.norm(query - recon)
        if dist < min_dist:
            min_dist = dist
            nearest_idx = i

    return nearest_idx
