import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
import pickle
import pyopencl as cl

_data_cache = {}

def load_pickle_cached(path):
    path = str(path)
    if path not in _data_cache:
        with open(path, "rb") as f:
            _data_cache[path] = pickle.load(f)
    return _data_cache[path]

base = Path("science")

embeddings = load_pickle_cached(base / "embeddings.pkl")
answers    = load_pickle_cached(base / "science_answers.pkl")
prompts    = load_pickle_cached(base / "science_questions.pkl")
codebook_data = load_pickle_cached(base / "codebook_data.pkl")
codes         = load_pickle_cached(base / "codes.pkl")

sentence_transformer = SentenceTransformer("all-MiniLM-L6-v2")

def find_nearest_quantized_embedding_index_science(query, codebook_data, codes):
    M = codebook_data["M"]
    subvector_dim = codebook_data["subvector_dim"]
    codebooks = codebook_data["codebooks"] 
    N = codes.shape[0]
    D = subvector_dim * M

    assert query.shape[0] == D, f"Query vector has incorrect dimension: got {query.shape[0]}, expected {D}"

    Ks = codebooks[0].shape[0]
    cb_array = np.array(codebooks, dtype=np.float32) 

    codes = codes.astype(np.uint16)
    query = query.astype(np.float32)

    ctx = cl.create_some_context()
    queue = cl.CommandQueue(ctx)

    kernel_code = """
    __kernel void pq_distance(
        __global const float *query,
        __global const float *codebooks,   // shape: M * Ks * subvector_dim
        __global const ushort *codes,       // shape: N * M
        __global float *distances,
        const int N,
        const int M,
        const int Ks,
        const int subvector_dim
    )
    {
        int idx = get_global_id(0);
        if (idx >= N) return;

        float dist = 0.0f;
        for (int m = 0; m < M; m++) {
            ushort code = codes[idx * M + m];
            // codebook offset for codebook m and code code
            int cb_start = m * Ks * subvector_dim + code * subvector_dim;
            int query_start = m * subvector_dim;

            for (int d = 0; d < subvector_dim; d++) {
                float diff = query[query_start + d] - codebooks[cb_start + d];
                dist += diff * diff;
            }
        }
        distances[idx] = sqrt(dist);
    }
    """

    prg = cl.Program(ctx, kernel_code).build()

    mf = cl.mem_flags

    cb_flat = cb_array.reshape(-1)

    codes_flat = codes.reshape(-1)

    query_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=query)
    codebooks_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=cb_flat)
    codes_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=codes_flat)
    distances_buf = cl.Buffer(ctx, mf.WRITE_ONLY, size=N * 4)

    prg.pq_distance(queue, (N,), None,
                    query_buf, codebooks_buf, codes_buf, distances_buf,
                    np.int32(N), np.int32(M), np.int32(Ks), np.int32(subvector_dim))

    distances = np.empty(N, dtype=np.float32)
    cl.enqueue_copy(queue, distances, distances_buf)

    nearest_idx = int(np.argmin(distances))

    return nearest_idx
