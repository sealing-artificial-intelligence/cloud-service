import numpy as np
import pyopencl as cl
from sklearn.cluster import MiniBatchKMeans

class ProductQuantizer:
    def __init__(self, M=8, Ks=256):
        self.M = M
        self.Ks = Ks
        self.codebooks = []
        self.subvector_dim = None
        self.ctx = cl.create_some_context()
        self.queue = cl.CommandQueue(self.ctx)
        self._build_kernel()

    def _build_kernel(self):
        kernel_code = """
        __kernel void pq_encode(
            __global const float *subvectors,
            __global const float *centers,
            __global ushort *codes,
            int subvector_dim,
            int Ks
        ) {
            int gid = get_global_id(0);
            float min_dist = FLT_MAX;
            int best_k = -1;

            for (int k = 0; k < Ks; ++k) {
                float dist = 0.0f;
                for (int d = 0; d < subvector_dim; ++d) {
                    float diff = subvectors[gid * subvector_dim + d] - centers[k * subvector_dim + d];
                    dist += diff * diff;
                }
                if (dist < min_dist) {
                    min_dist = dist;
                    best_k = k;
                }
            }
            codes[gid] = best_k;
        }
        """
        self.prg = cl.Program(self.ctx, kernel_code).build()

    def fit(self, X):
        N, D = X.shape
        assert D % self.M == 0, "Embedding dimension must be divisible by M"
        self.subvector_dim = D // self.M

        self.codebooks = []
        for m in range(self.M):
            subvectors = X[:, m*self.subvector_dim:(m+1)*self.subvector_dim]
            kmeans = MiniBatchKMeans(n_clusters=self.Ks, batch_size=10000, random_state=42)
            kmeans.fit(subvectors)
            self.codebooks.append(kmeans.cluster_centers_.astype(np.float32))

    def encode(self, X, batch_size=10000):
        N, D = X.shape
        codes = np.empty((N, self.M), dtype=np.uint16)
        mf = cl.mem_flags

        for m in range(self.M):
            centers = self.codebooks[m]
            sub_dim_start = m * self.subvector_dim
            sub_dim_end = (m + 1) * self.subvector_dim

            for start in range(0, N, batch_size):
                end = min(start + batch_size, N)
                subvectors = X[start:end, sub_dim_start:sub_dim_end].astype(np.float32)
                num_sub = end - start

                subvectors_flat = subvectors.flatten()
                centers_flat = centers.flatten()
                output = np.empty(num_sub, dtype=np.uint16)

                subvectors_buf = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=subvectors_flat)
                centers_buf = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=centers_flat)
                output_buf = cl.Buffer(self.ctx, mf.WRITE_ONLY, output.nbytes)

                self.prg.pq_encode(
                    self.queue,
                    (num_sub,),
                    None,
                    subvectors_buf,
                    centers_buf,
                    output_buf,
                    np.int32(self.subvector_dim),
                    np.int32(self.Ks)
                )

                cl.enqueue_copy(self.queue, output, output_buf)
                codes[start:end, m] = output

        return codes

    def decode(self, codes):
        N = codes.shape[0]
        D = self.subvector_dim * self.M
        X_recon = np.empty((N, D), dtype=np.float32)
        for m in range(self.M):
            centers = self.codebooks[m]
            X_recon[:, m*self.subvector_dim:(m+1)*self.subvector_dim] = centers[codes[:, m]]
        return X_recon
