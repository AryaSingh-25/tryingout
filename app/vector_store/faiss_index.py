import faiss
import numpy as np
from typing import List


class FaissIndex:
    def __init__(self, dim: int):
        """
        dim = embedding dimension (e.g. 384 for MiniLM)
        """
        self.dim = dim
        self.index = faiss.IndexFlatL2(dim)
        self.documents: List[dict] = []

    def add_vectors(self, embeddings: np.ndarray, chunks: List[dict]):
        """
        embeddings: np.ndarray of shape (n, dim)
        chunks: list of chunk metadata dicts
        """
        if embeddings.shape[1] != self.dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.dim}, got {embeddings.shape[1]}"
            )

        self.index.add(embeddings)
        self.documents.extend(chunks)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[dict]:
        """
        query_embedding: np.ndarray of shape (1, dim)
        """
        distances, indices = self.index.search(query_embedding, top_k)

        results = []
        for idx in indices[0]:
            if idx < len(self.documents):
                results.append(self.documents[idx])

        return results
