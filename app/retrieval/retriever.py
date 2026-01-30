from app.embeddings.embedder import Embedder
from app.vector_store.faiss_index import FaissIndex
from app.vector_store.chroma_store import ChromaStore
from app.vector_store.id_mapper import IdMapper


class Retriever:
    """
    Handles end-to-end retrieval:
    query embedding → FAISS search → chunk ID mapping → Chroma fetch
    """

    def __init__(
        self,
        embedder: Embedder,
        faiss_index: FaissIndex,
        chroma_store: ChromaStore,
        id_mapper: IdMapper,
    ):
        self.embedder = embedder
        self.faiss_index = faiss_index
        self.chroma_store = chroma_store
        self.id_mapper = id_mapper

    def retrieve(self, query: str, top_k: int = 5, document_id: str | None = None):
        """
        Retrieve top-k relevant chunks for a query.
        Optionally filter by document_id.
        """

        # 1️⃣ Embed query
        query_vector = self.embedder.embed_query(query)

        # 2️⃣ FAISS search
        faiss_indices = self.faiss_index.search(query_vector, top_k)

        # 3️⃣ Map FAISS indices → chunk IDs
        chunk_ids = self.id_mapper.get_chunk_ids(faiss_indices)

        if not chunk_ids:
            return []

        # 4️⃣ Fetch chunks from Chroma
        results = self.chroma_store.get_chunks_by_ids(chunk_ids)

        documents = results.get("documents", [])
        metadatas = results.get("metadatas", [])

        # 5️⃣ Optional document-level filtering
        retrieved_chunks = []
        for doc, meta in zip(documents, metadatas):
            if document_id and meta.get("document_id") != document_id:
                continue

            retrieved_chunks.append({
                "text": doc,
                "metadata": meta
            })

        return retrieved_chunks
