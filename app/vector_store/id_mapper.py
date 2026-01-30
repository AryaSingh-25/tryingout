class IdMapper:
    """
    Maintains a mapping between FAISS internal indices
    and application-level chunk IDs.
    """

    def __init__(self):
        # index position -> chunk_id
        self._faiss_to_chunk_id = []

    def add_chunk_ids(self, chunk_ids: list):
        """
        Add chunk IDs in the same order as vectors
        are added to FAISS.
        """
        self._faiss_to_chunk_id.extend(chunk_ids)

    def get_chunk_ids(self, faiss_indices: list) -> list:
        """
        Convert FAISS result indices to chunk IDs.
        """
        return [
            self._faiss_to_chunk_id[i]
            for i in faiss_indices
            if i < len(self._faiss_to_chunk_id)
        ]

    def __len__(self):
        return len(self._faiss_to_chunk_id)
