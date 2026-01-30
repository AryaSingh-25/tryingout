from typing import List, Optional
import uuid


def create_semantic_chunks(
    paragraphs: List[dict],
    document_id: Optional[str] = None,
    source_file: Optional[str] = None,
    max_chunk_size: int = 500,
) -> List[dict]:
    """
    Create semantic chunks from structured paragraphs.
    Each chunk is aligned with downstream embedding + vector storage.
    """

    chunks = []
    current_chunk: List[str] = []
    current_length = 0

    current_section = None
    current_section_level = None

    for p in paragraphs:
        text = p.get("text", "").strip()
        if not text:
            continue

        section = p.get("section")
        section_level = p.get("section_level")

        # Section boundary → flush chunk
        if section != current_section and current_chunk:
            chunks.append({
                "chunk_id": str(uuid.uuid4()),
                "document_id": document_id,
                "source_file": source_file,
                "section": current_section,
                "section_level": current_section_level,
                "content": current_chunk,
            })
            current_chunk = []
            current_length = 0

        current_section = section
        current_section_level = section_level

        current_chunk.append(text)
        current_length += len(text)

        if current_length >= max_chunk_size:
            chunks.append({
                "chunk_id": str(uuid.uuid4()),
                "document_id": document_id,
                "source_file": source_file,
                "section": current_section,
                "section_level": current_section_level,
                "content": current_chunk,
            })
            current_chunk = []
            current_length = 0

    # Flush final chunk
    if current_chunk:
        chunks.append({
            "chunk_id": str(uuid.uuid4()),
            "document_id": document_id,
            "source_file": source_file,
            "section": current_section,
            "section_level": current_section_level,
            "content": current_chunk,
        })

    return chunks
