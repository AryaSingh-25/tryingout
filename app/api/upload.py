from fastapi import APIRouter, UploadFile, File, HTTPException
import os
import uuid

from app.ingestion.docx_loader import (
    extract_text_from_docx,
    detect_headings,
    assign_contextual_levels,
)
from app.ingestion.pdf_loader import (
    extract_text_from_pdf,
    detect_pdf_headings,
)

from app.chunking.semantic_chunker import create_semantic_chunks
from app.chunking.merge_utils import merge_empty_parent_chunks
from app.embeddings.embedder import Embedder
from app.vector_store.faiss_index import FaissIndex
from app.vector_store.chroma_store import ChromaStore
from app.vector_store.id_mapper import IdMapper


router = APIRouter()

UPLOAD_DIR = "data/raw_docs"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Shared components (initialized once)
embedder = Embedder()
faiss_index = None
id_mapper = IdMapper()
chroma_store = ChromaStore()


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    global faiss_index

    filename = file.filename.lower()
    document_id = str(uuid.uuid4())
    file_path = os.path.join(UPLOAD_DIR, f"{document_id}_{file.filename}")

    # Save file
    with open(file_path, "wb") as f:
        f.write(await file.read())

    # -------- 1️⃣ Extract text based on file type --------
    if filename.endswith(".docx"):
        paragraphs = extract_text_from_docx(file_path)
        paragraphs = detect_headings(paragraphs)

    elif filename.endswith(".pdf"):
        paragraphs = extract_text_from_pdf(file_path)
        paragraphs = detect_pdf_headings(paragraphs)

    else:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Only DOCX and PDF are supported.",
        )

    # -------- 2️⃣ Assign section context --------
    paragraphs = assign_contextual_levels(paragraphs)

    # -------- 3️⃣ Semantic chunking --------
    chunks = create_semantic_chunks(
        paragraphs=paragraphs,
        document_id=document_id,
        source_file=file.filename,
    )

    chunks = merge_empty_parent_chunks(chunks)

    # -------- 4️⃣ Filter chunks to embed --------
    chunks_to_embed = [c for c in chunks if c.get("section_level") != 0]

    if not chunks_to_embed:
        return {
            "document_id": document_id,
            "status": "uploaded",
            "message": "No valid content chunks found.",
        }

    # -------- 5️⃣ Embeddings --------
    texts = [" ".join(c["content"]) for c in chunks_to_embed]
    embeddings = embedder.embed_texts(texts)

    if faiss_index is None:
        faiss_index = FaissIndex(dim=embeddings.shape[1])

    faiss_index.add_vectors(embeddings, chunks)

    # -------- 6️⃣ FAISS ↔ Chunk ID mapping --------
    chunk_ids = [c["chunk_id"] for c in chunks_to_embed]
    id_mapper.add_chunk_ids(chunk_ids)

    # -------- 7️⃣ Store chunks in Chroma --------
    chroma_store.add_chunks(chunks_to_embed)

    return {
        "document_id": document_id,
        "status": "uploaded",
        "message": f"{len(chunks_to_embed)} chunks indexed successfully.",
    }
