from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.core.config import settings
from app.ingestion.pipeline import ingest_pdf
from app.ingestion.chunker import create_chunks
from app.retrieval.embeddings import EmbeddingModel
from app.retrieval.qdrant_store import QdrantStore

router = APIRouter()

PROJECT_ROOT = Path(__file__).resolve().parents[3]

UPLOAD_DIR = PROJECT_ROOT / "data" / "raw" / "uploads"

MAX_FILE_SIZE = 25 * 1024 * 1024

embedding_model = EmbeddingModel(settings.embedding_model)
qdrant_store = QdrantStore()


@router.post("/documents/upload")
def upload_document(file: UploadFile = File(...)):

    if not file.filename or Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )

    try:
        content = file.file.read(MAX_FILE_SIZE + 1)

        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="File size exceeds the 25 MB limit."
            )

        if not content.startswith(b"%PDF-"):
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is not a valid PDF."
            )

        original_name = Path(file.filename).stem

        safe_name = "".join(
            char if char.isalnum() or char in "-_" else "_"
            for char in original_name
        )[:80]

        document_id = f"{safe_name}_{uuid4().hex[:8]}"

        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

        pdf_path = UPLOAD_DIR / f"{document_id}.pdf"
        pdf_path.write_bytes(content)

        records = ingest_pdf(
            pdf_path=pdf_path,
            document_id=document_id
        )

        if not records:
            raise HTTPException(
                status_code=422,
                detail="No extractable text or tables found in the PDF."
            )

        chunks = create_chunks(records)

        if not chunks:
            raise HTTPException(
                status_code=422,
                detail="No document chunks could be created."
            )

        texts = [chunk.content for chunk in chunks]
        embeddings = embedding_model.embed_documents(texts)

        qdrant_store.ensure_collection()
        qdrant_store.upsert_chunks(chunks, embeddings)

        return {
            "status": "success",
            "message": "Document uploaded and indexed successfully.",
            "document_id": document_id,
            "filename": file.filename,
            "records_extracted": len(records),
            "chunks_created": len(chunks),
            "vectors_stored": len(embeddings),
            "qdrant_collection": settings.qdrant_collection
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Document processing failed: {str(exc)}"
        ) from exc

    finally:
        file.file.close()