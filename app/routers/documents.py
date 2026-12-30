from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from ..auth import allowed_collections, current_user, require_role
from ..config import settings
from ..db import get_db
from ..ingestion.extract import ALLOWED_EXTENSIONS, extract_text, sanitize_filename
from ..ingestion.pipeline import ingest_document, reindex_document
from ..models import Chunk, Collection, Document

router = APIRouter(prefix="/api/documents", tags=["documents"])


def _serialize(db: Session, document: Document) -> dict:
    collection = db.get(Collection, document.collection_id)
    return {
        "id": document.id,
        "slug": document.slug,
        "title": document.title,
        "collection": collection.name if collection else None,
        "source_filename": document.source_filename,
        "version": document.version,
        "status": document.status,
        "error": document.error,
        "page_count": document.page_count,
        "chunk_count": db.query(Chunk).filter_by(document_id=document.id).count(),
        "checksum": document.checksum[:16],
    }


@router.get("")
def list_documents(user: dict = Depends(current_user), db: Session = Depends(get_db)):
    allowed = allowed_collections(user["role"])
    rows = (
        db.query(Document)
        .join(Collection, Document.collection_id == Collection.id)
        .filter(Collection.name.in_(allowed))
        .order_by(Document.id)
        .all()
    )
    return {"documents": [_serialize(db, d) for d in rows]}


@router.get("/{document_id}")
def get_document(document_id: int, user: dict = Depends(current_user),
                 db: Session = Depends(get_db)):
    document = db.get(Document, document_id)
    collection = db.get(Collection, document.collection_id) if document else None
    if document is None or collection is None or collection.name not in allowed_collections(user["role"]):
        # Do not reveal existence of restricted documents.
        raise HTTPException(status_code=404, detail="document not found")
    result = _serialize(db, document)
    result["chunks"] = [
        {"chunk_id": c.id, "section_title": c.section_title,
         "page_from": c.page_from, "page_to": c.page_to, "text": c.text[:400]}
        for c in sorted(document.chunks, key=lambda c: c.chunk_index)
    ]
    return result


@router.post("")
async def upload_document(
    file: UploadFile = File(...),
    collection: str = Form("public-internal"),
    user: dict = Depends(require_role("admin", "support")),
    db: Session = Depends(get_db),
):
    if collection not in allowed_collections(user["role"]):
        raise HTTPException(status_code=403, detail="cannot write to this collection")
    filename = sanitize_filename(file.filename or "upload")
    suffix = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"unsupported file type: {suffix}")
    data = await file.read()
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail="file too large")
    try:
        text = extract_text(filename, data)
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    title = filename.rsplit(".", 1)[0]
    document = ingest_document(
        db, collection_name=collection, title=title, text=text,
        source_filename=filename, mime_type=file.content_type or "text/plain",
        created_by=user["role"],
    )
    return _serialize(db, document)


@router.post("/{document_id}/reindex")
def reindex(document_id: int, user: dict = Depends(require_role("admin")),
            db: Session = Depends(get_db)):
    document = db.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="document not found")
    return _serialize(db, reindex_document(db, document))


@router.delete("/{document_id}")
def delete_document(document_id: int, user: dict = Depends(require_role("admin")),
                    db: Session = Depends(get_db)):
    document = db.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="document not found")
    db.delete(document)
    db.commit()
    return {"deleted": document_id}
