"""Ingestion pipeline: extract -> chunk -> embed -> store.

Runs synchronously in local/test mode. In the Compose deployment Redis
is provisioned for a Celery worker (documented in README); the sync
path remains the fallback and is what tests exercise.
"""
from __future__ import annotations

import hashlib
import json

from sqlalchemy.orm import Session

from ..models import Chunk, Collection, Document
from ..rag.chunking import chunk_document
from ..rag.embeddings import embed_text


def get_or_create_collection(db: Session, name: str) -> Collection:
    collection = db.query(Collection).filter_by(name=name).first()
    if collection is None:
        collection = Collection(name=name, description=f"Synthetic demo collection {name}")
        db.add(collection)
        db.flush()
    return collection


def ingest_document(
    db: Session,
    *,
    collection_name: str,
    title: str,
    text: str,
    slug: str = "",
    source_filename: str = "",
    mime_type: str = "text/plain",
    created_by: str = "demo",
) -> Document:
    collection = get_or_create_collection(db, collection_name)
    drafts = chunk_document(text)
    document = Document(
        collection_id=collection.id,
        slug=slug,
        title=title,
        source_filename=source_filename,
        mime_type=mime_type,
        status="indexed" if drafts else "error",
        error="" if drafts else "no chunks produced",
        checksum=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        page_count=max((d.page_to for d in drafts), default=1),
        created_by=created_by,
    )
    db.add(document)
    db.flush()
    for draft in drafts:
        db.add(
            Chunk(
                document_id=document.id,
                chunk_index=draft.chunk_index,
                page_from=draft.page_from,
                page_to=draft.page_to,
                section_title=draft.section_title,
                text=draft.text,
                token_count=draft.token_count,
                embedding_json=json.dumps(embed_text(draft.text)),
                metadata_json=json.dumps({"slug": slug, "collection": collection_name}),
            )
        )
    db.commit()
    db.refresh(document)
    return document


def reindex_document(db: Session, document: Document) -> Document:
    """Re-chunk/re-embed a document from its stored chunk text."""
    text_parts = []
    current_section = None
    for chunk in sorted(document.chunks, key=lambda c: c.chunk_index):
        if chunk.section_title != current_section:
            text_parts.append(f"## {chunk.section_title}")
            current_section = chunk.section_title
        text_parts.append(chunk.text)
    collection = db.get(Collection, document.collection_id)
    slug, title = document.slug, document.title
    db.delete(document)
    db.flush()
    return ingest_document(
        db,
        collection_name=collection.name if collection else "public-internal",
        title=title,
        text="\n\n".join(text_parts),
        slug=slug,
    )
