"""Seed synthetic demo data into the database (idempotent by default)."""
from __future__ import annotations

import json
from pathlib import Path

from sqlalchemy.orm import Session

from .auth import COLLECTION_ACCESS, ROLES
from .ingestion.pipeline import get_or_create_collection, ingest_document
from .models import CollectionAccess, Document, Record, User

ROOT = Path(__file__).resolve().parent.parent


def seed_demo(db: Session, force: bool = False) -> dict:
    if db.query(Document).count() > 0 and not force:
        return {"seeded": False, "reason": "documents already exist",
                "documents": db.query(Document).count()}
    if force:
        for model in (Document, Record, User, CollectionAccess):
            db.query(model).delete()
        db.commit()

    for role in ROLES:
        db.add(User(email=f"{role}@demo.local", display_name=f"Demo {role}", role=role))
    for collection_name, roles in COLLECTION_ACCESS.items():
        collection = get_or_create_collection(db, collection_name)
        for role in ROLES:
            db.add(CollectionAccess(
                collection_id=collection.id, role=role,
                can_read=1 if role in roles else 0,
                can_write=1 if role == "admin" else 0,
            ))
    db.commit()

    manifest = json.loads(
        (ROOT / "data" / "synthetic" / "manifest.json").read_text(encoding="utf-8")
    )
    chunk_total = 0
    for doc in manifest["documents"]:
        text = (ROOT / "data" / "synthetic" / "documents" / doc["filename"]).read_text(
            encoding="utf-8"
        )
        document = ingest_document(
            db,
            collection_name=doc["collection"],
            title=doc["title"],
            text=text,
            slug=doc["slug"],
            source_filename=doc["filename"],
            mime_type="text/markdown",
            created_by="seed",
        )
        chunk_total += len(document.chunks)

    records = json.loads(
        (ROOT / "data" / "synthetic" / "records.json").read_text(encoding="utf-8")
    )["records"]
    for record in records:
        db.add(Record(
            record_type=record["record_type"],
            external_ref=record["external_ref"],
            title=record["title"],
            status=record["status"],
            owner_role=record["owner_role"],
            payload_json=json.dumps(record["payload"], ensure_ascii=False),
        ))
    db.commit()
    return {"seeded": True, "documents": len(manifest["documents"]),
            "chunks": chunk_total, "records": len(records)}
