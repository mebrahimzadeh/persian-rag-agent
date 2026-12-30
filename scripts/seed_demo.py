#!/usr/bin/env python3
"""Seed the synthetic demo database. Usage: python scripts/seed_demo.py [--force]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.db import SessionLocal, init_db
from app.seed import seed_demo

if __name__ == "__main__":
    init_db()
    db = SessionLocal()
    try:
        print(seed_demo(db, force="--force" in sys.argv))
    finally:
        db.close()
