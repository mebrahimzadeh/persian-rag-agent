import json
import os
import sys
import tempfile
from pathlib import Path

# Isolated temp database, set before importing the app.
_tmp = tempfile.mkdtemp(prefix="persian-rag-test-")
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp}/test.db"
os.environ.setdefault("JWT_SECRET", "test-secret")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as test_client:
        yield test_client


def login(client, role: str) -> dict:
    response = client.post("/api/auth/demo-login", json={"role": role})
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def chat_events(client, headers: dict, message: str) -> list[dict]:
    response = client.post("/api/chat", json={"message": message}, headers=headers)
    assert response.status_code == 200
    events = []
    for block in response.text.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return events


def done_event(events: list[dict]) -> dict:
    return next(e for e in events if e["type"] == "done")
