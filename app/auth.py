"""Demo authentication: role picker -> short-lived HMAC-signed token.

This is NOT production auth (no passwords, no SSO). It exists so the
demo can show RBAC/ACL behavior per role. Tokens are JWT-shaped
(header.payload.signature, HS256) implemented with the stdlib.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time

from fastapi import Depends, Header, HTTPException

from .config import settings

ROLES = ("admin", "support", "employee", "viewer")

# Collection -> roles allowed to read. ACL is enforced before retrieval.
COLLECTION_ACCESS: dict[str, tuple[str, ...]] = {
    "public-internal": ("admin", "support", "employee", "viewer"),
    "support-only": ("admin", "support"),
    "finance-restricted": ("admin",),
}


def allowed_collections(role: str) -> list[str]:
    return [name for name, roles in COLLECTION_ACCESS.items() if role in roles]


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(data: str) -> bytes:
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))


def issue_token(role: str, ttl_seconds: int = 3600) -> str:
    if role not in ROLES:
        raise ValueError(f"unknown role: {role}")
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {"sub": f"demo-{role}", "role": role, "exp": int(time.time()) + ttl_seconds}
    signing_input = f"{_b64(json.dumps(header).encode())}.{_b64(json.dumps(payload).encode())}"
    sig = hmac.new(
        settings.jwt_secret.encode(), signing_input.encode(), hashlib.sha256
    ).digest()
    return f"{signing_input}.{_b64(sig)}"


def verify_token(token: str) -> dict:
    try:
        header_b64, payload_b64, sig_b64 = token.split(".")
    except ValueError:
        raise HTTPException(status_code=401, detail="invalid token")
    signing_input = f"{header_b64}.{payload_b64}"
    expected = hmac.new(
        settings.jwt_secret.encode(), signing_input.encode(), hashlib.sha256
    ).digest()
    if not hmac.compare_digest(expected, _unb64(sig_b64)):
        raise HTTPException(status_code=401, detail="invalid token signature")
    payload = json.loads(_unb64(payload_b64))
    if payload.get("exp", 0) < int(time.time()):
        raise HTTPException(status_code=401, detail="token expired")
    if payload.get("role") not in ROLES:
        raise HTTPException(status_code=401, detail="invalid role")
    return payload


def current_user(authorization: str | None = Header(default=None)) -> dict:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="missing bearer token")
    payload = verify_token(authorization.removeprefix("Bearer ").strip())
    return {"sub": payload["sub"], "role": payload["role"]}


def require_role(*roles: str):
    def _check(user: dict = Depends(current_user)) -> dict:
        if user["role"] not in roles:
            raise HTTPException(status_code=403, detail="forbidden for role")
        return user

    return _check
