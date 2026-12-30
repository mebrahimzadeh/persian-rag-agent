"""Deterministic hashing embeddings for mock/CI mode.

The default embedding provider is a signed feature-hashing embedding over
word tokens and character 3-grams. It is fully deterministic (same text
-> same vector on every machine), needs no model download, and is good
enough to exercise the vector leg of hybrid retrieval in CI. A real
embedding model can be configured via EMBEDDING_PROVIDER /
EMBEDDING_BASE_URL / EMBEDDING_MODEL (OpenAI-compatible /embeddings);
that path is documented in the README and is not used in mock mode.
"""
from __future__ import annotations

import hashlib
import math
import os

from .normalize import tokenize

DEFAULT_DIM = 256


def embedding_dim() -> int:
    try:
        return int(os.environ.get("EMBEDDING_DIM", DEFAULT_DIM))
    except ValueError:
        return DEFAULT_DIM


def _hash_feature(feature: str, dim: int) -> tuple[int, float]:
    digest = hashlib.md5(feature.encode("utf-8")).digest()
    idx = int.from_bytes(digest[:4], "little") % dim
    sign = 1.0 if digest[4] % 2 == 0 else -1.0
    return idx, sign


def embed_text(text: str, dim: int | None = None) -> list[float]:
    dim = dim or embedding_dim()
    vec = [0.0] * dim
    tokens = tokenize(text)
    for tok in tokens:
        idx, sign = _hash_feature("w:" + tok, dim)
        vec[idx] += sign
        padded = f"#{tok}#"
        for i in range(len(padded) - 2):
            gram = padded[i : i + 3]
            idx, sign = _hash_feature("c:" + gram, dim)
            vec[idx] += 0.35 * sign
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0:
        return vec
    return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    from operator import mul

    return sum(map(mul, a, b))
