"""
Pytest configuration for rag/ tests.

Adds both the rag/ directory and its parent (ai_engineer_test/) to sys.path so that:
  - `from core.xxx import ...`  works (rag/ in path)
  - `from rag import ...`        works (ai_engineer_test/ in path)
  - `import api`                 works (rag/ in path)

SentenceTransformer is patched before any test module imports it so that
unit tests run without loading the real ~80 MB model.
"""

import hashlib
import sys
import os
from unittest.mock import patch

import numpy as np

# ── sys.path setup ──────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
_RAG_DIR = os.path.abspath(os.path.join(_HERE, ".."))          # rag/
_ROOT_DIR = os.path.abspath(os.path.join(_HERE, "..", ".."))   # ai_engineer_test/

for _p in (_RAG_DIR, _ROOT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ── lightweight SentenceTransformer mock ────────────────────────────────────
EMBED_DIM = 16  # small dimension keeps tests fast


class _MockSentenceTransformer:
    """Returns deterministic unit-norm embeddings keyed by text content."""

    def __init__(self, model_name="all-MiniLM-L6-v2"):
        pass

    def encode(self, input, convert_to_numpy=True, **kwargs):
        if isinstance(input, list):
            return np.stack([self._embed(t) for t in input]).astype("float32")
        return self._embed(input).astype("float32")

    @staticmethod
    def _embed(text: str) -> np.ndarray:
        seed = int(hashlib.md5(text.encode()).hexdigest(), 16) % (2**31)
        rng = np.random.RandomState(seed)
        v = rng.rand(EMBED_DIM).astype("float32")
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else v


# Start patch before any test module is imported
_patcher = patch("sentence_transformers.SentenceTransformer", _MockSentenceTransformer)
_patcher.start()
