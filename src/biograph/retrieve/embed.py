"""Text embeddings, with a dependency-free fallback.

`HashingEmbedder` is deterministic and needs nothing beyond numpy, so tests and
CI never download a model.  It is a bag-of-words hash, not a semantic model, and
the README says so plainly.  `SentenceTransformerEmbedder` is the real one and
uses Apple Silicon's MPS backend when it is available.
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Any, Protocol, runtime_checkable

import numpy as np

log = logging.getLogger(__name__)

_TOKEN = re.compile(r"[a-z0-9]+")


def _stable_hash(token: str, salt: int) -> int:
    """Process-independent hash.

    Python's built-in `hash()` is randomised per process for strings, which
    would make stored vectors disagree with freshly computed ones.
    """
    digest = hashlib.blake2b(f"{salt}:{token}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big")


@runtime_checkable
class Embedder(Protocol):
    name: str
    dim: int

    def encode(self, texts: list[str]) -> list[list[float]]: ...


class HashingEmbedder:
    """Hashed bag-of-words with L2 normalisation. Deterministic, not semantic."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in _TOKEN.findall(text.lower()):
                # Two hashes per token: one for the bucket, one for the sign,
                # which keeps unrelated tokens from always adding up.
                bucket = _stable_hash(token, 0) % self.dim
                sign = 1.0 if _stable_hash(token, 1) % 2 == 0 else -1.0
                vectors[row, bucket] += sign
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (vectors / norms).tolist()


class SentenceTransformerEmbedder:
    """Real sentence embeddings. Requires the optional `embed` extra."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:  # pragma: no cover - optional dependency
            raise ImportError(
                "sentence-transformers is not installed. "
                'Install it with: pip install -e ".[embed]"'
            ) from error

        device = self._pick_device()
        log.info("loading %s on %s", model_name, device)
        self._model = SentenceTransformer(model_name, device=device)
        self.dim = int(self._model.get_sentence_embedding_dimension())
        self.name = model_name

    @staticmethod
    def _pick_device() -> str:
        try:
            import torch
        except ImportError:  # pragma: no cover
            return "cpu"
        if torch.backends.mps.is_available():  # Apple Silicon
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True,
                                     show_progress_bar=False, batch_size=32)
        return [vector.tolist() for vector in vectors]


def build_embedder(settings: Any) -> Embedder:
    """Pick an embedder from settings, falling back if the model is unavailable."""
    if settings.embedder == "sentence-transformers":
        try:
            return SentenceTransformerEmbedder(settings.embed_model)
        except ImportError as error:
            log.warning("%s; using the hashing embedder instead", error)
    return HashingEmbedder(settings.embed_dim)
