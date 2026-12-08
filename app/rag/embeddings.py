"""Text embedders. FastEmbedEmbedder for real use; HashEmbedder for tests (no downloads)."""

import hashlib
import math
from typing import Protocol


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class HashEmbedder:
    """Deterministic bag of character trigrams hashed into `dim` buckets, L2-normalized."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.name = f"hash-{dim}"

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        t = f"  {text.casefold()}  "
        for i in range(len(t) - 2):
            h = int.from_bytes(hashlib.md5(t[i : i + 3].encode("utf-8")).digest()[:4], "little")
            vec[h % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FastEmbedEmbedder:
    def __init__(self, model: str) -> None:
        from fastembed import TextEmbedding

        supported = {m["model"] for m in TextEmbedding.list_supported_models()}
        if model not in supported:
            raise ValueError(f"embedding model {model!r} is not supported by fastembed")
        self.name = model
        self._model = TextEmbedding(model_name=model)
        self._e5 = "e5" in model.casefold()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        texts = [f"passage: {t}" for t in texts] if self._e5 else texts
        return [v.tolist() for v in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        text = f"query: {text}" if self._e5 else text
        return next(iter(self._model.embed([text]))).tolist()
