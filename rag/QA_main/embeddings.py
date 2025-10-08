import os
from typing import List, Union, Optional
import numpy as np

# Prefer sentence-transformers for production stability
_MODEL_ALIASES = {
    "bge-m3": "BAAI/bge-m3",
    "bge-large-zh": "BAAI/bge-large-zh-v1.5",
    "m3e": "moka-ai/m3e-base"
}

def _resolve_model_name(name: str) -> str:
    name = (name or "").strip().lower()
    return _MODEL_ALIASES.get(name, name or "BAAI/bge-m3")

class EmbeddingModel:
    def __init__(self, model_name: str = "bge-m3", device: Optional[str] = None, normalize: bool = True):
        self.model_name = _resolve_model_name(model_name)
        self.normalize = normalize
        self.device = device or os.getenv("EMBEDDING_DEVICE") or ("cuda" if self._has_cuda() else "cpu")
        self._model = None
        self._dim = None
        self._load()

    def _has_cuda(self) -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except Exception:
            return False

    def _load(self):
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name, device=self.device)
            # sentence-transformers exposes this API
            if hasattr(self._model, "get_sentence_embedding_dimension"):
                self._dim = self._model.get_sentence_embedding_dimension()
            maxlen = int(os.getenv("EMBEDDING_MAXLEN", "512"))
            if hasattr(self._model, "max_seq_length"):
                self._model.max_seq_length = maxlen
        except Exception as e:
            raise RuntimeError(f"Failed to load embedding model {self.model_name}: {e}")

    @property
    def dim(self) -> int:
        if self._dim is not None:
            return int(self._dim)
        # Best-effort detection
        vec = self.encode(["test"])[0]
        self._dim = int(vec.shape[-1])
        return self._dim

    def encode(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        # Ensure float32 and L2 normalized if requested
        vecs = vecs.astype(np.float32, copy=False)
        if self.normalize:
            norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
            vecs = vecs / norms
        return vecs

# 顶部
_EMB_SINGLETON = None

def get_embedding_model() -> EmbeddingModel:
    global _EMB_SINGLETON
    if _EMB_SINGLETON is None:
        name = os.getenv("EMBEDDING_MODEL") or "bge-m3"
        norm = os.getenv("EMBEDDING_NORMALIZE", "true").lower() == "true"
        dev = os.getenv("EMBEDDING_DEVICE") or None
        _EMB_SINGLETON = EmbeddingModel(model_name=name, device=dev, normalize=norm)
    return _EMB_SINGLETON