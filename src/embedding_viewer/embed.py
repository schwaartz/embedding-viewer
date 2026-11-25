"""Thin wrapper around sentence-transformers with model presets.

Swap in the fine-tuned persona model with ``--model /path/to/model`` (any
sentence-transformers directory or HF id). Prefixes are stored in the sea's
manifest so the server embeds queries exactly like the build embedded personas.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass

import numpy as np

QWEN_INSTRUCT = (
    "Instruct: Given a short description of a person, retrieve the persona profile "
    "that matches it\nQuery: "
)


@dataclass
class ModelSpec:
    name: str
    query_prefix: str = ""
    passage_prefix: str = ""
    max_seq_length: int = 512

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS: dict[str, ModelSpec] = {
    # Small, multilingual (nl/en/fr/de), fast on CPU. The default placeholder.
    "e5-small": ModelSpec("intfloat/multilingual-e5-small", "query: ", "passage: "),
    "e5-base": ModelSpec("intfloat/multilingual-e5-base", "query: ", "passage: "),
    # One of the baselines in the ANLP project. Heavier: prefer a GPU or few personas.
    "qwen3-0.6b": ModelSpec("Qwen/Qwen3-Embedding-0.6B", QWEN_INSTRUCT, "", 1024),
}


def resolve_spec(model: str, query_prefix: str | None = None,
                 passage_prefix: str | None = None, max_seq_length: int | None = None) -> ModelSpec:
    spec = PRESETS.get(model, ModelSpec(model))
    spec = ModelSpec(**spec.to_dict())
    if query_prefix is not None:
        spec.query_prefix = query_prefix
    if passage_prefix is not None:
        spec.passage_prefix = passage_prefix
    if max_seq_length is not None:
        spec.max_seq_length = max_seq_length
    return spec


class Embedder:
    def __init__(self, spec: ModelSpec, device: str = "cpu", threads: int | None = None):
        import torch
        from sentence_transformers import SentenceTransformer

        # Be a polite neighbour: other experiments share this machine.
        torch.set_num_threads(threads or max(1, (os.cpu_count() or 2) // 2))
        self.spec = spec
        self.model = SentenceTransformer(spec.name, device=device)
        self.model.max_seq_length = spec.max_seq_length

    @property
    def dim(self) -> int:
        return self.model.get_sentence_embedding_dimension()

    def _encode(self, texts: list[str], batch_size: int, progress: bool) -> np.ndarray:
        vectors = self.model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=progress,
        )
        return vectors.astype(np.float32)

    def passages(self, texts: list[str], batch_size: int = 16, progress: bool = True) -> np.ndarray:
        return self._encode([self.spec.passage_prefix + t for t in texts], batch_size, progress)

    def queries(self, texts: list[str]) -> np.ndarray:
        return self._encode([self.spec.query_prefix + t for t in texts], 16, False)
