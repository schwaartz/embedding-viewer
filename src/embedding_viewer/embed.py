"""Thin wrapper around sentence-transformers with model presets.

The default is Fishstick, our fine-tuned persona model (``fishstick-en`` / ``fishstick-nl``).
Any other sentence-transformers directory or HF id works too. Prefixes are stored in the
sea's manifest so the server embeds queries exactly like the build embedded personas.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass

import numpy as np

FISHSTICK_ID = "EdwardHuy/persona-embeddings"
# The `query` prompt Fishstick was trained with (query -> full profile). Profiles get no prompt.
FISHSTICK_QUERY = (
    "Instruct: Given a short description of a person, retrieve the full profile of that person\nQuery:"
)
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
    subfolder: str = ""  # Model inside a folder of the HF repo (Fishstick: "en" or "nl").
    label: str = ""  # Display name in the viewer.

    @property
    def display(self) -> str:
        return self.label or self.name.rstrip("/").split("/")[-1]

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS: dict[str, ModelSpec] = {
    # Fishstick: Qwen3-Embedding-0.6B fine-tuned with LoRA on persona queries, one model per
    # language. Profiles of up to 2304 tokens were used in evaluation; 1536 keeps CPU builds
    # bearable and covers a whole English profile (~1.2-1.4k tokens; Dutch ones are longer).
    "fishstick-en": ModelSpec(FISHSTICK_ID, FISHSTICK_QUERY, "", 1536, "en", "Fishstick (en)"),
    "fishstick-nl": ModelSpec(FISHSTICK_ID, FISHSTICK_QUERY, "", 1536, "nl", "Fishstick (nl)"),
    # Small, multilingual (nl/en/fr/de), fast on CPU. The default placeholder.
    "e5-small": ModelSpec("intfloat/multilingual-e5-small", "query: ", "passage: ", label="E5-small"),
    "e5-base": ModelSpec("intfloat/multilingual-e5-base", "query: ", "passage: ", label="E5-base"),
    # One of the baselines in the ANLP project. Heavier: prefer a GPU or few personas.
    "qwen3-0.6b": ModelSpec("Qwen/Qwen3-Embedding-0.6B", QWEN_INSTRUCT, "", 1024, label="Qwen3-Embedding (untuned)"),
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


def model_path(spec: ModelSpec) -> str:
    """A path or id SentenceTransformer can load. sentence-transformers cannot load a model
    from a subfolder of a hub repo, so download only that folder and point at it."""
    if not spec.subfolder:
        return spec.name
    if os.path.isdir(spec.name):
        return os.path.join(spec.name, spec.subfolder)
    from huggingface_hub import snapshot_download

    root = snapshot_download(spec.name, allow_patterns=[f"{spec.subfolder}/*"])
    return os.path.join(root, spec.subfolder)


class Embedder:
    def __init__(self, spec: ModelSpec, device: str = "cpu", threads: int | None = None):
        import torch
        from sentence_transformers import SentenceTransformer

        # Be a polite neighbour: other experiments share this machine.
        torch.set_num_threads(threads or max(1, (os.cpu_count() or 2) // 2))
        self.spec = spec
        # bf16 weights (Fishstick, Qwen) are ~3x slower than float32 on most CPUs.
        kwargs = {"model_kwargs": {"dtype": torch.float32}} if device == "cpu" else {}
        self.model = SentenceTransformer(model_path(spec), device=device, **kwargs)
        self.model.max_seq_length = spec.max_seq_length

    @property
    def dim(self) -> int:
        return self.model.get_embedding_dimension()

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
