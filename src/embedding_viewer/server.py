"""FastAPI backend: serves the sea(s) and answers embedding queries."""

from __future__ import annotations

import json
import threading
from functools import cached_property
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .data import LIST_FIELDS, NARRATIVE_FIELDS, parse_list
from .embed import Embedder, ModelSpec
from .matchmaking import Matchmaker, Preferences

STATIC = Path(__file__).parent / "static"


class Sea:
    """One built sea on disk: embeddings, fish layout and the full persona records."""

    def __init__(self, path: Path, device: str = "cpu"):
        self.path = path
        self.name = path.name
        self.device = device
        self.manifest = json.loads((path / "manifest.json").read_text())
        self.fish = json.loads((path / "fish.json").read_text())
        self.vectors = np.load(path / "embeddings.npy").astype(np.float32)
        self.coords = np.array([f["p"] for f in self.fish], dtype=np.float32)
        self._lock = threading.Lock()
        self._embedder: Embedder | None = None

    @cached_property
    def records(self) -> list[dict]:
        with open(self.path / "personas.jsonl", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh]

    @property
    def embedder(self) -> Embedder:
        with self._lock:
            if self._embedder is None:
                self._embedder = Embedder(ModelSpec(**self.manifest["model"]), device=self.device)
            return self._embedder

    def embed_query(self, text: str) -> np.ndarray:
        return self.embedder.queries([text])[0]

    # ---- geometry helpers -------------------------------------------------
    def nearest(self, vector: np.ndarray, k: int, exclude: set[int] = frozenset()) -> list[dict]:
        scores = self.vectors @ vector
        order = np.argsort(-scores)
        hits = [int(i) for i in order[: k + len(exclude)] if int(i) not in exclude][:k]
        return [{"id": i, "score": round(float(scores[i]), 4)} for i in hits]

    def place(self, hits: list[dict], temperature: float = 0.02) -> list[float]:
        """Where a query 'lives' in the 3D sea: a softmax-weighted mean of its best matches."""
        if not hits:
            return [0.0, 0.0, 0.0]
        scores = np.array([h["score"] for h in hits])
        weights = np.exp((scores - scores.max()) / temperature)
        weights /= weights.sum()
        point = (self.coords[[h["id"] for h in hits]] * weights[:, None]).sum(axis=0)
        return [round(float(v), 3) for v in point]

    def answer(self, vector: np.ndarray, k: int, exclude: set[int] = frozenset()) -> dict:
        hits = self.nearest(vector / (np.linalg.norm(vector) + 1e-9), k, exclude)
        return {"hits": hits, "position": self.place(hits)}

    @cached_property
    def matchmaker(self) -> Matchmaker:
        return Matchmaker(self.vectors, self.fish)

    @cached_property
    def curiosities(self) -> dict:
        """Loneliest fish (far from everyone) and closest twins, computed in chunks."""
        n, k = len(self.vectors), 10
        density = np.empty(n, dtype=np.float32)
        best_partner = np.empty(n, dtype=np.int64)
        best_score = np.empty(n, dtype=np.float32)
        for start in range(0, n, 1024):
            block = self.vectors[start:start + 1024] @ self.vectors.T
            rows = np.arange(block.shape[0])
            block[rows, rows + start] = -1.0
            top = np.partition(block, -k, axis=1)[:, -k:]
            density[start:start + 1024] = top.mean(axis=1)
            best_partner[start:start + 1024] = block.argmax(axis=1)
            best_score[start:start + 1024] = block.max(axis=1)
        lonely = np.argsort(density)[:12]
        twins, seen = [], set()
        for i in np.argsort(-best_score):
            pair = tuple(sorted((int(i), int(best_partner[i]))))
            if pair not in seen:
                seen.add(pair)
                twins.append({"a": pair[0], "b": pair[1], "score": round(float(best_score[i]), 4)})
            if len(twins) == 12:
                break
        return {
            "lonely": [{"id": int(i), "score": round(float(density[i]), 4)} for i in lonely],
            "twins": twins,
        }


class SearchRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    k: int = Field(12, ge=1, le=100)


class NudgeRequest(BaseModel):
    id: int
    text: str = Field(min_length=1, max_length=2000)
    weight: float = Field(0.6, ge=0.0, le=3.0)
    k: int = Field(12, ge=1, le=100)


class BlendRequest(BaseModel):
    a: int
    b: int
    mix: float = Field(0.5, ge=0.0, le=1.0)
    k: int = Field(12, ge=1, le=100)


class MatchPreferences(BaseModel):
    age_weight: float = Field(1.0, ge=0.0, le=5.0)
    distance_weight: float = Field(1.0, ge=0.0, le=5.0)
    looking_for: str = Field("opposite", pattern="^(opposite|same|any)$")
    singles_only: bool = True

    def prefs(self) -> Preferences:
        return Preferences(self.age_weight, self.distance_weight, self.looking_for, self.singles_only)


class PartnerRequest(MatchPreferences):
    id: int
    k: int = Field(12, ge=1, le=100)


class CurrentRequest(BaseModel):
    positive: str = Field(min_length=1, max_length=500)
    negative: str | None = Field(None, max_length=500)


def create_app(seas_dir: Path, device: str = "cpu") -> FastAPI:
    seas_dir = Path(seas_dir)
    loaded: dict[str, Sea] = {}

    def available() -> list[str]:
        return sorted(p.name for p in seas_dir.iterdir() if (p / "manifest.json").exists()) \
            if seas_dir.exists() else []

    def get(name: str) -> Sea:
        if name not in available():
            raise HTTPException(404, f"No sea named {name!r}. Build one with `uv run sea build`.")
        if name not in loaded:
            sea = loaded[name] = Sea(seas_dir / name, device)
            # Warm up the model in the background so the first query is not slow.
            threading.Thread(target=lambda: sea.embedder, daemon=True).start()
        return loaded[name]

    def check(sea: Sea, *ids: int) -> None:
        for i in ids:
            if not 0 <= i < len(sea.fish):
                raise HTTPException(404, f"No fish {i}")

    app = FastAPI(title="Fishstick · Persona Sea")

    @app.get("/api/seas")
    def seas():
        out = []
        for name in available():
            manifest = json.loads((seas_dir / name / "manifest.json").read_text())
            spec = ModelSpec(**manifest["model"])
            out.append({"name": name, "model": spec.name, "label": spec.display,
                        "count": manifest["count"], "split": manifest["split"]})
        return out

    @app.get("/api/sea/{name}")
    def sea(name: str):
        s = get(name)
        return {"name": s.name, "manifest": s.manifest, "fish": s.fish}

    @app.get("/api/sea/{name}/persona/{i}")
    def persona(name: str, i: int, k: int = 8):
        s = get(name)
        check(s, i)
        record = s.records[i]
        return {
            "id": i,
            "narratives": {f: record.get(f) for f in NARRATIVE_FIELDS if record.get(f)},
            "lists": {f: parse_list(record.get(f)) for f in LIST_FIELDS},
            "neighbors": s.nearest(s.vectors[i], k, {i}),
        }

    @app.post("/api/sea/{name}/search")
    def search(name: str, req: SearchRequest):
        s = get(name)
        return s.answer(s.embed_query(req.text), req.k)

    @app.post("/api/sea/{name}/nudge")
    def nudge(name: str, req: NudgeRequest):
        """'Like this fish, but ...': persona vector plus a weighted text direction."""
        s = get(name)
        check(s, req.id)
        vector = s.vectors[req.id] + req.weight * s.embed_query(req.text)
        return s.answer(vector, req.k, {req.id})

    @app.post("/api/sea/{name}/blend")
    def blend(name: str, req: BlendRequest):
        """Who lives between two fish? Spherical-ish interpolation of their embeddings."""
        s = get(name)
        check(s, req.a, req.b)
        vector = (1 - req.mix) * s.vectors[req.a] + req.mix * s.vectors[req.b]
        return s.answer(vector, req.k, {req.a, req.b})

    @app.post("/api/sea/{name}/current")
    def current(name: str, req: CurrentRequest):
        """Colour the sea along a semantic axis: sim(positive) - sim(negative), z-scored."""
        s = get(name)
        scores = s.vectors @ s.embed_query(req.positive)
        if req.negative:
            scores = scores - s.vectors @ s.embed_query(req.negative)
        z = (scores - scores.mean()) / (scores.std() + 1e-9)
        return {"scores": np.round(np.clip(z / 2.5, -1, 1), 3).tolist()}

    @app.post("/api/sea/{name}/partners")
    def partners(name: str, req: PartnerRequest):
        """Best partners for one fish: similar, close in age, living nearby."""
        s = get(name)
        check(s, req.id)
        hits = s.matchmaker.partners(req.id, req.prefs(), req.k)
        return {"hits": hits, "position": s.place(hits[:5], temperature=0.5) if hits else None,
                "single": bool(s.matchmaker.single[req.id])}

    @app.post("/api/sea/{name}/matchmaking")
    def matchmaking(name: str, req: MatchPreferences):
        """Pair every man with a woman so that the total score is maximal."""
        return get(name).matchmaker.pair_everyone(req.prefs())

    @app.get("/api/sea/{name}/curiosities")
    def curiosities(name: str):
        return get(name).curiosities

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
