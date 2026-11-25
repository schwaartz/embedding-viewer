"""Build a "sea": sample personas, embed them, lay them out in 3D and find schools (clusters)."""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .data import META_FIELDS, document, find_parquet, persona_name, sample_personas
from .embed import Embedder, ModelSpec

NN_SPACING = 2.4  # world units between a fish and its nearest neighbour (median); fish are ~1.5 long


def layout_3d(vectors: np.ndarray, method: str = "umap", seed: int = 0) -> np.ndarray:
    """Project unit vectors to 3D, centre them and scale so that fish get some room to swim."""
    if method == "umap":
        import umap

        reducer = umap.UMAP(n_components=3, n_neighbors=20, min_dist=0.5, spread=1.5,
                            metric="cosine", random_state=seed, n_jobs=1,
                            compatibility_layout=True)
        coords = reducer.fit_transform(vectors)
    elif method == "pca":
        from sklearn.decomposition import PCA

        coords = PCA(n_components=3, random_state=seed).fit_transform(vectors)
    else:
        raise ValueError(f"Unknown layout {method!r}")
    from sklearn.neighbors import NearestNeighbors

    coords = coords - coords.mean(axis=0)
    dist, _ = NearestNeighbors(n_neighbors=2).fit(coords).kneighbors(coords)
    return (coords * NN_SPACING / max(np.median(dist[:, 1]), 1e-9)).astype(np.float32)


DUTCH_STOP = """de het een en van in op te met voor zijn haar hun die dat als aan bij ook niet maar
om door naar dan zo er uit over tot wat werd wordt is zij hij ze je we waar hoe veel meer""".split()
GENERIC = """man woman men women male female passionate interested interest finding finds find weekly
follow follows following standard enjoy enjoys enjoying like likes love loves often regularly prefer
prefers local time life people work works working way years year also just really day days week
known deep deeply strong sense small large good great new old young focus focused particularly
especially rather instead tends tend keeps keep makes make sees see feels feel values value""".split()
LABEL_FIELDS = ("professional_persona", "sports_persona", "arts_persona", "hobbies_and_interests",
                "skills_and_expertise_list", "hobbies_and_interests_list")
TRAIT_FIELDS = ("region", "sex", "education_level", "occupation", "industry", "marital_status", "household_type")


def label_schools(records: list[dict], labels: np.ndarray, k: int) -> list[dict]:
    """Describe each cluster by over-represented words (c-TF-IDF style) and demographic traits."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

    texts = [" ".join(str(r.get(f) or "") for f in LABEL_FIELDS) for r in records]
    # Names occur in every narrative; drop the person's own name tokens from their text.
    texts = [re.sub("|".join(map(re.escape, persona_name(r).split())) or "^$", " ", t)
             for t, r in zip(texts, records)]
    vectorizer = CountVectorizer(binary=True, ngram_range=(1, 2), min_df=max(5, len(records) // 300),
                                 stop_words=list(ENGLISH_STOP_WORDS) + DUTCH_STOP + GENERIC,
                                 token_pattern=r"(?u)\b[^\W\d_][\w\-]{2,}\b")
    X = vectorizer.fit_transform(texts).tocsc()
    vocab = vectorizer.get_feature_names_out()
    overall = np.asarray(X.mean(axis=0)).ravel()

    schools = []
    for c in range(k):
        members = labels == c
        size = int(members.sum())
        rate = np.asarray(X[np.flatnonzero(members)].mean(axis=0)).ravel()
        score = rate * np.log((rate + 1e-9) / (overall + 1e-9))
        score[(rate < 0.12) | (rate < 1.6 * overall)] = 0
        top: list[str] = []
        for j in np.argsort(-score)[:40]:
            term = vocab[j]
            if score[j] <= 0 or any(term in t or t in term for t in top):
                continue
            top.append(term)
            if len(top) == 4:
                break

        group = [r for r, m in zip(records, members) if m]
        traits = []
        for field in TRAIT_FIELDS:
            all_counts = Counter(r.get(field) for r in records)
            for value, count in Counter(r.get(field) for r in group).most_common(2):
                share = count / size
                lift = share / (all_counts[value] / len(records))
                label = f"{share:.0%} {value}"
                if share >= 0.3 and lift >= 1.4 and all(label != t for _, t in traits):
                    traits.append((lift, label))
        ages = [r["age"] for r in group]
        schools.append({
            "id": c, "size": size, "keywords": top,
            "name": " · ".join(top[:3]) or f"school {c}",
            "traits": [t for _, t in sorted(traits, reverse=True)[:3]],
            "median_age": float(np.median(ages)) if ages else None,
        })
    return schools


def find_schools(vectors: np.ndarray, records: list[dict], k: int, seed: int = 0):
    from sklearn.cluster import KMeans

    labels = KMeans(n_clusters=k, n_init=4, random_state=seed).fit_predict(vectors)
    return labels, label_schools(records, labels, k)


def arrange_sea(sea_dir: Path, layout: str = "umap", k: int = 14, seed: int = 0) -> None:
    """(Re)compute the 3D layout and the schools of a sea from its saved embeddings.
    ``layout="keep"`` only recomputes the schools."""
    vectors = np.load(sea_dir / "embeddings.npy").astype(np.float32)
    with open(sea_dir / "personas.jsonl", encoding="utf-8") as fh:
        records = [json.loads(line) for line in fh]
    manifest = json.loads((sea_dir / "manifest.json").read_text())
    if layout == "keep":
        old = json.loads((sea_dir / "fish.json").read_text())
        coords = np.array([f["p"] for f in old], dtype=np.float32)
        layout = manifest.get("layout", "umap")
    else:
        print(f"Laying out {len(records)} fish in 3D with {layout} ...")
        coords = layout_3d(vectors, layout, seed)
    labels, info = find_schools(vectors, records, k, seed)

    fish = [{
        "id": i, "uuid": r["uuid"], "name": persona_name(r), "p": [round(float(v), 3) for v in xyz],
        "school": int(label), "tagline": r.get("persona", ""), **{f: r.get(f) for f in META_FIELDS},
    } for i, (r, xyz, label) in enumerate(zip(records, coords, labels))]
    (sea_dir / "fish.json").write_text(json.dumps(fish, ensure_ascii=False), encoding="utf-8")
    manifest.update(layout=layout, schools=info,
                    radius=round(float(np.percentile(np.linalg.norm(coords, axis=1), 95)), 2))
    (sea_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    for s in info:
        print(f"{s['size']:5d}  {s['name']:45s}  {', '.join(s['traits'])}")


def build_sea(out_dir: Path, spec: ModelSpec, *, split: str = "en_BE", n: int = 3000,
              seed: int = 0, parquet: str | None = None, layout: str = "umap",
              schools: int = 14, device: str = "cpu", threads: int | None = None,
              batch_size: int = 16) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    source = find_parquet(split, parquet)
    print(f"Sampling {n} personas from {source.name} ...")
    records = sample_personas(source, n, seed)

    print(f"Embedding with {spec.name} on {device} ...")
    started = time.time()
    embedder = Embedder(spec, device=device, threads=threads)
    vectors = embedder.passages([document(r) for r in records], batch_size=batch_size)
    embed_seconds = time.time() - started

    np.save(out_dir / "embeddings.npy", vectors.astype(np.float16))
    with open(out_dir / "personas.jsonl", "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    manifest = {
        "model": spec.to_dict(), "split": split, "count": len(records), "seed": seed,
        "dim": int(vectors.shape[1]), "embed_seconds": round(embed_seconds, 1),
        "source": str(source.name), "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    arrange_sea(out_dir, layout, schools, seed)
    print(f"Sea written to {out_dir} ({len(records)} fish, {embed_seconds:.0f}s embedding).")
    return out_dir
