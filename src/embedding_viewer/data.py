"""Load and sample Nemotron-Personas-Belgium records from a local parquet file."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

DATASET_ID = "nvidia/Nemotron-Personas-Belgium"
SPLITS = ("en_BE", "nl_BE", "fr_BE", "de_BE")

# The sibling ANLP project already caches the dataset; reuse it instead of downloading again.
# Only exists in a checkout next to anlp-project; elsewhere (an installed package, a Space)
# the path simply matches nothing.
_PARENTS = Path(__file__).resolve().parents
ANLP_CACHE = (
    _PARENTS[min(3, len(_PARENTS) - 1)]
    / "anlp-project/data/huggingface/hub/datasets--nvidia--Nemotron-Personas-Belgium"
)

NARRATIVE_FIELDS = (
    "persona", "professional_persona", "sports_persona", "arts_persona", "travel_persona",
    "culinary_persona", "cultural_background", "skills_and_expertise",
    "hobbies_and_interests", "career_goals_and_ambitions",
)
META_FIELDS = (
    "sex", "age", "marital_status", "household_type", "education_level",
    "occupation", "industry", "municipality", "region",
)
LIST_FIELDS = ("skills_and_expertise_list", "hobbies_and_interests_list")


def find_parquet(split: str = "en_BE", explicit: str | os.PathLike | None = None) -> Path:
    """Locate the parquet for a language split: explicit path, the ANLP cache, or the HF hub."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; choose one of {SPLITS}")
    if explicit:
        path = Path(explicit)
        if not path.exists():
            raise FileNotFoundError(path)
        return path
    env = os.environ.get("SEA_PERSONAS_PARQUET")
    if env:
        return Path(env)
    cached = sorted(ANLP_CACHE.glob(f"snapshots/*/data/{split}.parquet"))
    if cached:
        return cached[-1]
    from huggingface_hub import hf_hub_download

    print(f"No local cache found; downloading {split} from {DATASET_ID} (~1 GB)...")
    return Path(hf_hub_download(DATASET_ID, f"data/{split}.parquet", repo_type="dataset"))


def sample_personas(parquet: Path, n: int, seed: int = 0) -> list[dict]:
    """Uniformly sample ``n`` rows without loading the whole file into memory."""
    file = pq.ParquetFile(parquet)
    total = file.metadata.num_rows
    n = min(n, total)
    rng = np.random.default_rng(seed)
    wanted = np.sort(rng.choice(total, size=n, replace=False))

    records: list[dict] = []
    offset = 0
    for group in range(file.metadata.num_row_groups):
        size = file.metadata.row_group(group).num_rows
        lo, hi = np.searchsorted(wanted, [offset, offset + size])
        if hi > lo:
            table = file.read_row_group(group).take(wanted[lo:hi] - offset)
            for row, index in zip(table.to_pylist(), wanted[lo:hi]):
                row["row"] = int(index)
                records.append(row)
        offset += size
    return records


def persona_name(record: dict) -> str:
    """Best-effort name from the one-line ``persona`` summary ("Ilse Sebrechts is a ...")."""
    summary = (record.get("persona") or "").strip()
    match = re.match(r"^([A-ZÀ-ÖØ-Þ][\w'’\-]+(?:\s+(?:[A-Za-zÀ-ÿ'’\-]+)){0,4}?)(?:\s+(?:is|was|are|has|works|lives)\b|,)", summary)
    if match and len(match.group(1).split()) <= 5:
        return match.group(1)
    return summary.split()[0] if summary else "Anonymous"


def parse_list(value) -> list[str]:
    if isinstance(value, list):
        return [str(v) for v in value]
    try:
        parsed = json.loads(value or "[]")
        return [str(v) for v in parsed] if isinstance(parsed, list) else []
    except (TypeError, json.JSONDecodeError):
        return []


def document(record: dict) -> str:
    """The text that gets embedded. Mirrors ``merge_fields`` in the ANLP project
    (labelled ``[field] value`` lines for every field except the uuid), so the
    fine-tuned model sees the same format it was trained on."""
    skip = {"uuid", "row"}
    return "\n".join(f"[{k}] {v}" for k, v in record.items() if k not in skip and v not in (None, ""))
