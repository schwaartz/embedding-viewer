"""Approximate locations of Belgian municipalities, for "do they live close?".

Coordinates come from Wikidata (CC0): items that are an instance of
"municipality of Belgium" (Q493522), keyed by every nl/fr/de/en label and alias.
A handful that Wikidata types differently were added by name lookup or by hand.
"""

from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np

RESOURCE = Path(__file__).parent / "resources" / "be_municipalities.json"
EARTH_KM = 6371.0


def norm(name: str) -> str:
    """'Sint-Jans-Molenbeek' -> 'sintjansmolenbeek', 'Liège' -> 'liege'."""
    ascii_name = unicodedata.normalize("NFKD", name or "").encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z]", "", ascii_name.lower())


@lru_cache(maxsize=1)
def table() -> dict[str, list[float]]:
    return json.loads(RESOURCE.read_text())


def locate(municipality: str | None) -> tuple[float, float] | None:
    hit = table().get(norm(municipality or ""))
    return (hit[0], hit[1]) if hit else None


def coordinates(municipalities: list[str | None]) -> np.ndarray:
    """(n, 2) array of lat/lon in degrees; NaN where unknown."""
    out = np.full((len(municipalities), 2), np.nan)
    for i, name in enumerate(municipalities):
        hit = locate(name)
        if hit:
            out[i] = hit
    return out


def distance_km(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Haversine distance between lat/lon arrays that broadcast against each other."""
    lat1, lon1 = np.radians(a[..., 0]), np.radians(a[..., 1])
    lat2, lon2 = np.radians(b[..., 0]), np.radians(b[..., 1])
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
