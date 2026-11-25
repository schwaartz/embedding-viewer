"""Partner matching: embedding similarity, tempered by age gap and distance.

    score = z(cos) - age_weight * (age_gap / AGE_SCALE)**2 - distance_weight * (km / KM_SCALE)

``z(cos)`` standardises cosine similarity over random pairs of the sea, because raw
cosines of a base model are all bunched together (e5: 0.85 to 0.95). With weight 1, an
age gap of 5 years costs as much as one standard deviation of similarity, and so does
30 km. The age penalty is quadratic (a 15-year gap costs 9), the distance penalty linear.
``compat`` is just ``sigmoid(score)``, shown as a percentage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geo import coordinates, distance_km

AGE_SCALE = 5.0
KM_SCALE = 30.0
UNKNOWN_KM = 60.0  # assumed distance when a municipality cannot be located
TAKEN = {"Partnered"}
TAKEN_HOUSEHOLDS = {"Partnered couple", "Cohabiting partner"}


@dataclass
class Preferences:
    age_weight: float = 1.0
    distance_weight: float = 1.0
    looking_for: str = "opposite"  # opposite | same | any
    singles_only: bool = True


def is_single(fish: dict) -> bool:
    return fish.get("marital_status") not in TAKEN and fish.get("household_type") not in TAKEN_HOUSEHOLDS


class Matchmaker:
    def __init__(self, vectors: np.ndarray, fish: list[dict], seed: int = 0):
        self.vectors = vectors
        self.fish = fish
        self.ages = np.array([f.get("age") or 0 for f in fish], dtype=np.float32)
        self.sex = np.array([f.get("sex") or "" for f in fish])
        self.single = np.array([is_single(f) for f in fish])
        self.coords = coordinates([f.get("municipality") for f in fish])
        rng = np.random.default_rng(seed)
        n = len(vectors)
        i, j = rng.integers(0, n, 20000), rng.integers(0, n, 20000)
        keep = i != j
        sims = np.einsum("ij,ij->i", vectors[i[keep]], vectors[j[keep]])
        self.mu, self.sd = float(sims.mean()), float(sims.std() + 1e-9)

    # ---- the score ------------------------------------------------------
    def components(self, a: np.ndarray, b: np.ndarray) -> dict[str, np.ndarray]:
        """Score parts for every pair in index arrays a (rows) x b (columns)."""
        sim = self.vectors[a] @ self.vectors[b].T
        gap = np.abs(self.ages[a][:, None] - self.ages[b][None, :])
        km = distance_km(self.coords[a][:, None, :], self.coords[b][None, :, :])
        km = np.where(np.isnan(km), UNKNOWN_KM, km)
        return {"sim": sim, "z": (sim - self.mu) / self.sd, "age_gap": gap, "km": km}

    @staticmethod
    def score(parts: dict[str, np.ndarray], prefs: Preferences) -> np.ndarray:
        return (parts["z"] - prefs.age_weight * (parts["age_gap"] / AGE_SCALE) ** 2
                - prefs.distance_weight * parts["km"] / KM_SCALE)

    def candidates(self, person: int | None, prefs: Preferences, sex: str | None = None) -> np.ndarray:
        mask = np.ones(len(self.fish), dtype=bool)
        if prefs.singles_only:
            mask &= self.single
        if sex is not None:
            mask &= self.sex == sex
        elif person is not None and prefs.looking_for != "any":
            own = self.sex[person]
            mask &= (self.sex == own) if prefs.looking_for == "same" else (self.sex != own)
        if person is not None:
            mask[person] = False
        return np.flatnonzero(mask)

    @staticmethod
    def describe(parts: dict[str, np.ndarray], score: np.ndarray, r: int, c: int) -> dict:
        s = float(score[r, c])
        return {
            "score": round(s, 3), "compat": round(100 / (1 + np.exp(-s)), 1),
            "sim": round(float(parts["sim"][r, c]), 4), "age_gap": int(parts["age_gap"][r, c]),
            "km": round(float(parts["km"][r, c]), 1),
        }

    # ---- queries ----------------------------------------------------------
    def partners(self, person: int, prefs: Preferences, k: int = 12) -> list[dict]:
        pool = self.candidates(person, prefs)
        if not len(pool):
            return []
        parts = self.components(np.array([person]), pool)
        score = self.score(parts, prefs)
        order = np.argsort(-score[0])[:k]
        return [{"id": int(pool[c]), **self.describe(parts, score, 0, c)} for c in order]

    def pair_everyone(self, prefs: Preferences) -> dict:
        """Optimal one-to-one matching of men and women (Hungarian algorithm),
        maximising the summed score. The smaller side is fully matched."""
        from scipy.optimize import linear_sum_assignment

        men = self.candidates(None, prefs, sex="Male")
        women = self.candidates(None, prefs, sex="Female")
        if not len(men) or not len(women):
            return {"couples": [], "stats": {}}
        parts = self.components(men, women)
        score = self.score(parts, prefs)
        rows, cols = linear_sum_assignment(-score)
        couples = [{"a": int(men[r]), "b": int(women[c]), **self.describe(parts, score, r, c)}
                   for r, c in zip(rows, cols)]
        couples.sort(key=lambda x: -x["score"])

        rng = np.random.default_rng(0)
        rand_c = rng.permutation(len(women))[: len(rows)]
        rand_r = rng.permutation(len(men))[: len(rand_c)]

        def summary(r, c):
            return {"age_gap": round(float(parts["age_gap"][r, c].mean()), 1),
                    "km": round(float(parts["km"][r, c].mean()), 1),
                    "sim": round(float(parts["sim"][r, c].mean()), 4)}

        return {
            "couples": couples,
            "stats": {"men": int(len(men)), "women": int(len(women)), "couples": len(couples),
                      "matched": summary(rows, cols), "random": summary(rand_r, rand_c)},
        }
