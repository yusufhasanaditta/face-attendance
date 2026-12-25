"""Decide who a face belongs to, or that it is nobody we know."""

from dataclasses import dataclass

import numpy as np

# Chosen on the 20 tuning people in evaluate.py, then checked on 20 other people.
# A wrong "present" is worse than asking someone to try again, so it is strict.
MATCH_THRESHOLD = 0.60
# OpenCV's published same-person limit for comparing two single photos.
SAME_PERSON_THRESHOLD = 0.363
MIN_MARGIN = 0.05  # the best person must clearly beat the second best


@dataclass(frozen=True)
class Match:
    name: str | None
    score: float


def make_template(vectors: list[np.ndarray]) -> np.ndarray:
    mean = np.mean(vectors, axis=0)
    return (mean / np.linalg.norm(mean)).astype(np.float32)


def identify(
    vector: np.ndarray, people: dict[str, np.ndarray], threshold: float = MATCH_THRESHOLD
) -> Match:
    if not people:
        return Match(None, 0.0)
    ranked = sorted(
        ((float(vector @ template), name) for name, template in people.items()), reverse=True
    )
    score, name = ranked[0]
    second = ranked[1][0] if len(ranked) > 1 else -1.0
    is_clear = score >= threshold and score - second >= MIN_MARGIN
    return Match(name if is_clear else None, score)
