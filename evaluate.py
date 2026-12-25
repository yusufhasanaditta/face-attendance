"""Measure accuracy on the public Olivetti/AT&T faces (40 people, 10 photos each).

Usage: python evaluate.py [path/to/dataset]
People 1-20 are used to pick the threshold; people 21-40 give the reported result.
In each half, 15 people are enrolled with 3 photos and 5 stay unknown to the system.
"""

import hashlib
import io
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat

from attendance.faces import FaceEngine, FaceError
from attendance.matching import MATCH_THRESHOLD, identify, make_template

URL = "https://ndownloader.figshare.com/files/5976027"
CHECKSUM = "b612fb967f2dc77c9c62d3e1266e0c73d5fca46a4b8906c18e454d41af987794"
CACHE = Path(__file__).parent / "models" / "olivetti.mat"
PEOPLE, PHOTOS, SIZE = 40, 10, 64
ENROLLED, ENROLL_PHOTOS = 15, 3


def load_faces(path: Path) -> np.ndarray:
    is_cached = path.exists()
    if is_cached:
        data = path.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != CHECKSUM:
        sys.exit(f"The dataset has the wrong checksum ({path if is_cached else URL})")
    if not is_cached:
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
    faces = loadmat(io.BytesIO(data))["faces"].T
    return faces.reshape(PEOPLE, PHOTOS, SIZE, SIZE).transpose(0, 1, 3, 2)


def prepare(face: np.ndarray) -> np.ndarray:
    """The dataset is tightly cropped; enlarge it and add a border for the detector."""
    big = cv2.resize(face, (256, 256), interpolation=cv2.INTER_CUBIC)
    colour = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
    return cv2.copyMakeBorder(colour, 60, 60, 60, 60, cv2.BORDER_REPLICATE)


def embed_or_none(engine: FaceEngine, face: np.ndarray) -> np.ndarray | None:
    try:
        return engine.embed(prepare(face))
    except FaceError:
        return None


def score(people: list[list], threshold: float) -> dict[str, int]:
    known, unknown = people[:ENROLLED], people[ENROLLED:]
    templates = {
        str(i): make_template([v for v in photos[:ENROLL_PHOTOS] if v is not None])
        for i, photos in enumerate(known)
    }
    result = {"correct": 0, "wrong_person": 0, "missed": 0, "unknown_accepted": 0, "unknown_total": 0}
    for i, photos in enumerate(known):
        for vector in photos[ENROLL_PHOTOS:]:
            name = None if vector is None else identify(vector, templates, threshold).name
            key = "missed" if name is None else "correct" if name == str(i) else "wrong_person"
            result[key] += 1
    for vector in (v for photos in unknown for v in photos):
        result["unknown_total"] += 1
        if vector is not None and identify(vector, templates, threshold).name:
            result["unknown_accepted"] += 1
    return result


def main() -> None:
    faces = load_faces(Path(sys.argv[1]) if len(sys.argv) > 1 else CACHE)
    engine = FaceEngine()
    vectors = [[embed_or_none(engine, face) for face in photos] for photos in faces]
    failed = sum(v is None for photos in vectors for v in photos)
    print(f"No single face found in {failed}/{PEOPLE * PHOTOS} photos")
    print("Tuning people 1-20")
    for threshold in (0.30, 0.363, 0.40, 0.45, 0.50, 0.55, 0.60):
        print(f"  {threshold:.3f} {score(vectors[:20], threshold)}")
    print(f"Test people 21-40 at {MATCH_THRESHOLD}: {score(vectors[20:], MATCH_THRESHOLD)}")


if __name__ == "__main__":
    main()
