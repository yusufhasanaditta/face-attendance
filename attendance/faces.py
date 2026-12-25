"""Face detection (YuNet) and face embeddings (SFace) with OpenCV."""

from pathlib import Path

import cv2
import numpy as np

MODELS = Path(__file__).parent.parent / "models"
DETECTOR = MODELS / "face_detection_yunet_2023mar.onnx"
RECOGNIZER = MODELS / "face_recognition_sface_2021dec.onnx"
DETECTION_CONFIDENCE = 0.7
MAX_IMAGE_SIDE = 1280


class FaceError(ValueError):
    """The picture cannot be used; the message is safe to show to the user."""


def read_image(path: Path) -> np.ndarray:
    try:
        # imdecode instead of imread: imread fails on Bangla file names on Windows.
        raw = np.fromfile(path, dtype=np.uint8)
    except OSError as error:
        raise FaceError(f"Cannot open {path}: {error.strerror}") from error
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
    if image is None:
        raise FaceError(f"{path} is not a readable image")
    return image


def _shrink(image: np.ndarray) -> np.ndarray:
    scale = MAX_IMAGE_SIDE / max(image.shape[:2])
    return cv2.resize(image, None, fx=scale, fy=scale) if scale < 1 else image


class FaceEngine:
    def __init__(self) -> None:
        for model in (DETECTOR, RECOGNIZER):
            if not model.exists():
                raise FaceError(f"Missing {model.name}. Run: python download_models.py")
        self._detector = cv2.FaceDetectorYN.create(
            str(DETECTOR), "", (320, 320), DETECTION_CONFIDENCE
        )
        self._recognizer = cv2.FaceRecognizerSF.create(str(RECOGNIZER), "")

    def embed(self, image: np.ndarray) -> np.ndarray:
        """Return a unit-length embedding. The picture must hold exactly one face."""
        image = _shrink(image)
        self._detector.setInputSize((image.shape[1], image.shape[0]))
        faces = self._detector.detect(image)[1]
        count = 0 if faces is None else len(faces)
        if count != 1:
            raise FaceError(f"Need exactly one face, found {count}")
        aligned = self._recognizer.alignCrop(image, faces[0])
        vector = self._recognizer.feature(aligned).flatten().astype(np.float32)
        return vector / np.linalg.norm(vector)
