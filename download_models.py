"""Download the two open models (39 MB) and verify their checksums."""

import hashlib
import sys
import urllib.request

from attendance.faces import DETECTOR, MODELS, RECOGNIZER

BASE = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models"
FILES = (
    (DETECTOR, "face_detection_yunet",
     "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    (RECOGNIZER, "face_recognition_sface",
     "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"),
)


def main() -> None:
    MODELS.mkdir(exist_ok=True)
    for path, folder, checksum in FILES:
        if not path.exists():
            print(f"Downloading {path.name} ...")
            with urllib.request.urlopen(f"{BASE}/{folder}/{path.name}", timeout=60) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != checksum:
                sys.exit(f"Checksum mismatch for {path.name}; nothing was saved")
            path.write_bytes(data)
        elif hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            sys.exit(f"{path.name} is damaged. Delete it and run this again.")
        print(f"OK {path.name}")


if __name__ == "__main__":
    main()
