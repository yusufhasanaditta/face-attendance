import csv
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest import mock

import numpy as np

import app
from attendance.faces import FaceEngine, FaceError, read_image
from attendance.matching import identify, make_template
from attendance.store import Store


def axis(index: int, tilt: float = 0.0) -> np.ndarray:
    """A 128-number unit vector; vectors with different indexes are unrelated."""
    vector = np.zeros(128, dtype=np.float32)
    vector[index], vector[127] = 1.0, tilt
    return vector / np.linalg.norm(vector)


class FakeEngine:
    """Returns the vector registered for each fake image."""

    def __init__(self, vectors: dict[str, np.ndarray]):
        self._vectors = vectors

    def embed(self, image: str) -> np.ndarray:
        if image not in self._vectors:
            raise FaceError("Need exactly one face, found 0")
        return self._vectors[image]


class FakeCamera:
    def __init__(self, frames: list[str]):
        self._frames = iter(frames)
        self.released = False

    def isOpened(self):
        return True

    def read(self):
        frame = next(self._frames, None)
        return frame is not None, frame

    def release(self):
        self.released = True


class MatchingTests(unittest.TestCase):
    def test_known_unknown_and_empty(self):
        people = {"Rahim": axis(0), "Karim": axis(1)}
        self.assertEqual(identify(axis(0, 0.2), people).name, "Rahim")
        self.assertIsNone(identify(axis(5), people).name)
        self.assertIsNone(identify(axis(0), {}).name)

    def test_tie_between_two_people_is_refused(self):
        between = make_template([axis(0), axis(1)])
        match = identify(between, {"Rahim": axis(0), "Karim": axis(1)})
        self.assertGreater(match.score, 0.60)
        self.assertIsNone(match.name)


class AppTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.db = self.folder / "test.db"
        self.engine = FakeEngine({
            "r1.jpg": axis(0), "r2.jpg": axis(0, 0.1), "k1.jpg": axis(1), "x.jpg": axis(9),
        })
        for target, value in (("FaceEngine", lambda: self.engine), ("read_image", str)):
            patcher = mock.patch.object(app, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_app(self, *words: str) -> str:
        return app.run(app.build_parser().parse_args(["--db", str(self.db), *words]))

    def enroll_rahim(self, *extra: str) -> str:
        return self.run_app("enroll", "রহিম", "r1.jpg", "r2.jpg", "--consent", *extra)

    def test_enroll_needs_consent(self):
        with self.assertRaisesRegex(FaceError, "consent"):
            self.run_app("enroll", "রহিম", "r1.jpg")
        self.assertEqual(self.run_app("people"), "Nobody is enrolled.")

    def test_mark_once_per_day_and_ignore_strangers(self):
        self.enroll_rahim()
        self.assertIn("present", self.run_app("mark", "r2.jpg"))
        self.assertIn("already", self.run_app("mark", "r2.jpg"))
        self.assertIn("Unknown", self.run_app("mark", "x.jpg"))

    def test_enroll_refuses_mixed_photos_and_duplicates(self):
        with self.assertRaisesRegex(FaceError, "same person"):
            self.run_app("enroll", "Karim", "r1.jpg", "k1.jpg", "--consent")
        self.enroll_rahim()
        with self.assertRaisesRegex(FaceError, "already enrolled as"):
            self.run_app("enroll", "Other", "r2.jpg", "--consent")
        with self.assertRaisesRegex(FaceError, "delete first"):
            self.enroll_rahim()

    def test_delete_leaves_no_face_data_or_name_on_disk(self):
        self.enroll_rahim()
        self.run_app("mark", "r1.jpg")
        face_bytes = Store(self.db).templates()["রহিম"].tobytes()
        self.assertIn(face_bytes, self.db.read_bytes())
        self.run_app("delete", "রহিম")
        raw = self.db.read_bytes()
        self.assertNotIn(face_bytes, raw)
        self.assertNotIn("রহিম".encode(), raw)
        self.assertEqual(Store(self.db).attendance(date.today()), [])
        with self.assertRaisesRegex(FaceError, "not enrolled"):
            self.run_app("delete", "রহিম")

    def test_expired_people_are_removed_automatically(self):
        old = datetime.now() - timedelta(days=31)
        Store(self.db).add("Old", axis(3), old, keep_days=30)
        self.enroll_rahim("--keep-days", "30")
        self.assertNotIn("Old", self.run_app("people"))
        self.assertIn("রহিম", self.run_app("people"))

    def test_report_and_csv(self):
        self.enroll_rahim()
        self.run_app("enroll", "Karim", "k1.jpg", "--consent")
        self.run_app("mark", "r1.jpg")
        self.assertRegex(self.run_app("report"), r"Karim\s+absent")
        target = self.folder / "out.csv"
        self.run_app("report", "--csv", str(target))
        with target.open(encoding="utf-8-sig", newline="") as file:
            rows = {row["name"]: row["status"] for row in csv.DictReader(file)}
        self.assertEqual(rows, {"রহিম": "present", "Karim": "absent"})

    def test_report_skips_people_enrolled_after_that_day(self):
        self.enroll_rahim()
        self.assertNotIn("রহিম", self.run_app("report", "--day", "2020-01-01"))

    def test_face_close_to_two_people_cannot_be_enrolled_again(self):
        store = Store(self.db)
        for name, index in (("A", 0), ("B", 1)):
            store.add(name, axis(index), datetime.now(), keep_days=30)
        self.engine = FakeEngine({"both.jpg": make_template([axis(0), axis(1)])})
        with self.assertRaisesRegex(FaceError, "already enrolled"):
            self.run_app("enroll", "C", "both.jpg", "--consent")

    def test_camera_needs_three_matching_frames_in_a_row(self):
        self.enroll_rahim()
        for frames, expected in (
            (["r1.jpg", "r1.jpg", "nobody", "r1.jpg", "r2.jpg", "r1.jpg"], "present"),
            (["r1.jpg", "r1.jpg", "x.jpg"] * 100, "Nobody recognised"),
        ):
            with self.subTest(expected=expected):
                camera = FakeCamera(frames)
                with mock.patch.object(app.cv2, "VideoCapture", return_value=camera):
                    self.assertIn(expected, self.run_app("camera"))
                self.assertTrue(camera.released)

    def test_bad_names_are_refused(self):
        for name in ("", "  ", "=SUM(A1)", "@x"):
            with self.subTest(name=name), mock.patch("sys.stderr"):
                with self.assertRaises(SystemExit):
                    self.run_app("delete", name)

    def test_database_has_no_photo_column(self):
        self.enroll_rahim()
        with closing(sqlite3.connect(self.db)) as db:
            columns = [row[1] for row in db.execute("PRAGMA table_info(people)")]
        self.assertEqual(columns, ["name", "embedding", "consent_at", "expires_on"])


class RealModelTests(unittest.TestCase):
    def test_unreadable_and_faceless_pictures_give_clear_errors(self):
        with tempfile.TemporaryDirectory() as folder:
            bad = Path(folder) / "ছবি.jpg"
            bad.write_text("not an image")
            for path in (bad, Path(folder) / "missing.jpg"):
                with self.assertRaises(FaceError):
                    read_image(path)
        try:
            engine = FaceEngine()
        except FaceError as error:
            self.skipTest(str(error))
        with self.assertRaisesRegex(FaceError, "found 0"):
            engine.embed(np.full((3000, 2000, 3), 128, np.uint8))


if __name__ == "__main__":
    unittest.main()
