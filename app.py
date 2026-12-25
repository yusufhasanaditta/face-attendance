"""Face attendance from the command line. Run `python app.py -h` for help."""

import argparse
import csv
import sys
import unicodedata
from datetime import date, datetime
from pathlib import Path

import cv2

from attendance.faces import FaceEngine, FaceError, read_image
from attendance.matching import MATCH_THRESHOLD, SAME_PERSON_THRESHOLD, identify, make_template
from attendance.store import Store

ROOT = Path(__file__).parent
DEFAULT_KEEP_DAYS = 180
CAMERA_FRAMES_NEEDED = 3  # the same person in this many frames in a row
CAMERA_MAX_FRAMES = 300


def clean_name(name: str) -> str:
    name = " ".join(unicodedata.normalize("NFC", name).split())
    # Leading = + - @ would run as a formula when the CSV is opened in Excel.
    if not name or name[0] in "=+-@":
        raise argparse.ArgumentTypeError("name is empty or starts with = + - @")
    return name


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def enroll(store: Store, engine: FaceEngine, args: argparse.Namespace) -> str:
    if not args.consent:
        raise FaceError("Ask the person first, then add --consent")
    people = store.templates()
    if args.name in people:
        raise FaceError(f"{args.name} is already enrolled; delete first to replace")
    vectors = [engine.embed(read_image(path)) for path in args.images]
    if any(float(vectors[0] @ other) < SAME_PERSON_THRESHOLD for other in vectors[1:]):
        raise FaceError("The photos do not look like the same person")
    template = make_template(vectors)
    twins = [name for name, known in people.items() if float(known @ template) >= MATCH_THRESHOLD]
    if twins:
        raise FaceError(f"This face is already enrolled as {twins[0]}")
    store.add(args.name, template, datetime.now(), args.keep_days)
    return f"Enrolled {args.name} from {len(vectors)} photo(s). No photo was saved."


def record(store: Store, name: str | None, score: float) -> str:
    if name is None:
        return f"Unknown face (best score {score:.2f}). Nothing recorded."
    is_new = store.mark(name, datetime.now())
    return f"{name}: {'present' if is_new else 'already marked today'} (score {score:.2f})"


def mark(store: Store, engine: FaceEngine, args: argparse.Namespace) -> str:
    match = identify(engine.embed(read_image(args.image)), store.templates())
    return record(store, match.name, match.score)


def camera(store: Store, engine: FaceEngine, args: argparse.Namespace) -> str:
    people = store.templates()
    capture = cv2.VideoCapture(args.index)
    if not capture.isOpened():
        raise FaceError("Cannot open the camera")
    streak, last_name = 0, None
    try:
        for _ in range(CAMERA_MAX_FRAMES):
            is_read, frame = capture.read()
            if not is_read:
                raise FaceError("The camera stopped sending pictures")
            try:
                match = identify(engine.embed(frame), people)
            except FaceError:  # no face or several faces in this frame
                streak, last_name = 0, None
                continue
            is_same = match.name is not None and match.name == last_name
            streak = streak + 1 if is_same else int(match.name is not None)
            last_name = match.name
            if streak >= CAMERA_FRAMES_NEEDED:
                return record(store, match.name, match.score)
    finally:
        capture.release()
    return "Nobody recognised. Nothing recorded."


def report(store: Store, args: argparse.Namespace) -> str:
    present = dict(store.attendance(args.day))
    rows = [
        (name, "present" if name in present else "absent", present.get(name, ""))
        for name, consent_at, _ in store.people()
        if consent_at[:10] <= args.day.isoformat()  # not yet enrolled is not "absent"
    ]
    if args.csv:
        # utf-8-sig lets Excel show Bangla names correctly.
        with args.csv.open("w", newline="", encoding="utf-8-sig") as file:
            csv.writer(file).writerows([("name", "status", "time"), *rows])
        return f"Saved {args.csv}"
    lines = [f"{name:<24} {status:<8} {time}" for name, status, time in rows]
    return "\n".join([f"Attendance for {args.day}", *lines])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Privacy-first face attendance")
    parser.add_argument("--db", type=Path, default=ROOT / "attendance.db")
    commands = parser.add_subparsers(dest="command", required=True)

    add = commands.add_parser("enroll", help="add a person from 1 or more photos")
    add.add_argument("name", type=clean_name)
    add.add_argument("images", type=Path, nargs="+")
    add.add_argument("--consent", action="store_true", help="the person agreed")
    add.add_argument("--keep-days", type=positive_int, default=DEFAULT_KEEP_DAYS)

    one = commands.add_parser("mark", help="mark attendance from a photo")
    one.add_argument("image", type=Path)
    live = commands.add_parser("camera", help="mark attendance from the webcam")
    live.add_argument("--index", type=int, default=0)

    show = commands.add_parser("report", help="who was present")
    show.add_argument("--day", type=date.fromisoformat, default=date.today())
    show.add_argument("--csv", type=Path)
    commands.add_parser("people", help="list enrolled people and expiry dates")
    remove = commands.add_parser("delete", help="erase a person completely")
    remove.add_argument("name", type=clean_name)
    return parser


def run(args: argparse.Namespace) -> str:
    store = Store(args.db)
    store.purge_expired(date.today())
    if args.command in ("enroll", "mark", "camera"):
        action = {"enroll": enroll, "mark": mark, "camera": camera}[args.command]
        return action(store, FaceEngine(), args)
    if args.command == "report":
        return report(store, args)
    if args.command == "people":
        rows = [f"{name:<24} consent {at}  expires {end}" for name, at, end in store.people()]
        return "\n".join(rows) or "Nobody is enrolled."
    if not store.delete(args.name):
        raise FaceError(f"{args.name} is not enrolled")
    return f"Erased {args.name}: face data and attendance history."


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    try:
        print(run(build_parser().parse_args()))
    except FaceError as error:
        sys.exit(f"Error: {error}")


if __name__ == "__main__":
    main()
