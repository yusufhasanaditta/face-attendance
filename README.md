# Privacy-First Face Attendance

Marks attendance from a photo or webcam, fully offline. It asks for consent, never saves a photo, and can erase a person completely.

**Live demo:** https://face-attendance-yusuf.vercel.app (runs in your browser; photos are never uploaded)

```text
$ python app.py enroll রহিম a1.png a2.png a3.png
Error: Ask the person first, then add --consent
$ python app.py enroll রহিম a1.png a2.png a3.png --consent
Enrolled রহিম from 3 photo(s). No photo was saved.
$ python app.py mark a_new.png
রহিম: present (score 0.71)
$ python app.py mark stranger.png
Unknown face (best score 0.15). Nothing recorded.
$ python app.py delete রহিম
Erased রহিম: face data and attendance history.
```

## The problem

Coaching centres and small offices in Bangladesh often use a paper register. Many face attendance demos replace it with a folder full of people's photos. This one keeps as little as it can.

## Run it

Needs Python 3.12 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python download_models.py         # once, 39 MB

python app.py enroll "রহিম" photo1.jpg photo2.jpg --consent
python app.py mark today.jpg      # or: python app.py camera
python app.py report --csv today.csv
python app.py people              # who is enrolled and when they expire
python app.py delete "রহিম"
```

## Privacy

- **Consent:** enrolment stops without `--consent`.
- **No photos:** only a 128-number face embedding is stored. An embedding is still biometric data, so protect `attendance.db`; the file is not encrypted.
- **Expiry:** face data lasts 180 days, or `--keep-days N`. Expired people are erased the next time any command runs.
- **Erasure:** `delete` removes the face data and attendance history and overwrites them in the database. It cannot reach CSV files you exported or backups you made.
- **Git:** databases and CSV files are in `.gitignore`.

## How it works

OpenCV's YuNet finds the face and SFace turns it into an embedding. A match needs a score of at least 0.60 and a clear lead over the second-best person; otherwise the answer is "Unknown". The webcam mode needs the same person in three frames in a row.

## Results

`python evaluate.py` uses the public Olivetti/AT&T dataset: 40 people with 10 photos each. The threshold was chosen on people 1-20. The result is from people 21-40, with 15 of them enrolled from 3 photos each:

| Test | Result |
|---|---|
| Enrolled people recognised correctly | 105 of 105 |
| Photos of strangers wrongly accepted | 0 of 50 |

These are clean, front-facing studio photos of a small group. Expect more errors with real classrooms, poor light or a large group. Bangladeshi faces were not tested separately.

## Limits

- **No liveness check.** A printed photo of someone can fool it, so do not use it for payroll, exams or door access.
- It handles one face per picture.
- Webcam mode is tested with simulated frames only, not yet with a real camera.
- Offer another way to sign in for anyone who does not consent.

## Web demo

`site/` is a browser version of the same matching rules, using ONNX Runtime Web. It keeps everything in memory and forgets it when the page closes. It has no reports, expiry or database, and its camera button marks from a single frame. Publish it with `vercel deploy --prod`. After changing the page text, run `python build_text.py site`.

## Tests

```bash
python -m unittest
pip install -r requirements-dev.txt && python evaluate.py
```

## Credits

[YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (MIT) and [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) (Apache-2.0) from OpenCV Zoo. Olivetti faces from AT&T Laboratories Cambridge; the dataset is not included here.

The code is under the MIT License.
