"""MediaPipe face/mouth ROI cropper.

Reads the strictly silent normalized video and produces:
  - face_crop.mp4  : 224x224 face crops (MediaPipe face crop preview)
  - mouth_roi.mp4  : 224x224 mouth-region preview clip shown in the UI
  - mouth_thumb.jpg: preview thumbnail

Gracefully falls back to a center crop if MediaPipe is missing or no face is found.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import config  # noqa: E402

FPS = 25
OUT_SIZE = 224
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# MediaPipe FaceMesh lip landmark indices
MOUTH_LANDMARKS = [
    0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91, 95, 146,
    178, 181, 185, 191, 267, 269, 270, 291, 308, 310, 311, 312, 314, 317,
    318, 321, 324, 375, 402, 405, 409, 415,
]
CHIN_LANDMARK = 152


class VideoPipe:
    """Pipe raw BGR frames into ffmpeg -> H.264 MP4 (web-playable, no audio)."""

    def __init__(self, out_path: Path, width: int, height: int, fps: int = FPS):
        self.out_path = out_path
        self.proc = subprocess.Popen(
            [
                config.FFMPEG,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{width}x{height}",
                "-r",
                str(fps),
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-threads",
                str(config.ffmpeg_threads()),
                str(out_path),
            ],
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=_NO_WINDOW,
        )

    def write(self, frame) -> None:
        self.proc.stdin.write(frame.tobytes())

    def close(self) -> None:
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=120)
        except Exception:
            self.proc.kill()


def _clamp_box(x0, y0, x1, y1, w, h):
    x0 = max(0, min(w - 1, int(round(x0))))
    y0 = max(0, min(h - 1, int(round(y0))))
    x1 = max(x0 + 1, min(w, int(round(x1))))
    y1 = max(y0 + 1, min(h, int(round(y1))))
    return x0, y0, x1, y1


def _crop_resize(frame, box, size=OUT_SIZE):
    import cv2

    x0, y0, x1, y1 = box
    crop = frame[y0:y1, x0:x1]
    if crop.size == 0:
        crop = frame
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)


def _boxes_for_landmarks(landmarks, w, h):
    xs = [lm.x * w for lm in landmarks]
    ys = [lm.y * h for lm in landmarks]
    fx0, fx1, fy0, fy1 = min(xs), max(xs), min(ys), max(ys)
    fw, fh = max(1.0, fx1 - fx0), max(1.0, fy1 - fy0)
    pad_x, pad_y = fw * 0.08, fh * 0.08
    face_box = _clamp_box(fx0 - pad_x, fy0 - pad_y, fx1 + pad_x, fy1 + pad_y, w, h)

    mxs = [landmarks[i].x * w for i in MOUTH_LANDMARKS if i < len(landmarks)]
    mys = [landmarks[i].y * h for i in MOUTH_LANDMARKS if i < len(landmarks)]
    mxs.append(landmarks[CHIN_LANDMARK].x * w)
    mys.append(landmarks[CHIN_LANDMARK].y * h)
    mx0, mx1, my0, my1 = min(mxs), max(mxs), min(mys), max(mys)
    mw = max(1.0, mx1 - mx0)
    mh = max(1.0, my1 - my0)
    rx0 = mx0 - mw * 0.55
    rx1 = mx1 + mw * 0.55
    ry0 = my0 - mh * 0.55
    ry1 = my1 + mh * 1.15
    cx, cy = (rx0 + rx1) / 2.0, (ry0 + ry1) / 2.0
    side = max(rx1 - rx0, ry1 - ry0)
    side = max(side, min(w, h) * 0.12)
    mouth_box = _clamp_box(cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2, w, h)
    return face_box, mouth_box


def _default_boxes(w, h):
    side = min(w, h) * 0.62
    cx, cy = w * 0.5, h * 0.56
    return _clamp_box(cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2, w, h), _clamp_box(
        cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2, w, h
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="silent normalized video")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--output", default=None, help="result JSON path")
    args = ap.parse_args()

    started = time.perf_counter()
    import cv2

    in_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    face_out = out_dir / "face_crop.mp4"
    mouth_out = out_dir / "mouth_roi.mp4"
    thumb_out = out_dir / "mouth_thumb.jpg"
    result_path = Path(args.output) if args.output else out_dir / "crop_result.json"

    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        result = {
            "status": "error",
            "error": f"cannot open video: {in_path}",
            "latency_ms": round((time.perf_counter() - started) * 1000),
        }
        result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result))
        return 0

    total_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    face_mesh = None
    detector_name = "mediapipe.face_mesh"
    try:
        import mediapipe as mp  # type: ignore

        face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            static_image_mode=False,
        )
    except Exception as exc:  # pragma: no cover - fallback path
        detector_name = "center_crop_fallback"
        print(f"WARN mediapipe unavailable: {exc}", flush=True)

    face_pipe = VideoPipe(face_out, OUT_SIZE, OUT_SIZE, FPS)
    mouth_pipe = VideoPipe(mouth_out, OUT_SIZE, OUT_SIZE, FPS)

    frames = 0
    detected = 0
    last_face_box = None
    last_mouth_box = None
    thumb_saved = False

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        h, w = frame.shape[:2]
        landmarks = None
        if face_mesh is not None:
            try:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = face_mesh.process(rgb)
                if res.multi_face_landmarks:
                    landmarks = res.multi_face_landmarks[0].landmark
            except Exception:
                landmarks = None

        if landmarks is not None:
            face_box, mouth_box = _boxes_for_landmarks(landmarks, w, h)
            detected += 1
            last_face_box, last_mouth_box = face_box, mouth_box
        elif last_face_box is not None:
            face_box, mouth_box = last_face_box, last_mouth_box
        else:
            face_box, mouth_box = _default_boxes(w, h)

        face_frame = _crop_resize(frame, face_box, OUT_SIZE)
        mouth_frame = _crop_resize(frame, mouth_box, OUT_SIZE)
        face_pipe.write(face_frame)
        mouth_pipe.write(mouth_frame)

        if not thumb_saved and (frames >= total_est // 2 or total_est == 0):
            cv2.imwrite(str(thumb_out), mouth_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            thumb_saved = True

        frames += 1
        if frames % 40 == 0:
            print(
                "PROGRESS " + json.dumps({"stage": "crop", "processed": frames, "total": total_est}),
                flush=True,
            )

    cap.release()
    face_pipe.close()
    mouth_pipe.close()
    try:
        if face_mesh is not None:
            face_mesh.close()
    except Exception:
        pass

    if frames == 0:
        result = {
            "status": "error",
            "error": "no frames decoded from input video",
            "latency_ms": round((time.perf_counter() - started) * 1000),
        }
        result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result))
        return 0

    if not thumb_out.is_file():
        # Grab a frame from mouth_roi.mp4 as a fallback thumbnail
        config_cap = cv2.VideoCapture(str(mouth_out))
        ok, fr = config_cap.read()
        if ok and fr is not None:
            cv2.imwrite(str(thumb_out), fr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        config_cap.release()

    result = {
        "status": "ok",
        "face_detector": detector_name,
        "fps": FPS,
        "frames": frames,
        "face_detected_frames": detected,
        "no_face_frames": frames - detected,
        "mouth_roi_path": str(mouth_out),
        "face_crop_path": str(face_out),
        "thumbnail_path": str(thumb_out) if thumb_out.is_file() else None,
        "latency_ms": round((time.perf_counter() - started) * 1000),
    }
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("RESULT " + json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
