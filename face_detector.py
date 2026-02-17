"""
Face Expression & Motion Detector — Windows 11 Edition
Python 3.11.9

Install:
    pip install opencv-python deepface tf-keras numpy

╔══════════════════════════════════════════════════════╗
║  EXPRESSIONS DETECTED                                ║
║  😊 Happy   😢 Sad   😠 Angry                        ║
║  😮 Surprised   😱 Shock   😐 Neutral  🤢 Disgust    ║
╚══════════════════════════════════════════════════════╝

Improvements over v1:
  • Temporal smoothing — emotion is averaged over a rolling window of
    recent frames so the label doesn't flicker on every analysis tick.
  • Confidence threshold — low-confidence detections are suppressed.
  • Disgust shown separately instead of being merged into Angry.
  • Face-specific history — each tracked face keeps its own emotion buffer
    matched by IoU so identity doesn't bleed between faces.
  • Dominant emotion bar — a small horizontal bar shows the top-3 emotion
    scores so you can see what's competing.
  • Warm-up skip — first 5 frames ignored to avoid motion false positives
    from camera initialisation.
  • COL_YELLOW / COL_CYAN naming fixed.
  • Expression toggle now clears stale face data immediately.

Keys:
    S  →  toggle expression analysis on/off
    M  →  toggle motion detection on/off
    Q / ESC  →  quit
"""

import cv2
import time
import sys
import threading
import numpy as np
from collections import deque


# ══════════════════════════════════════════════════════════════════════════════
# Config
# ══════════════════════════════════════════════════════════════════════════════
WEBCAM_ID           = 0
FRAME_W             = 960
FRAME_H             = 720

# DeepFace runs every N frames (it's slow — keep >= 8)
EXPR_EVERY_N_FRAMES = 8

# Minimum confidence (0-100) to display a label; below this shows "?"
EXPR_MIN_CONFIDENCE = 35.0

# How many past analysis results to average for temporal smoothing
SMOOTHING_WINDOW    = 5

# IoU threshold for matching a new face region to an existing tracked face
IOU_MATCH_THRESH    = 0.30

# Motion
MOTION_BLUR_K       = 21
MOTION_THRESHOLD    = 25
MOTION_MIN_AREA     = 1500
MOTION_ALERT_SECS   = 2.0
MOTION_WARMUP_FRAMES = 5


# ══════════════════════════════════════════════════════════════════════════════
# Expression config
# ══════════════════════════════════════════════════════════════════════════════
# (deepface_key → display_label, BGR_colour)
EXPR_MAP = {
    "happy":    ("HAPPY",    (50,  230,  70)),   # green
    "sad":      ("SAD",      (200, 100,  50)),   # blue-ish
    "angry":    ("ANGRY",    (50,   50, 220)),   # red
    "disgust":  ("DISGUST",  (30,  140, 100)),   # teal  ← now separate
    "surprise": ("SURPRISED",(0,   200, 255)),   # amber
    "fear":     ("SHOCK",    (200,  80, 200)),   # purple
    "neutral":  ("NEUTRAL",  (180, 180, 180)),   # grey
}

EXPR_EMOJI = {
    "HAPPY":     "Happy",
    "SAD":       "Sad",
    "ANGRY":     "Angry",
    "DISGUST":   "Disgust",
    "SURPRISED": "Surprised",
    "SHOCK":     "Shock",
    "NEUTRAL":   "Neutral",
}

# Order for the emotion bar (most expressive first)
EMOTION_BAR_ORDER = ["happy","sad","angry","disgust","surprise","fear","neutral"]


# ══════════════════════════════════════════════════════════════════════════════
# Colours (BGR)  — names now correctly match BGR values
# ══════════════════════════════════════════════════════════════════════════════
COL_WHITE  = (255, 255, 255)
COL_DARK   = (20,  20,  20)
COL_GREY   = (110, 110, 110)
COL_GREEN  = (50,  220,  70)
COL_RED    = (50,   50, 220)
COL_YELLOW = (0,   220, 220)   # fixed: was mislabelled as COL_CYAN before
COL_CYAN   = (255, 210,   0)   # fixed: was mislabelled as COL_YELLOW before
COL_ORANGE = (30,  140, 255)


# ══════════════════════════════════════════════════════════════════════════════
# Geometry helpers
# ══════════════════════════════════════════════════════════════════════════════
def iou(a, b) -> float:
    """Intersection-over-Union for two (x,y,w,h) rects."""
    ax1, ay1 = a["x"], a["y"]
    ax2, ay2 = ax1 + a["w"], ay1 + a["h"]
    bx1, by1 = b["x"], b["y"]
    bx2, by2 = bx1 + b["w"], by1 + b["h"]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    if inter == 0:
        return 0.0
    union = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
    return inter / union if union > 0 else 0.0


# ══════════════════════════════════════════════════════════════════════════════
# Temporal smoother — one instance per tracked face
# ══════════════════════════════════════════════════════════════════════════════
class EmotionSmoother:
    """Averages raw DeepFace emotion score dicts over a sliding window."""

    KEYS = list(EXPR_MAP.keys())

    def __init__(self, window: int = SMOOTHING_WINDOW):
        self._buf = deque(maxlen=window)

    def update(self, scores: dict):
        # Normalise so scores sum to 100
        total = sum(scores.get(k, 0) for k in self.KEYS) or 1
        normalised = {k: scores.get(k, 0) * 100 / total for k in self.KEYS}
        self._buf.append(normalised)

    def smoothed(self) -> dict:
        if not self._buf:
            return {k: 0.0 for k in self.KEYS}
        avg = {}
        for k in self.KEYS:
            avg[k] = sum(d[k] for d in self._buf) / len(self._buf)
        return avg

    def dominant(self):
        s = self.smoothed()
        key = max(s, key=s.get)
        return key, s[key], s


# ══════════════════════════════════════════════════════════════════════════════
# Drawing helpers
# ══════════════════════════════════════════════════════════════════════════════
def blend_rect(frame, x1, y1, x2, y2, color, alpha=0.55, radius=8):
    overlay = frame.copy()
    r = max(radius, 1)
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    x2 = max(x2, x1 + r*2 + 1)
    y2 = max(y2, y1 + r*2 + 1)
    cv2.rectangle(overlay, (x1+r, y1), (x2-r, y2), color, -1)
    cv2.rectangle(overlay, (x1, y1+r), (x2, y2-r), color, -1)
    for cx, cy in [(x1+r,y1+r),(x2-r,y1+r),(x1+r,y2-r),(x2-r,y2-r)]:
        cv2.circle(overlay, (cx, cy), r, color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0, frame)


def draw_emotion_bar(frame, x, y, w, scores: dict, colour):
    """
    Draws a compact stacked bar (width=w, height=8px) showing the top-3
    emotion scores inside the face bounding box bottom edge.
    """
    bar_h = 8
    bar_w = w
    bar_y = y - bar_h - 2

    # Background
    cv2.rectangle(frame, (x, bar_y), (x + bar_w, bar_y + bar_h),
                  COL_DARK, -1)

    # Sort emotions by score descending, draw top 3
    sorted_em = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:3]
    total_top = sum(v for _, v in sorted_em) or 1
    cursor = x
    for em_key, score in sorted_em:
        seg_w = int(bar_w * score / total_top)
        if seg_w <= 0:
            continue
        _, col = EXPR_MAP.get(em_key, ("?", COL_GREY))
        cv2.rectangle(frame, (cursor, bar_y), (cursor + seg_w, bar_y + bar_h),
                      col, -1)
        cursor += seg_w


def draw_face_box(frame, x, y, w, h, display_label: str, colour,
                  confidence: float, idx: int, scores: dict | None = None):
    """Draws bounding box with corner accents, expression label, and emotion bar."""

    # Main box
    cv2.rectangle(frame, (x, y), (x+w, y+h), colour, 2, cv2.LINE_AA)

    # Corner accents
    cl = min(w, h) // 6
    for px, py, dx, dy in [
        (x,   y,    1,  1), (x+w, y,    -1,  1),
        (x,   y+h,  1, -1), (x+w, y+h,  -1, -1),
    ]:
        cv2.line(frame, (px, py), (px + dx*cl, py),   colour, 3, cv2.LINE_AA)
        cv2.line(frame, (px, py), (px, py + dy*cl),   colour, 3, cv2.LINE_AA)

    # Label above box
    conf_str = f"{int(confidence)}%" if confidence >= EXPR_MIN_CONFIDENCE else "?"
    label    = f"  {display_label}  {conf_str}  "
    font     = cv2.FONT_HERSHEY_DUPLEX
    (tw, th), _ = cv2.getTextSize(label, font, 0.62, 1)
    lx = x
    ly = max(y - th - 16, 4)
    blend_rect(frame, lx, ly, lx+tw+6, ly+th+12, COL_DARK, alpha=0.72, radius=5)
    cv2.putText(frame, label, (lx+3, ly+th+5), font, 0.62, colour, 1, cv2.LINE_AA)

    # Face index
    cv2.putText(frame, f"#{idx+1}", (x+w-32, y+20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)

    # Emotion bar (inside box, bottom edge)
    if scores and w > 40:
        draw_emotion_bar(frame, x, y+h, w, scores, colour)


def draw_motion_alert(frame):
    msg  = "  MOTION DETECTED  "
    font  = cv2.FONT_HERSHEY_DUPLEX
    scale = 0.85
    (tw, th), _ = cv2.getTextSize(msg, font, scale, 2)
    cx = FRAME_W // 2
    y_top = 10
    blend_rect(frame, cx-tw//2-12, y_top, cx+tw//2+12, y_top+th+18,
               COL_RED, alpha=0.78, radius=8)
    cv2.putText(frame, msg, (cx-tw//2, y_top+th+10),
                font, scale, COL_WHITE, 2, cv2.LINE_AA)


def draw_hud(frame, fps: float, face_count: int, expr_on: bool, motion_on: bool):
    px, py = FRAME_W - 195, 22
    cv2.putText(frame, f"FPS    {fps:4.1f}",
                (px, py),    cv2.FONT_HERSHEY_SIMPLEX, 0.52, COL_GREY,  1, cv2.LINE_AA)
    cv2.putText(frame, f"Faces  {face_count}",
                (px, py+22), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                COL_GREEN if face_count else COL_GREY, 1, cv2.LINE_AA)
    cv2.putText(frame, f"Expr   {'ON' if expr_on else 'OFF'}",
                (px, py+44), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                COL_YELLOW if expr_on else COL_GREY, 1, cv2.LINE_AA)
    cv2.putText(frame, f"Motion {'ON' if motion_on else 'OFF'}",
                (px, py+66), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                COL_ORANGE if motion_on else COL_GREY, 1, cv2.LINE_AA)


def draw_analysing(frame):
    cv2.putText(frame, "Analysing...",
                (FRAME_W - 138, FRAME_H - 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, COL_CYAN, 1, cv2.LINE_AA)


def draw_no_face(frame):
    msg = "No face detected"
    (tw, _), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.putText(frame, msg, (FRAME_W//2 - tw//2, FRAME_H//2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COL_GREY, 1, cv2.LINE_AA)


def draw_legend(frame):
    items = [
        ("Happy",     COL_GREEN),
        ("Sad",       (200, 100, 50)),
        ("Angry",     COL_RED),
        ("Disgust",   (30, 140, 100)),
        ("Surprised", (0, 200, 255)),
        ("Shock",     (200, 80, 200)),
        ("Neutral",   COL_GREY),
    ]
    ox, oy = 12, 20
    for i, (label, col) in enumerate(items):
        cv2.putText(frame, label, (ox, oy + i*20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)


def draw_footer(frame):
    cv2.putText(frame,
                "S = expression  |  M = motion  |  Q = quit",
                (12, FRAME_H - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, COL_GREY, 1, cv2.LINE_AA)


# ══════════════════════════════════════════════════════════════════════════════
# Tracked face — wraps one EmotionSmoother with its last known region
# ══════════════════════════════════════════════════════════════════════════════
class TrackedFace:
    def __init__(self, region: dict):
        self.region   = region          # {x, y, w, h}
        self.smoother = EmotionSmoother()
        self.last_seen = time.perf_counter()

    def update(self, region: dict, scores: dict):
        self.region    = region
        self.last_seen = time.perf_counter()
        self.smoother.update(scores)

    def to_draw_dict(self) -> dict | None:
        dominant_key, confidence, all_scores = self.smoother.dominant()
        if confidence < EXPR_MIN_CONFIDENCE:
            display_label = "?"
            _, colour     = EXPR_MAP.get(dominant_key, ("?", COL_GREY))
        else:
            display_label, colour = EXPR_MAP.get(dominant_key, ("NEUTRAL", COL_GREY))
        return {
            **self.region,
            "label":      display_label,
            "colour":     colour,
            "confidence": confidence,
            "scores":     all_scores,
        }


# ══════════════════════════════════════════════════════════════════════════════
# Expression Analyser  (DeepFace in a background thread)
# ══════════════════════════════════════════════════════════════════════════════
class ExpressionAnalyser:
    FACE_TIMEOUT = 3.0   # remove tracked face if not seen for this many seconds

    def __init__(self):
        self._lock        = threading.Lock()
        self._pending     = False
        self._tracked     : list[TrackedFace] = []
        self._deepface    = None
        self._frame_count = 0

    # ── private ──────────────────────────────────────────────────────────────

    def _load(self):
        if self._deepface is None:
            try:
                from deepface import DeepFace
                self._deepface = DeepFace
            except ImportError:
                sys.exit("[ERROR] DeepFace not installed.\n"
                         "Run: pip install deepface tf-keras")

    def _run(self, rgb):
        self._load()
        try:
            results = self._deepface.analyze(
                rgb,
                actions           = ["emotion"],
                enforce_detection = False,
                silent            = True,
                detector_backend  = "opencv",   # fastest built-in backend
            )
            if not isinstance(results, list):
                results = [results]

            new_faces = []
            for r in results:
                reg = r.get("region", {})
                x, y = reg.get("x", 0), reg.get("y", 0)
                w, h = reg.get("w", 0), reg.get("h", 0)
                if w < 20 or h < 20:
                    continue
                scores = r.get("emotion", {})
                new_faces.append({"x": x, "y": y, "w": w, "h": h,
                                  "scores": scores})

            with self._lock:
                self._merge_tracked(new_faces)
                self._pending = False

        except Exception as exc:
            with self._lock:
                self._pending = False

    def _merge_tracked(self, new_faces: list):
        """Match new detections to existing tracked faces by IoU, create new ones."""
        now     = time.perf_counter()
        matched = set()

        for nf in new_faces:
            best_iou, best_idx = 0.0, -1
            for i, tf in enumerate(self._tracked):
                score = iou(nf, tf.region)
                if score > best_iou:
                    best_iou, best_idx = score, i

            if best_iou >= IOU_MATCH_THRESH and best_idx not in matched:
                self._tracked[best_idx].update(nf, nf["scores"])
                matched.add(best_idx)
            else:
                tf = TrackedFace(nf)
                tf.smoother.update(nf["scores"])
                self._tracked.append(tf)
                matched.add(len(self._tracked) - 1)

        # Expire faces not seen recently
        self._tracked = [
            tf for tf in self._tracked
            if (now - tf.last_seen) < self.FACE_TIMEOUT
        ]

    # ── public ───────────────────────────────────────────────────────────────

    def submit(self, frame_bgr):
        self._frame_count += 1
        if self._frame_count % EXPR_EVERY_N_FRAMES != 0:
            return
        with self._lock:
            if self._pending:
                return
            self._pending = True
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        threading.Thread(target=self._run, args=(rgb,), daemon=True).start()

    def get_faces(self) -> list[dict]:
        with self._lock:
            return [tf.to_draw_dict() for tf in self._tracked]

    def clear(self):
        with self._lock:
            self._tracked.clear()

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._pending


# ══════════════════════════════════════════════════════════════════════════════
# Motion Detector  (frame differencing — no extra packages)
# ══════════════════════════════════════════════════════════════════════════════
class MotionDetector:
    def __init__(self):
        self._prev          = None
        self._frame_count   = 0

    def has_motion(self, frame_bgr) -> bool:
        self._frame_count += 1
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (MOTION_BLUR_K, MOTION_BLUR_K), 0)

        # Warm-up: collect background reference without triggering alert
        if self._frame_count <= MOTION_WARMUP_FRAMES:
            self._prev = gray
            return False

        if self._prev is None:
            self._prev = gray
            return False

        diff       = cv2.absdiff(self._prev, gray)
        self._prev = gray

        _, thresh = cv2.threshold(diff, MOTION_THRESHOLD, 255, cv2.THRESH_BINARY)
        thresh    = cv2.dilate(thresh, None, iterations=2)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        return any(cv2.contourArea(c) >= MOTION_MIN_AREA for c in contours)


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════
def main():
    print("=" * 56)
    print("  Face Expression & Motion Detector  —  Windows 11")
    print("  v2 — with temporal smoothing & per-face tracking")
    print("=" * 56)
    print("  Opening webcam...")

    cap = cv2.VideoCapture(WEBCAM_ID, cv2.CAP_DSHOW)
    if not cap.isOpened():
        sys.exit("[ERROR] Cannot open webcam. Try WEBCAM_ID = 1")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    cap.set(cv2.CAP_PROP_FPS,          30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)

    analyser  = ExpressionAnalyser()
    motion    = MotionDetector()

    expr_on   = True
    motion_on = True
    fps       = 0.0
    t_prev    = time.perf_counter()
    alert_until = 0.0

    print("  Ready.  DeepFace model downloads on first frame (~100 MB, one-time).")
    print("  S=expression  M=motion  Q=quit")
    print("=" * 56)

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.02)
            continue

        frame  = cv2.flip(frame, 1)
        now    = time.perf_counter()
        fps    = 0.92 * fps + 0.08 / max(now - t_prev, 1e-6)
        t_prev = now

        # ── Motion ───────────────────────────────────────────────────────────
        if motion_on and motion.has_motion(frame):
            alert_until = now + MOTION_ALERT_SECS

        # ── Expression ───────────────────────────────────────────────────────
        faces = []
        if expr_on:
            analyser.submit(frame)
            faces = analyser.get_faces()
            if faces:
                for i, f in enumerate(faces):
                    draw_face_box(
                        frame,
                        f["x"], f["y"], f["w"], f["h"],
                        f["label"], f["colour"], f["confidence"], i,
                        scores=f.get("scores"),
                    )
            else:
                draw_no_face(frame)

        # ── Overlays ─────────────────────────────────────────────────────────
        if motion_on and now < alert_until:
            draw_motion_alert(frame)

        draw_hud(frame, fps, len(faces), expr_on, motion_on)
        draw_legend(frame)
        draw_footer(frame)

        if expr_on and analyser.busy:
            draw_analysing(frame)

        cv2.imshow("Face Expression & Motion Detector", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        elif key == ord('s'):
            expr_on = not expr_on
            if not expr_on:
                analyser.clear()          # ← clears stale faces immediately
            print(f"  Expression: {'ON' if expr_on else 'OFF'}")
        elif key == ord('m'):
            motion_on = not motion_on
            print(f"  Motion: {'ON' if motion_on else 'OFF'}")

    cap.release()
    cv2.destroyAllWindows()
    print("Exited cleanly.")


if __name__ == "__main__":
    main()