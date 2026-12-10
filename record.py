"""
record.py - record landmark clips for the sign language project.

Each press of a key records ONE clip of RECORD_SECONDS (2 s) and saves it as
data/<word>/<word>_<move|static>_<number>.npy  with shape (FRAMES_PER_CLIP, 177).
The camera only manages ~15-20 frames per second with MediaPipe running, so the frames
caught in those 2 s are spread evenly over FRAMES_PER_CLIP frames (60 = 30 per second,
the same as extract_video.py). Every clip is therefore exactly 2 s of real time.
Clips recorded earlier with 30 frames are kept; the training code pads them to the
current length (fine for static signs and short movements).

Per frame, 177 numbers:
    left hand  : 21 points x (x, y, z) = 63   (zeros if the hand is not seen)
    right hand : 21 points x (x, y, z) = 63   (zeros if the hand is not seen)
    pose       : 17 points x (x, y, z) = 51   (nose, eyes, ears, mouth, shoulders, elbows, wrists)

The pose points include the nose, mouth and ears, so the model can learn where
your hand is relative to your face and body (chin, forehead, chest...).
Raw coordinates are saved on purpose; normalise them later in the training code.

You type the word in the terminal before recording (it is lower-cased automatically).
Thai words work too (folders/files are named in Thai, e.g. data/สวัสดี/สวัสดี_move_001.npy);
Thai text on the video is drawn with Pillow and a Windows Thai font.
Use a word starting with "nothing" (e.g. "nothing") for the transition / no-sign class.

For each word you also say whether the sign needs the body/face or only the hands.
The choice is stored in data/<word>/info.json as {"word": ..., "uses_body": true/false}.
The clips themselves ALWAYS contain all 177 numbers, because the live translator will
always see your body too; the training code uses "uses_body" to teach the model to
ignore body movement for hand-only signs (instead of the recorder deleting it here).

Controls (click the video window first):
    SPACE  record the way this word is usually recorded (M or S, from its earlier clips)
    m  record a MOVEMENT sign  (quick 3-2-1 countdown, then records, one clip per press)
    s  record a STATIC sign    (starts instantly, hold the pose)
    w  type a new word in the terminal (video pauses until you press Enter)
    u  undo (delete the last clip you saved)
    q  quit

To be walked through EVERY word until each has enough clips, run record_all.py instead.
"""

import json
import math
import re
import time
import unicodedata
from functools import lru_cache
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

# ---------------- settings you can change ----------------
CAMERA_INDEX = 1            # which camera to use: 0 = first, 1 = second, 2 = third...
RECORD_SECONDS = 2.0        # how long each clip records, in real seconds
FRAMES_PER_CLIP = 60        # each clip is saved as this many frames (30 per second for 2 s)
COUNTDOWN_SECONDS = 1.2     # whole 3-2-1 countdown before a movement clip (0.4 s per number)
MIN_HAND_RATIO = 0.7        # clip is rejected if hands are seen in fewer frames than this
POSE_POINTS = 17            # pose landmarks 0-16 (face + shoulders + arms)
DATA_DIR = Path("data")
THAI_FONTS = [              # first one that exists is used for non-English text on screen
    r"C:\Windows\Fonts\LeelawUI.ttf",
    r"C:\Windows\Fonts\leelawad.ttf",
    r"C:\Windows\Fonts\tahoma.ttf",
]
# ---------------------------------------------------------

mp_holistic = mp.solutions.holistic
mp_draw = mp.solutions.drawing_utils


def ask_word(next_step="Click the video window, then press M or S."):
    """Ask in the terminal for the word and whether it needs the body.

    Returns (word in lower case, uses_body), or (None, None) to quit.
    """
    while True:
        word = input("\nWord to record (or 'q' to quit): ").strip().lower()
        if word == "q":
            return None, None
        if not slug(word):
            print("Please type a word (letters or numbers).")
            continue
        uses_body = ask_uses_body(word)
        print(f"Recording '{word}' ({'HANDS + BODY' if uses_body else 'HANDS ONLY'}) -> "
              f"{DATA_DIR / slug(word)}  ({clip_count(word)} clips so far)")
        if next_step:
            print(next_step)
        return word, uses_body


def ask_uses_body(word):
    """Ask whether the sign needs the body/face; defaults to what was saved before."""
    saved = load_uses_body(word)
    default = bool(saved)  # new words default to hands only
    hint = "Y/n" if default else "y/N"
    if saved is not None:
        print(f"'{word}' was saved before as {'HANDS + BODY' if saved else 'HANDS ONLY'}.")
    answer = input(f"Does '{word}' need the body/face too, not just hands? [{hint}]: ").strip().lower()
    uses_body = default if answer == "" else answer.startswith("y")
    if saved is not None and uses_body != saved:
        print("Note: this changes the setting for ALL clips of this word.")
    return uses_body


def info_path(word):
    return DATA_DIR / slug(word) / "info.json"


def load_uses_body(word):
    """Return the saved uses_body choice for a word, or None if there is none."""
    try:
        return bool(json.loads(info_path(word).read_text(encoding="utf-8"))["uses_body"])
    except (OSError, ValueError, KeyError):
        return None


def save_info(word, uses_body):
    info_path(word).write_text(
        json.dumps({"word": word, "uses_body": uses_body}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def slug(word):
    """'He / She' -> 'he_she', 'สวัสดี ครับ' -> 'สวัสดี_ครับ'  (safe folder and file name).

    Keeps English letters, digits and Thai characters (U+0E00-U+0E7F, which
    includes Thai vowels and tone marks); everything else becomes '_'.
    """
    word = unicodedata.normalize("NFC", word).lower()
    return re.sub(r"[^a-z0-9฀-๿]+", "_", word).strip("_")


def is_transition_class(word):
    return slug(word).startswith("nothing")


def landmarks_to_array(landmark_list, n_points):
    """Convert a MediaPipe landmark list to a flat array, or zeros if it is missing."""
    out = np.zeros(n_points * 3, dtype=np.float32)
    if landmark_list is not None:
        for i, lm in enumerate(landmark_list.landmark[:n_points]):
            out[i * 3:i * 3 + 3] = (lm.x, lm.y, lm.z)
    return out


def extract_features(results):
    """Return (feature vector of 177 numbers, True if at least one hand was seen)."""
    left = landmarks_to_array(results.left_hand_landmarks, 21)
    right = landmarks_to_array(results.right_hand_landmarks, 21)
    pose = landmarks_to_array(results.pose_landmarks, POSE_POINTS)
    has_hand = results.left_hand_landmarks is not None or results.right_hand_landmarks is not None
    return np.concatenate([left, right, pose]), has_hand


PARTS = [(0, 63), (63, 126), (126, 126 + POSE_POINTS * 3)]  # left hand, right hand, pose columns


def resample_clip(frames, times, seconds=RECORD_SECONDS, n=FRAMES_PER_CLIP):
    """Spread the frames caught during `seconds` evenly over n frames.

    Between two camera frames the points are blended. If a hand (or the body) is
    missing in one of the two, the nearer frame is copied instead, so points are
    never blended with the zeros that mean "not seen".
    """
    frames = np.asarray(frames, np.float32)
    times = np.asarray(times, np.float64)
    if len(frames) == 1:
        return np.repeat(frames, n, axis=0)
    targets = np.linspace(times[0], min(times[-1], times[0] + seconds), n)
    i = np.clip(np.searchsorted(times, targets, side="right") - 1, 0, len(times) - 2)
    w = np.clip((targets - times[i]) / np.maximum(times[i + 1] - times[i], 1e-9), 0, 1)[:, None]
    a, b = frames[i], frames[i + 1]
    out = a + (b - a) * w
    nearer = np.where(w < 0.5, a, b)
    for start, end in PARTS:
        gap = ~(a[:, start:end].any(axis=1) & b[:, start:end].any(axis=1))
        out[gap, start:end] = nearer[gap, start:end]
    return out.astype(np.float32)


def clip_count(word):
    folder = DATA_DIR / slug(word)
    return len(list(folder.glob("*.npy"))) if folder.exists() else 0


def save_clip(word, uses_body, mode, frames, hand_frames):
    """Save one clip. Returns (saved_path or None, message)."""
    ratio = hand_frames / len(frames)
    if not is_transition_class(word) and ratio < MIN_HAND_RATIO:
        return None, f"Rejected: hands seen in only {ratio:.0%} of frames. Try again."
    folder = DATA_DIR / slug(word)
    folder.mkdir(parents=True, exist_ok=True)
    n = clip_count(word) + 1
    path = folder / f"{slug(word)}_{mode}_{n:03d}.npy"
    while path.exists():  # never overwrite an existing clip
        n += 1
        path = folder / f"{slug(word)}_{mode}_{n:03d}.npy"
    np.save(path, np.stack(frames))
    save_info(word, uses_body)
    return path, f"Saved {path.name}"


HAS_SHAPING = features.check("raqm")  # proper Thai layout engine; usually missing on Windows
THAI_TONE_MARKS = set("่้๊๋์")                  # ่ ้ ๊ ๋ ์
THAI_UPPER_VOWELS = set("ัิีึื็ํ")      # ั ิ ี ึ ื ็ ํ
THAI_SARA_AM = "ำ"                                                    # ำ


@lru_cache(maxsize=None)
def thai_font(size):
    for path in THAI_FONTS:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return None


def ink_top_bottom(font, s):
    """Top and bottom of the drawn pixels of s, relative to the baseline (negative = above)."""
    size = font.size
    canvas = Image.new("L", (size * 3, size * 3))
    ImageDraw.Draw(canvas).text((size * 2, size * 2), s, font=font, fill=255, anchor="ls")
    box = canvas.getbbox()
    return (box[1] - size * 2, box[3] - size * 2) if box else (0, 0)


@lru_cache(maxsize=None)
def thai_mark_raise(font):
    """How many pixels to lift a tone mark so it sits just above an upper vowel."""
    tone_bottom = ink_top_bottom(font, "้")[1]   # ้
    vowel_top = ink_top_bottom(font, "ี")[0]     # ี
    return max(0, tone_bottom - vowel_top) + max(1, font.size // 20)


def split_thai_marks(text, font):
    """Without a shaping engine, a tone mark after an upper vowel (e.g. ที่) or before ำ
    (e.g. น้ำ) is drawn on top of the vowel. Pull those marks out so they can be drawn
    raised. Returns (text without them, [(x offset, mark), ...])."""
    if HAS_SHAPING:
        return text, []
    main, raised = "", []
    for i, ch in enumerate(text):
        prev = text[i - 1] if i > 0 else ""
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if ch in THAI_TONE_MARKS and (prev in THAI_UPPER_VOWELS or nxt == THAI_SARA_AM):
            raised.append((font.getlength(main), ch))
        else:
            main += ch
    return main, raised


def put_text(img, text, pos, scale=0.7, color=(255, 255, 255), thickness=2):
    """Draw outlined text. English uses OpenCV; Thai (any non-ASCII) uses Pillow."""
    x, y = pos  # y is the text baseline, like cv2.putText
    font = None if text.isascii() else thai_font(int(scale * 36))
    if font is None:
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 3)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)
        return
    main, raised = split_thai_marks(text, font)
    lift = thai_mark_raise(font) if raised else 0
    pieces = [((x, y), main)] + [((x + dx, y - lift), mark) for dx, mark in raised]
    # Draw straight onto the BGR pixels; the colour tuple is BGR too, so no conversion needed.
    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil)
    stroke = max(1, thickness)
    for xy, s in pieces:  # black outline first, so it never covers another piece's letters
        draw.text(xy, s, font=font, fill=(0, 0, 0), anchor="ls", stroke_width=stroke, stroke_fill=(0, 0, 0))
    for xy, s in pieces:
        draw.text(xy, s, font=font, fill=color, anchor="ls")
    img[:] = np.asarray(pil)


def put_text_centered(img, text, y, scale=0.7, color=(255, 255, 255), thickness=2):
    """put_text, centred left-right on the frame."""
    font = None if text.isascii() else thai_font(int(scale * 36))
    if font is None:
        width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0]
    else:
        width = font.getlength(split_thai_marks(text, font)[0])
    put_text(img, text, (max(0, int((img.shape[1] - width) / 2)), y), scale, color, thickness)


def usual_mode(word):
    """'static' if most of this word's clips were recorded with S, otherwise 'move'."""
    folder = DATA_DIR / slug(word)
    names = [p.name for p in folder.glob("*.npy")] if folder.exists() else []
    static = sum("_static_" in n for n in names)
    move = sum("_move_" in n for n in names)
    return "static" if static > move else "move"


def main(guide=None):
    """Record clips. On its own you type each word; record_all.py passes a `guide`
    that walks you through every word in order."""
    if guide is None:
        word, uses_body = ask_word()
        if word is None:
            return
    else:
        if guide.finished:
            print(guide.summary())
            return
        word, uses_body = guide.current()
        print(guide.announce())
    default_mode = usual_mode(word)
    state = "idle"          # idle -> countdown -> recording -> idle
    mode = "move"
    countdown_end = 0.0
    frames, times = [], []  # camera frames of the clip being recorded, and when each was taken
    saved_stack = []        # (path, word) saved this session, for undo
    message, message_until = "Ready. Press SPACE to record.", 0.0
    fps, last_frame_time = 0.0, 0.0   # measured camera + MediaPipe speed
    rec_start = 0.0
    banner_until = 0.0      # show the word big in the middle until then (after it changes)
    help_text = ("SPACE record | M move | S static | N next | P back | U undo | Q quit" if guide
                 else "SPACE record | M move | S static | W new word | U undo | Q quit")

    def switch_to(new_word, new_uses_body):
        nonlocal word, uses_body, default_mode, banner_until
        word, uses_body, default_mode = new_word, new_uses_body, usual_mode(new_word)
        banner_until = time.time() + 2.5

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        print(f"Could not open camera {CAMERA_INDEX}. Change CAMERA_INDEX at the top of record.py.")
        return
    banner_until = time.time() + 2.5

    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera stopped giving frames.")
                break
            frame = cv2.flip(frame, 1)  # mirror view; MediaPipe expects this for correct left/right
            results = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            features, _ = extract_features(results)

            if uses_body:  # hand-only signs: only draw the hands
                mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
            mp_draw.draw_landmarks(frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            mp_draw.draw_landmarks(frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

            now = time.time()
            if last_frame_time:
                current = 1.0 / max(now - last_frame_time, 1e-6)
                fps = current if fps == 0 else 0.9 * fps + 0.1 * current  # smoothed
            last_frame_time = now

            # ---- state machine ----
            if state == "countdown" and now >= countdown_end:
                state, frames, times, rec_start = "recording", [], [], now
                message, message_until = "GO! Sign now", now + 10
            if state == "recording":
                frames.append(features)
                times.append(now)
                if now - rec_start >= RECORD_SECONDS:
                    clip = resample_clip(frames, times)
                    hand_frames = int(clip[:, :126].any(axis=1).sum())  # frames with a hand
                    path, message = save_clip(word, uses_body, mode, clip, hand_frames)
                    message_until = now + 3
                    state = "idle"
                    if path:
                        saved_stack.append((path, word))
                        print(message)
                        if guide is not None and guide.saved(word):  # word reached its goal
                            if guide.finished:
                                put_text(frame, "Round complete!", (150, 250), 1.6, (0, 255, 0), 3)
                                cv2.imshow("Sign recorder", frame)
                                cv2.waitKey(2500)
                                print(guide.summary())
                                break
                            switch_to(*guide.current())
                            message, message_until = f"Word done! Next: {word}", now + 6
                            print(guide.announce())

            # ---- on-screen info ----
            W = frame.shape[1]
            if state == "idle":
                if guide is None:
                    lines = [(f"Word: {word}  [{'HANDS + BODY' if uses_body else 'HANDS ONLY'}]", 0.9, (0, 255, 255)),
                             (f"Clips saved for this word: {clip_count(word)}", 0.7, (255, 255, 255))]
                else:
                    lines = guide.status()
                lines.append((f"SPACE = {'MOVE (3-2-1 countdown)' if default_mode == 'move' else 'STATIC (starts at once)'}",
                              0.5, (200, 200, 200)))
                for k, (text, scale, color) in enumerate(lines):
                    put_text(frame, text, (10, 30 + 30 * k), scale, color)
                if now < banner_until:  # the word just changed: show it big
                    put_text_centered(frame, "Next word:", 215, 0.8, (0, 255, 255))
                    put_text_centered(frame, word, 285, 1.6, (0, 255, 255), 3)
            else:  # counting down or recording: the word being recorded, big at the top
                put_text_centered(frame, word, 80, 1.6, (0, 255, 255), 3)
            if state == "countdown":
                number = min(3, max(1, math.ceil((countdown_end - now) / (COUNTDOWN_SECONDS / 3))))
                put_text_centered(frame, "Get ready", 125, 0.8, (0, 200, 255))
                put_text_centered(frame, str(number), 300, 4, (0, 200, 255), 6)
            elif state == "recording":
                elapsed = min(now - rec_start, RECORD_SECONDS)
                cv2.rectangle(frame, (0, 0), (int(W * elapsed / RECORD_SECONDS), 8), (0, 0, 255), -1)
                cv2.circle(frame, (30, 40), 14, (0, 0, 255), -1)
                put_text_centered(frame, f"REC {elapsed:.1f} / {RECORD_SECONDS:.1f} s  ({mode})", 125, 0.7, (0, 0, 255))
            if fps:
                put_text(frame, f"{fps:.0f} FPS", (W - 75, frame.shape[0] - 68), 0.5)
            if now < message_until or state == "idle":
                put_text(frame, message, (10, frame.shape[0] - 40), 0.6, (0, 255, 0))
            put_text(frame, help_text, (10, frame.shape[0] - 12), 0.5)

            cv2.imshow("Sign recorder", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                if guide is not None:
                    print(guide.summary())
                break
            if state != "idle":
                continue  # ignore other keys while recording one clip
            if key in (ord(" "), ord("m"), ord("s")):
                mode = default_mode if key == ord(" ") else ("move" if key == ord("m") else "static")
                if mode == "move":
                    state, countdown_end = "countdown", now + COUNTDOWN_SECONDS
                    message, message_until = "Get ready...", now + 10
                else:
                    state, frames, times, rec_start = "recording", [], [], now
                    message, message_until = "Hold the sign still...", now + 10
            elif key == ord("w") and guide is None:
                put_text(frame, "Type the new word in the terminal...", (10, frame.shape[0] // 2), 0.8, (0, 200, 255))
                cv2.imshow("Sign recorder", frame)
                cv2.waitKey(1)
                new_word, new_uses_body = ask_word()
                if new_word is None:
                    break
                switch_to(new_word, new_uses_body)
                message, message_until = "Ready. Press SPACE to record.", 0.0
            elif key in (ord("n"), ord("p")) and guide is not None:
                guide.move(1 if key == ord("n") else -1)
                switch_to(*guide.current())
                message, message_until = f"Word: {word}", now + 3
                print(guide.announce())
            elif key == ord("u"):
                if saved_stack:
                    last, last_word = saved_stack.pop()
                    last.unlink(missing_ok=True)
                    message, message_until = f"Deleted {last.name}", now + 3
                    if guide is not None:
                        guide.removed(last_word)       # also goes back to that word
                        if last_word != word:
                            switch_to(*guide.current())
                            print(guide.announce())
                else:
                    message, message_until = "Nothing to undo this session.", now + 3

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
