"""
translate.py - live sign language translator using the webcam.

    python translate.py

Needs a trained model: run  python train.py  first (it makes models/sign_model.pt).
Retrain whenever you have recorded more clips, so the translator knows them.

How it works:
    The last 2 seconds of webcam landmarks (the same length as a recorded clip) are
    fed to the model many times a second. When the same word stays the best guess,
    above CONFIDENCE, for HOLD_SECONDS, it is added to the sentence at the bottom.
    "nothing" (resting, moving between signs) is never added. The same word is only
    added again after a break (hands down, "nothing", or another word in between).

Two ways to show the result (S switches while it runs, DISPLAY sets the start):
    sentence   the words build up into a sentence along the bottom
    word       only the latest word, shown big

Number rules (from notes.txt), switch off with NUMBER_RULES = False:
    100, 1000, 10000 and 1000000 are only accepted right after a number (e.g. 3 then 100);
    100000 only right after a single digit 1-9, otherwise it is taken as 10 (they look alike).
    A number followed by one of these is shown combined: 3 + 100 -> 300.

Look-alike signs (PREFER below): hello (สวัสดี) and sorry (ขอโทษ) look very alike (notes.txt).
When the model gives BOTH at least PREFER's threshold, it is taken as hello: sorry's share is
added to hello's. Sorry is still recognised when hello stays below the threshold.

Controls (click the window first):
    BACKSPACE or X   remove the last word        C   clear the sentence
    S                sentence / single word       T   show / hide the top guesses
    + -              confidence needed up / down
    SPACE            pause / resume              Q   quit (prints the sentence)
"""

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from record import (CAMERA_INDEX, FRAMES_PER_CLIP, RECORD_SECONDS, extract_features, is_transition_class,
                    mp_draw, mp_holistic, put_text, resample_clip, split_thai_marks, thai_font)

try:
    import torch
    from sign_model import FRAMES, load_model, predict
except ModuleNotFoundError as e:
    sys.exit(f"{e}. Run this with the Python that has torch installed: python translate.py")

# ---------------- settings you can change ----------------
MODEL_PATH = Path("models/sign_model.pt")
DISPLAY = "sentence"        # "sentence" = build up a sentence, "word" = only the latest word (S switches)
CONFIDENCE = 0.30           # how sure the model must be before a word is added (0-1)
HOLD_SECONDS = 0.2          # ...and for how long the same word must stay on top
RELEASE_SECONDS = 0.6       # unsure for this long = the sign is over (the same word can come again)
MIN_HAND_RATIO = 0.3        # fewer hands than this in the last 2 s = not signing
SENTENCE_WORDS = 12         # how many words to keep in the sentence
NUMBER_RULES = True         # the number rules from notes.txt (see top of this file)
NUMBER_GAP = 4.0            # seconds: how soon after a number a 100/1000/... must come
TOP_N = 3                   # top guesses shown on screen
# speed (low FPS = lag): MediaPipe is the slow part, the sign model itself takes ~8 ms
CAMERA_FPS = 30             # frames per second asked from the camera (the video can't be faster; 60 needs a 60 FPS webcam)
TRACK_WIDTH = 480           # MediaPipe tracks a smaller copy of the picture (same shape); 320 = faster, 0 = full size
POSE_MODEL = 0              # MediaPipe body model: 0 = lite (fastest), 1 = full (what record.py uses), 2 = heavy
PREDICT_EVERY = 2           # ask the sign model every Nth tracked frame (1 = every frame)
PREFER = [                  # (wins, loses, threshold): if both are at least threshold, it is taken as `wins`
    ("สวัสดี", "ขอโทษ", 0.25),  # hello over sorry; real sorry clips give hello at most ~18%
]
# ---------------------------------------------------------

MULTIPLIERS = {"100", "1000", "10000", "100000", "1000000"}
SINGLE_DIGITS = {str(d) for d in range(1, 10)}
LOOKS_LIKE = {"100000": "10"}   # if 100000 is not allowed there, it was most likely this sign
WINDOW = "Sign translator"


def text_width(text, scale):
    """Width in pixels of text drawn by put_text."""
    font = None if text.isascii() else thai_font(int(scale * 36))
    if font is None:
        return cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0][0]
    return font.getlength(split_thai_marks(text, font)[0])


def fmt_number(n):
    return f"{n:,}"


def apply_preferences(probs, labels):
    """PREFER: when both look-alike words are likely enough, move the loser's share to the winner."""
    for wins, loses, threshold in PREFER:
        if wins in labels and loses in labels:
            w, l = labels.index(wins), labels.index(loses)
            if probs[w] >= threshold and probs[l] >= threshold:
                probs[w] += probs[l]
                probs[l] = 0.0
    return probs


class Sentence:
    """The translated words, with the number rules applied."""

    def __init__(self, labels):
        self.labels = set(labels)
        self.items = []          # dicts: raw (the sign), text (what is shown), time

    def add(self, word, now):
        """Add a recognised sign. Returns the text added/changed, or None if it was ignored."""
        last = self.items[-1] if self.items else None
        if NUMBER_RULES and word in MULTIPLIERS:
            recent = last is not None and now - last["time"] <= NUMBER_GAP
            if word == "100000":
                allowed = recent and last["raw"] in SINGLE_DIGITS
            else:
                allowed = recent and last["raw"].isdigit() and last["raw"] not in MULTIPLIERS
            if allowed:  # 3 then 100 -> 300
                last["text"] = fmt_number(int(last["raw"]) * int(word))
                last["raw"], last["time"] = word, now
                return last["text"]
            word = LOOKS_LIKE.get(word)
            if word not in self.labels:
                return None
        self.items.append({"raw": word, "text": word, "time": now})
        del self.items[:-SENTENCE_WORDS]
        return word

    def remove_last(self):
        if self.items:
            self.items.pop()

    def clear(self):
        self.items.clear()

    def text(self):
        return " ".join(item["text"] for item in self.items)


def fit_line(words, scale, max_width):
    """Last words of the sentence that fit on one line."""
    shown = list(words)
    while shown and text_width(" ".join(shown), scale) > max_width:
        shown.pop(0)
    return ("... " if len(shown) < len(words) else "") + " ".join(shown)


def make_holistic():
    return mp_holistic.Holistic(model_complexity=POSE_MODEL, min_detection_confidence=0.5,
                                min_tracking_confidence=0.5)


def track_frame(holistic, frame, track_size):
    """MediaPipe on a smaller copy of the frame (its points are 0-1, so the size doesn't change them)."""
    small = cv2.resize(frame, track_size, interpolation=cv2.INTER_AREA) if track_size else frame
    return holistic.process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))


class DirectSource:
    """Camera, then MediaPipe, one after the other: every frame waits for its tracking, so the
    video is only as fast as MediaPipe (~20 FPS). translate_fast.py runs them side by side."""
    tracking_fps = None

    def __init__(self, cap, track_size):
        self.cap, self.track_size = cap, track_size

    def __enter__(self):
        self.holistic = make_holistic()
        return self

    def __exit__(self, *exc):
        self.holistic.close()

    def read(self):
        """(mirrored frame, or None if the camera stopped; [(time, MediaPipe results), ...] since the last read)."""
        ok, frame = self.cap.read()
        if not ok:
            return None, []
        frame = cv2.flip(frame, 1)  # mirrored, exactly like record.py
        return frame, [(time.time(), track_frame(self.holistic, frame, self.track_size))]


def main(source_type=DirectSource):
    global CONFIDENCE
    parser = argparse.ArgumentParser(description="Live sign language translator.")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="model file (default models/sign_model.pt)")
    model_path = parser.parse_args().model
    if not model_path.exists():
        print(f"No model at {model_path}. Train one first:  python train.py")
        return
    model, ckpt = load_model(model_path)
    labels = ckpt["labels"]
    has_nothing = any(is_transition_class(w) for w in labels)
    trained = ckpt.get("info", {}).get("trained", "?")
    print(f"Loaded {model_path}: {len(labels)} words, trained {trained}.")
    if FRAMES != FRAMES_PER_CLIP:
        print(f"Warning: the model uses {FRAMES} frames but record.py records {FRAMES_PER_CLIP}.")
    if not has_nothing:
        print("Note: this model has no 'nothing' class, so it will guess a word even when you are\n"
              "      not signing. Record 'nothing' clips and retrain for much better results.")
    torch.set_num_threads(2)

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
    if not cap.isOpened():
        print(f"Could not open camera {CAMERA_INDEX}. Change CAMERA_INDEX at the top of record.py.")
        return
    cam_w, cam_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    track_size = (TRACK_WIDTH, round(cam_h * TRACK_WIDTH / cam_w)) if 0 < TRACK_WIDTH < cam_w else None
    print(f"Camera {cam_w}x{cam_h} at {cap.get(cv2.CAP_PROP_FPS):.0f} FPS, tracking at "
          f"{'%dx%d' % track_size if track_size else 'full size'}, body model {POSE_MODEL}, "
          f"sign model every {PREDICT_EVERY} tracked frame(s).")
    print("Click the video window. S switches sentence / single word, X removes a word, C clears, Q quits.")

    buffer = deque()                  # (time, features, has_hand) for the last RECORD_SECONDS
    sentence = Sentence(labels)
    probs = None                      # latest prediction
    candidate, candidate_since = None, 0.0
    blocked = None                    # word just added; not again until there is a break
    last_sure = 0.0                   # last time the model was confident about a word
    flash, flash_until = "", 0.0      # word just added, shown big for a moment
    paused, show_top, display = False, True, DISPLAY
    fps, last_frame = 0.0, 0.0
    results = None                    # latest MediaPipe results, drawn on the video
    since_predict = 0                 # tracked frames since the sign model was last asked

    with source_type(cap, track_size) as source:
        while True:
            frame, tracked = source.read()
            if frame is None:
                print("Camera stopped giving frames.")
                break
            now = time.time()
            if last_frame:
                current = 1.0 / max(now - last_frame, 1e-6)
                fps = current if fps == 0 else 0.9 * fps + 0.1 * current
            last_frame = now

            for t, results in tracked:
                features, has_hand = extract_features(results)
                buffer.append((t, features, has_hand))
            since_predict += len(tracked)
            if results is not None:
                mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
                mp_draw.draw_landmarks(frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
                mp_draw.draw_landmarks(frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

            # ---- keep the last 2 s and ask the model ----
            while buffer and now - buffer[0][0] > RECORD_SECONDS:
                buffer.popleft()
            full = len(buffer) > 1 and now - buffer[0][0] >= 0.9 * RECORD_SECONDS
            hands = np.mean([b[2] for b in buffer]) if buffer else 0.0
            status = ""
            if paused:
                probs, candidate, status = None, None, "PAUSED (SPACE to resume)"
            elif not full:
                probs, candidate, status = None, None, "Starting..."
            elif hands < MIN_HAND_RATIO:
                probs, candidate, blocked, status = None, None, None, "No hands - waiting for a sign"
            else:
                if probs is None or since_predict >= PREDICT_EVERY:  # in between, keep the last guess
                    since_predict = 0
                    clip = resample_clip([b[1] for b in buffer], [b[0] for b in buffer])
                    probs = apply_preferences(predict(model, clip), labels)
                best = int(np.argmax(probs))
                word, p = labels[best], float(probs[best])
                if is_transition_class(word):          # resting / between signs
                    candidate, blocked = None, None
                elif p < CONFIDENCE:                   # not sure
                    candidate = None
                    if now - last_sure >= RELEASE_SECONDS:
                        blocked = None
                else:                                  # sure about a word
                    last_sure = now
                    if word != candidate:              # a new word on top: start timing it
                        candidate, candidate_since = word, now
                if candidate is not None and candidate != blocked and now - candidate_since >= HOLD_SECONDS:
                    added = sentence.add(word, now)
                    blocked = word
                    if added:
                        flash, flash_until = added, now + 1.0
                        print(f"+ {added}      sentence: {sentence.text()}")

            # ---- draw ----
            H, W = frame.shape[:2]
            if probs is not None:
                order = np.argsort(probs)[::-1][:TOP_N]
                top_word, top_p = labels[order[0]], float(probs[order[0]])
                color = (0, 255, 0) if top_p >= CONFIDENCE else (0, 200, 255)
                put_text(frame, f"{top_word}  {top_p:.0%}", (10, 40), 1.1, color, 3)
                if candidate is not None and candidate != blocked:  # filling up until the word is added
                    done = min(1.0, (now - candidate_since) / HOLD_SECONDS)
                    cv2.rectangle(frame, (10, 52), (10 + int(200 * done), 58), (0, 255, 0), -1)
                if show_top:
                    for k, i in enumerate(order[1:], start=1):
                        y = 52 + 28 * k
                        cv2.rectangle(frame, (10, y - 14), (10 + int(120 * probs[i]), y - 4), (160, 160, 160), -1)
                        put_text(frame, f"{labels[i]}  {probs[i]:.0%}", (140, y), 0.55, (220, 220, 220))
            else:
                put_text(frame, status, (10, 40), 0.7, (0, 200, 255))
            words = [item["text"] for item in sentence.items]
            if display == "sentence":
                if now < flash_until:  # the word just added, big in the middle for a moment
                    w = text_width(flash, 1.8)
                    put_text(frame, flash, (int((W - w) / 2), H // 2), 1.8, (0, 255, 0), 4)
                cv2.rectangle(frame, (0, H - 72), (W, H), (0, 0, 0), -1)
                put_text(frame, fit_line(words, 0.9, W - 20) or "(signs will appear here)", (10, H - 34), 0.9,
                         (255, 255, 255) if words else (140, 140, 140))
            else:  # word: only the latest word, big; green while it is new
                cv2.rectangle(frame, (0, H - 100), (W, H), (0, 0, 0), -1)
                latest = words[-1] if words else "(sign a word)"
                scale = 1.6 if words else 0.9
                w = text_width(latest, scale)
                color = (0, 255, 0) if now < flash_until else ((255, 255, 255) if words else (140, 140, 140))
                put_text(frame, latest, (max(10, int((W - w) / 2)), H - 34), scale, color, 3)
            put_text(frame, f"S {'single word' if display == 'sentence' else 'sentence'} | X undo | C clear | "
                            f"T guesses | +/- confidence {CONFIDENCE:.0%} | Q quit", (10, H - 10), 0.42,
                     (200, 200, 200))
            if fps:
                put_text(frame, f"{fps:.0f} FPS", (W - 75, 25), 0.5)
            if source.tracking_fps:
                put_text(frame, f"track {source.tracking_fps:.0f}", (W - 85, 45), 0.45, (200, 200, 200))

            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 255:
                continue
            ch = chr(key).lower()
            if ch == "q" or key == 27:
                break
            elif key == 8 or ch == "x":
                sentence.remove_last()
            elif ch == "c":
                sentence.clear()
            elif ch == "t":
                show_top = not show_top
            elif ch == "s":
                display = "word" if display == "sentence" else "sentence"
            elif ch in "+=":
                CONFIDENCE = min(0.95, round(CONFIDENCE + 0.05, 2))
            elif ch in "-_":
                CONFIDENCE = max(0.30, round(CONFIDENCE - 0.05, 2))
            elif ch == " ":
                paused = not paused
                buffer.clear()

    cap.release()
    cv2.destroyAllWindows()
    if sentence.items:
        print(f"\nSentence: {sentence.text()}")


if __name__ == "__main__":
    main()
