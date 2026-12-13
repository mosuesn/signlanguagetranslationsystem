"""
extract_video.py - make training clips from a video of someone signing.

Use this for signs you can't perform yourself. You scrub through the video, mark where
a sign starts and ends, type the word, and it saves a clip in EXACTLY the same format as
record.py:  data/<word>/<word>_video_<number>.npy  with shape (FRAMES_PER_CLIP, 177),
plus data/<word>/info.json. The training code treats these like your own recordings.

Run:   python extract_video.py "C:\\path\\to\\signs.mp4"
       (or run it without a path and paste the path when asked)

How the video is made to match your webcam clips:
  * Frames are padded with black bars to 4:3 and resized to 640x480 (your webcam's shape),
    so hand shapes aren't stretched differently from your own recordings.
  * MIRROR (on by default) flips the video like record.py flips your webcam. Rule: pick
    the setting where the signer's main hand is on the SAME side of the window as your
    main hand is in record.py (usually: signer's right hand on the right).
  * The sign you mark is resampled to 30 fps. If it is shorter than the clip length it is
    centred and padded by holding the first/last frame; if it is longer it is sped up to fit.
  * Next to each clip it saves <clip>.source.json (which video and which part), so
    augment_video.py can later make many scenario versions of it.

Controls (click the video window first; switch your keyboard to English):
    SPACE  play / pause            A / D  back / forward 1 frame
    J / L  back / forward 1 second the slider at the top jumps anywhere
    I      mark the START of a sign (in)
    O      mark the END of a sign (out)
    P      preview the marked part
    S      save the marked part as a clip (type the word in the terminal)
    F      mirror on / off         U  undo the last saved clip
    Q / ESC  quit
"""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from record import (
    DATA_DIR, FRAMES_PER_CLIP, ask_uses_body, clip_count, extract_features,
    mp_draw, mp_holistic, put_text, save_clip, slug,
)

# ---------------- settings you can change ----------------
TARGET_FPS = 30                 # frame rate of your webcam recordings
CAMERA_SIZE = (640, 480)        # your webcam's width x height in record.py
WINDOW = "Video sign extractor"
# ---------------------------------------------------------

CLIP_SECONDS = FRAMES_PER_CLIP / TARGET_FPS


def to_camera_shape(frame, mirror):
    """Pad to the webcam's aspect ratio (no cropping), resize to its size, optionally mirror."""
    cam_w, cam_h = CAMERA_SIZE
    h, w = frame.shape[:2]
    if w * cam_h > h * cam_w:       # wider than 4:3 -> bars top and bottom
        pad = round(w * cam_h / cam_w) - h
        frame = cv2.copyMakeBorder(frame, pad // 2, pad - pad // 2, 0, 0, cv2.BORDER_CONSTANT)
    elif w * cam_h < h * cam_w:     # taller (e.g. phone video) -> bars left and right
        pad = round(h * cam_w / cam_h) - w
        frame = cv2.copyMakeBorder(frame, 0, 0, pad // 2, pad - pad // 2, cv2.BORDER_CONSTANT)
    frame = cv2.resize(frame, CAMERA_SIZE, interpolation=cv2.INTER_AREA)
    return cv2.flip(frame, 1) if mirror else frame


class VideoReader:
    """Reads frame i, reading on without seeking when frames are asked for in order."""

    def __init__(self, path):
        self.cap = cv2.VideoCapture(str(path))
        self.next_index = 0
        self.cached_index, self.cached = -1, None

    def get(self, i):
        if i == self.cached_index:
            return self.cached
        if i != self.next_index:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = self.cap.read()
        self.next_index = i + 1
        self.cached_index, self.cached = i, (frame if ok else None)
        return self.cached

    def release(self):
        self.cap.release()


def extract_segment(path, start, end, mirror):
    """Run MediaPipe over video frames start..end (inclusive) with a fresh tracker.

    Returns a list of 177-number feature vectors and a list of has_hand flags.
    """
    reader = VideoReader(path)
    feats, hands = [], []
    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        for i in range(start, end + 1):
            frame = reader.get(i)
            if frame is None:
                break
            image = to_camera_shape(frame, mirror)
            f, has_hand = extract_features(holistic.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
            feats.append(f)
            hands.append(has_hand)
    reader.release()
    return feats, hands


def make_clip(feats, hands, video_fps):
    """Turn per-video-frame features into exactly FRAMES_PER_CLIP frames at TARGET_FPS.

    Returns (frames, hand_frames, note).
    """
    n = len(feats)
    wanted = max(1, round(n * TARGET_FPS / video_fps))   # length of the sign at 30 fps
    if wanted > FRAMES_PER_CLIP:
        picks = np.linspace(0, n - 1, FRAMES_PER_CLIP).round().astype(int)
        note = f"sign is {n / video_fps:.1f} s, sped up to fit {CLIP_SECONDS:.1f} s"
    else:
        picks = (np.arange(wanted) * video_fps / TARGET_FPS).round().astype(int).clip(0, n - 1)
        before = (FRAMES_PER_CLIP - wanted) // 2
        after = FRAMES_PER_CLIP - wanted - before
        picks = np.concatenate([[picks[0]] * before, picks, [picks[-1]] * after]).astype(int)
        note = f"sign is {n / video_fps:.1f} s, padded to {CLIP_SECONDS:.1f} s"
    frames = [feats[i] for i in picks]
    hand_frames = sum(hands[i] for i in picks)
    return frames, hand_frames, note


def source_path(clip_path):
    """data/<word>/<clip>.npy -> data/<word>/<clip>.source.json"""
    return Path(clip_path).with_suffix(".source.json")


def save_source(clip_path, video_path, start, end, fps, mirror, word, uses_body):
    """Remember which video and which frames a clip came from, for augment_video.py."""
    info = {"video": str(Path(video_path).resolve()), "start_frame": int(start), "end_frame": int(end),
            "fps": float(fps), "mirror": bool(mirror), "word": word, "uses_body": bool(uses_body)}
    source_path(clip_path).write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")


def ask_clip_word(last_word, last_uses_body):
    """Ask which word the marked sign is. Enter reuses the last word. Returns (None, None) to cancel."""
    reuse = f"Enter = '{last_word}', " if last_word else ""
    while True:
        word = input(f"\nWord for this clip ({reuse}c = cancel): ").strip().lower()
        if word == "c":
            return None, None
        if not word and last_word:
            return last_word, last_uses_body
        if slug(word):
            return word, ask_uses_body(word)
        print("Please type a word (letters or numbers).")


def fmt_time(seconds):
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def ask_video_path():
    if len(sys.argv) > 1:
        return Path(sys.argv[1].strip().strip('"'))
    return Path(input("Path to the video file: ").strip().strip('"'))


def main():
    path = ask_video_path()
    if not path.is_file():
        print(f"Video not found: {path}")
        return
    reader = VideoReader(path)
    fps = reader.cap.get(cv2.CAP_PROP_FPS) or TARGET_FPS
    total = int(reader.cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not reader.cap.isOpened() or total <= 0 or reader.get(0) is None:
        print(f"Could not read the video: {path}")
        return
    w = int(reader.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(reader.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Opened {path.name}: {w}x{h}, {fps:.1f} fps, {total} frames ({fmt_time(total / fps)})")
    print(f"Clips are {FRAMES_PER_CLIP} frames = {CLIP_SECONDS:.1f} s. Click the video window to use the keys.")

    cur, playing, preview_end = 0, False, None
    start = end = None
    mirror = True
    last_word, last_uses_body = None, False
    saved_stack = []
    message, message_until = "Find a sign, press I at its start and O at its end, then S.", float("inf")
    shown_index, shown_mirror, base = None, None, None
    seek = {"to": None}

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 960, 760)
    cv2.createTrackbar("frame", WINDOW, 0, max(1, total - 1), lambda v: seek.update(to=v))

    def say(text, seconds=4):
        nonlocal message, message_until
        message, message_until = text, time.time() + seconds
        print(text)

    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while True:
            if seek["to"] is not None:
                if seek["to"] != cur:
                    cur, playing, preview_end = seek["to"], False, None
                seek["to"] = None

            # ---- get and analyse the current frame (only when it changed) ----
            if cur != shown_index or mirror != shown_mirror:
                frame = reader.get(cur)
                if frame is None:  # frame count in the file was too high
                    total = max(1, cur)
                    cur, playing = total - 1, False
                    continue
                base = to_camera_shape(frame, mirror)
                results = holistic.process(cv2.cvtColor(base, cv2.COLOR_BGR2RGB))
                mp_draw.draw_landmarks(base, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
                mp_draw.draw_landmarks(base, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
                mp_draw.draw_landmarks(base, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
                shown_index, shown_mirror = cur, mirror
                cv2.setTrackbarPos("frame", WINDOW, cur)

            # ---- overlay ----
            img = base.copy()
            H, W = img.shape[:2]
            inside = start is not None and end is not None and start <= cur <= end
            if inside:
                cv2.rectangle(img, (0, 0), (W - 1, H - 1), (0, 200, 0), 6)
            put_text(img, f"{fmt_time(cur / fps)} / {fmt_time(total / fps)}   "
                          f"{'PLAY' if playing else 'PAUSED'}   mirror {'ON' if mirror else 'OFF'}",
                     (10, 28), 0.6)
            put_text(img, f"Last word: {last_word or '-'}", (10, 56), 0.6, (0, 255, 255))
            s_txt = fmt_time(start / fps) if start is not None else "-"
            e_txt = fmt_time(end / fps) if end is not None else "-"
            mark = f"Start (I): {s_txt}   End (O): {e_txt}"
            color = (255, 255, 255)
            if start is not None and end is not None:
                length = (end - start + 1) / fps
                if end < start:
                    mark += "   end is before start!"
                    color = (0, 0, 255)
                else:
                    mark += f"   length {length:.1f} s"
                    color = (0, 255, 0) if length <= CLIP_SECONDS else (0, 165, 255)
                    if length > CLIP_SECONDS:
                        mark += " (will be sped up)"
            put_text(img, mark, (10, 84), 0.6, color)

            # timeline: grey = whole video, green = marked part, white line = current frame
            y0, y1 = H - 52, H - 44
            cv2.rectangle(img, (10, y0), (W - 10, y1), (80, 80, 80), -1)
            to_x = lambda i: int(10 + (W - 20) * i / max(1, total - 1))  # noqa: E731
            if start is not None:
                cv2.rectangle(img, (to_x(start), y0), (to_x(end if end is not None and end >= start else start), y1),
                              (0, 200, 0), -1)
            cv2.line(img, (to_x(cur), y0 - 4), (to_x(cur), y1 + 4), (255, 255, 255), 2)

            if time.time() < message_until:
                put_text(img, message, (10, H - 62), 0.55, (0, 255, 0))
            put_text(img, "SPACE play | A/D frame | J/L 1 s | I start | O end | P preview", (10, H - 24), 0.5)
            put_text(img, "S save | F mirror | U undo | Q quit", (10, H - 6), 0.5)
            cv2.imshow(WINDOW, img)

            # ---- keys ----
            key = cv2.waitKey(max(1, int(1000 / fps)) if playing else 30) & 0xFF
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break  # window closed with the X button
            if playing:
                stop_at = preview_end if preview_end is not None else total - 1
                if cur >= stop_at:
                    playing, preview_end = False, None
                else:
                    cur += 1

            if key in (ord("q"), 27):
                break
            elif key == ord(" "):
                playing, preview_end = not playing, None
            elif key == ord("d"):
                cur, playing = min(total - 1, cur + 1), False
            elif key == ord("a"):
                cur, playing = max(0, cur - 1), False
            elif key == ord("l"):
                cur = min(total - 1, cur + round(fps))
            elif key == ord("j"):
                cur = max(0, cur - round(fps))
            elif key == ord("i"):
                start = cur
                if end is not None and end < start:
                    end = None
                say(f"Start marked at {fmt_time(cur / fps)}", 2)
            elif key == ord("o"):
                end = cur
                say(f"End marked at {fmt_time(cur / fps)}", 2)
            elif key == ord("f"):
                mirror = not mirror
                say(f"Mirror {'ON' if mirror else 'OFF'}", 2)
            elif key == ord("p"):
                if start is not None and end is not None and end >= start:
                    cur, playing, preview_end = start, True, end
                else:
                    say("Mark a start (I) and an end (O) first.")
            elif key == ord("u"):
                if saved_stack:
                    last = saved_stack.pop()
                    last.unlink(missing_ok=True)
                    source_path(last).unlink(missing_ok=True)
                    say(f"Deleted {last.name}")
                else:
                    say("Nothing to undo this session.")
            elif key == ord("s"):
                if start is None or end is None or end < start:
                    say("Mark a start (I) and an end (O) first.")
                    continue
                playing, preview_end = False, None
                put_text(img, "Type the word in the terminal...", (10, H // 2), 0.8, (0, 200, 255))
                cv2.imshow(WINDOW, img)
                cv2.waitKey(1)
                word, uses_body = ask_clip_word(last_word, last_uses_body)
                if word is None:
                    say("Cancelled.")
                    continue
                put_text(img, "Extracting landmarks...", (10, H // 2 + 40), 0.8, (0, 200, 255))
                cv2.imshow(WINDOW, img)
                cv2.waitKey(1)
                feats, hands = extract_segment(path, start, end, mirror)
                if not feats:
                    say("Could not read those frames from the video.")
                    continue
                frames, hand_frames, note = make_clip(feats, hands, fps)
                saved, msg = save_clip(word, uses_body, "video", frames, hand_frames)
                last_word, last_uses_body = word, uses_body
                if saved:
                    save_source(saved, path, start, end, fps, mirror, word, uses_body)
                    saved_stack.append(saved)
                    start = end = None
                    say(f"{msg} ({note}). '{word}' now has {clip_count(word)} clips.", 5)
                else:
                    say(msg, 5)

    reader.release()
    cv2.destroyAllWindows()
    print(f"Done. Clips are in {DATA_DIR.resolve()}")


if __name__ == "__main__":
    main()