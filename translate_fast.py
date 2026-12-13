"""
translate_fast.py - the live translator with smooth video.

    python translate_fast.py

Same as translate.py (same model, settings, keys, number and hello/sorry rules), but the
camera and MediaPipe each run in their own thread.

In translate.py every frame waits for MediaPipe (~40-50 ms), so the video only reaches ~20 FPS.
Here the window shows every camera frame (up to CAMERA_FPS in translate.py, usually 30), while
MediaPipe tracks the newest frame in the background as fast as it can. That is ~20 times a
second, about the rate your clips were recorded at, so recognition works the same.
The skeleton drawn on the video can be a frame or two behind your hands.

Top right: FPS = the video, "track" = how many frames per second MediaPipe manages.
"""

import threading
import time

import cv2

import translate
from translate import make_holistic, track_frame


class ThreadedSource:
    """Camera thread: keeps the newest frame. Tracker thread: MediaPipe on the newest frame.
    read() hands the main loop every new frame plus whatever was tracked since the last read."""
    tracking_fps = None

    def __init__(self, cap, track_size):
        self.cap, self.track_size = cap, track_size
        self.changed = threading.Condition()   # guards everything below
        self.frame, self.frame_time, self.seq, self.shown = None, 0.0, 0, 0
        self.tracked = []                      # (time, results) not handed out yet
        self.running, self.camera_failed, self.error = True, False, None
        self.threads = [threading.Thread(target=self._camera, daemon=True),
                        threading.Thread(target=self._tracker, daemon=True)]

    def __enter__(self):
        for thread in self.threads:
            thread.start()
        return self

    def __exit__(self, *exc):
        with self.changed:
            self.running = False
            self.changed.notify_all()
        for thread in self.threads:
            thread.join(timeout=2)

    def _camera(self):
        while self.running:
            ok, frame = self.cap.read()
            frame = cv2.flip(frame, 1) if ok else None  # mirrored, exactly like record.py
            with self.changed:
                if ok:
                    self.frame, self.frame_time, self.seq = frame, time.time(), self.seq + 1
                else:
                    self.camera_failed = True
                self.changed.notify_all()
            if not ok:
                return

    def _tracker(self):
        try:
            with make_holistic() as holistic:
                done, last = 0, 0.0
                while True:
                    with self.changed:
                        while self.running and not self.camera_failed and self.seq == done:
                            self.changed.wait()
                        if not self.running or self.camera_failed:
                            return
                        frame, t, done = self.frame, self.frame_time, self.seq
                    results = track_frame(holistic, frame, self.track_size)
                    now = time.time()
                    with self.changed:
                        self.tracked.append((t, results))
                        if last:
                            rate = 1.0 / max(now - last, 1e-6)
                            self.tracking_fps = rate if self.tracking_fps is None else 0.9 * self.tracking_fps + 0.1 * rate
                    last = now
        except Exception as e:  # shown by read() in the main thread
            with self.changed:
                self.error = e
                self.changed.notify_all()

    def read(self):
        """Waits for the next camera frame. Same answer as translate.DirectSource.read()."""
        with self.changed:
            while self.seq == self.shown and not self.camera_failed and self.error is None:
                self.changed.wait(timeout=1.0)
            if self.error is not None:
                raise RuntimeError("MediaPipe tracking stopped") from self.error
            if self.seq == self.shown:  # camera stopped and no new frame left
                return None, []
            self.shown = self.seq
            frame = self.frame.copy()   # the window draws on its own copy, MediaPipe may still be reading this one
            tracked, self.tracked = self.tracked, []
        return frame, tracked


if __name__ == "__main__":
    translate.main(source_type=ThreadedSource)
