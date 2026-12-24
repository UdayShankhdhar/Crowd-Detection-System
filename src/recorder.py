"""
Video incident recorder.
Maintains a rolling buffer of JPEG-compressed frames and saves video clips
when a Danger or Critical alert triggers (low-RAM safe for cloud hosting).
"""

import collections
import os
import time
import cv2
import numpy as np

from config.settings import RECORDING_DIR


class IncidentRecorder:
    def __init__(self, fps: int = 15, pre_seconds: int = 5, post_seconds: int = 15):
        self.fps = max(1, min(int(fps), 15))
        self.pre_seconds = min(pre_seconds, 5)
        self.post_seconds = min(post_seconds, 20)
        # Store JPEG-encoded bytes instead of raw NumPy arrays (~25 KB vs ~2.7 MB per frame)
        self.buffer = collections.deque(maxlen=self.fps * self.pre_seconds)
        self.recording = False
        self.frames_to_record = 0
        self.frames_recorded = 0
        self._writer = None
        self._filename = None
        self._frame_size = None
        os.makedirs(RECORDING_DIR, exist_ok=True)

    def update(self, frame: np.ndarray) -> None:
        """Compress frame to JPEG in RAM and handle active recording."""
        if frame is None:
            return

        if self._frame_size is None:
            h, w = frame.shape[:2]
            self._frame_size = (w, h)

        ok, enc = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        if ok:
            self.buffer.append(enc.tobytes())

        if self.recording:
            if self._writer and self.frames_recorded < self.frames_to_record:
                self._writer.write(frame)
                self.frames_recorded += 1
            else:
                self._stop_recording()

    def trigger(self, alert_level: str, metrics=None) -> None:
        """Begin saving to disk when a DANGER or CRITICAL trigger occurs."""
        if alert_level not in ("DANGER", "CRITICAL"):
            return

        if self.recording:
            self.frames_to_record = self.fps * self.post_seconds
            self.frames_recorded = 0
            return

        if not self.buffer or self._frame_size is None:
            return

        self.recording = True
        self.frames_to_record = self.fps * self.post_seconds
        self.frames_recorded = 0

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        self._filename = os.path.join(
            RECORDING_DIR, f"incident_{timestamp}_{alert_level}.mp4"
        )

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(
            self._filename, fourcc, self.fps, self._frame_size
        )

        # Decode JPEG pre-buffer directly into the video writer
        for jpg_bytes in list(self.buffer):
            arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
            decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if decoded is not None:
                self._writer.write(decoded)

        print(
            f"[Recorder] Triggered {alert_level}. Recording to {self._filename}..."
        )

    def _stop_recording(self) -> None:
        self.recording = False
        if self._writer:
            self._writer.release()
            self._writer = None
            print(f"[Recorder] Recording saved: {self._filename}")

    def close(self) -> None:
        self._stop_recording()
        self.buffer.clear()
