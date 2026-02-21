"""
Core Processing Pipeline
Ties together: stream → detect → recognize → alert → annotated MJPEG output
"""
import cv2
import time
import threading
import logging
import numpy as np
from typing import Dict, Optional, Generator
from collections import defaultdict

from detector import PersonDetector, Detection
from action_recognizer import create_action_recognizer, ActionResult
from stream_handler import VideoStream, StreamFrame
from alert_manager import AlertManager, Event
import config

logger = logging.getLogger(__name__)


class Pipeline:
    """
    Processes a single VideoStream end-to-end.
    Thread-safe — can be polled for the latest annotated frame.
    """

    def __init__(
        self,
        stream: VideoStream,
        alert_manager: AlertManager,
        action_backend: Optional[str] = None,
    ):
        self.stream = stream
        self.alert_manager = alert_manager

        self._detector = PersonDetector(
            model_path=config.YOLO_MODEL,
            confidence=config.CONFIDENCE_THRESHOLD,
        )
        self._recognizer = create_action_recognizer(action_backend)

        # track_id → latest ActionResult
        self._actions: Dict[int, ActionResult] = {}
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_detections: list = []
        self._latest_alerts: list = []
        self._frame_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # ── Lifecycle ────────────────────────────────────────────────────────

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)

    # ── Latest state ─────────────────────────────────────────────────────

    def get_latest_frame(self) -> Optional[np.ndarray]:
        with self._frame_lock:
            return self._latest_frame.copy() if self._latest_frame is not None else None

    def get_state(self) -> dict:
        with self._frame_lock:
            return {
                "stream_id": self.stream.stream_id,
                "detections": len(self._latest_detections),
                "actions": {
                    str(tid): {"label": ar.label, "confidence": ar.confidence}
                    for tid, ar in self._actions.items()
                },
                "recent_alerts": self._latest_alerts[-5:],
            }

    # ── Main loop ────────────────────────────────────────────────────────

    def _run(self):
        logger.info(f"Pipeline started for stream: {self.stream.stream_id}")
        fps = self.stream.info.fps if self.stream.info else 25.0

        for sf in self.stream.frames():
            if self._stop_event.is_set():
                break

            self._process_frame(sf, fps)

        logger.info(f"Pipeline stopped for stream: {self.stream.stream_id}")

    def _process_frame(self, sf: StreamFrame, fps: float):
        frame = sf.frame

        # 1. Buffer raw frame for clip saving
        self.alert_manager.buffer_frame(self.stream.stream_id, frame, fps)

        # 2. Detect persons
        try:
            detections = self._detector.detect(frame, track=True)
        except Exception as e:
            logger.warning(f"Detection error: {e}")
            detections = []

        # 3. Recognize actions for each person
        alerts_this_frame = []
        for det in detections:
            try:
                crop = det.crop(frame)
                if crop.size == 0:
                    continue
                result = self._recognizer.process(crop, det.track_id)
                self._actions[det.track_id] = result

                # 4. Alert check
                event = self.alert_manager.process_action(
                    stream_id=self.stream.stream_id,
                    track_id=det.track_id,
                    action=result.label,
                    confidence=result.confidence,
                    frame=frame,
                )
                if event:
                    alerts_this_frame.append(event.to_dict())

            except Exception as e:
                logger.warning(f"Action recognition error for track {det.track_id}: {e}")

        # 5. Annotate frame
        action_map = {tid: ar.label for tid, ar in self._actions.items()}
        annotated = self._detector.annotate_frame(
            frame,
            detections,
            actions=action_map,
            alert_actions=config.ALERT_ACTIONS,
        )

        # Overlay: stream info
        self._draw_overlay(annotated, sf)

        with self._frame_lock:
            self._latest_frame = annotated
            self._latest_detections = detections
            if alerts_this_frame:
                self._latest_alerts.extend(alerts_this_frame)
                self._latest_alerts = self._latest_alerts[-20:]  # keep last 20

    def _draw_overlay(self, frame: np.ndarray, sf: StreamFrame):
        h, w = frame.shape[:2]
        ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(sf.timestamp))
        sid = self.stream.stream_id

        # Timestamp top-right
        text = f"{sid} | {ts} | Frame #{sf.frame_number}"
        cv2.putText(frame, text, (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (200, 200, 200), 1, cv2.LINE_AA)

        # Live indicator
        if self.stream.info and self.stream.info.is_live:
            cv2.circle(frame, (w - 20, 20), 8, (0, 0, 255), -1)
            cv2.putText(frame, "LIVE", (w - 60, 25), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 0, 255), 1, cv2.LINE_AA)


# ─── Multi-pipeline manager ──────────────────────────────────────────────────

class PipelineManager:
    def __init__(self, alert_manager: AlertManager):
        self.alert_manager = alert_manager
        self._pipelines: Dict[str, Pipeline] = {}
        self._lock = threading.Lock()

    def add(self, stream: VideoStream, action_backend: Optional[str] = None) -> Pipeline:
        p = Pipeline(stream, self.alert_manager, action_backend)
        p.start()
        with self._lock:
            self._pipelines[stream.stream_id] = p
        return p

    def remove(self, stream_id: str):
        with self._lock:
            if stream_id in self._pipelines:
                self._pipelines[stream_id].stop()
                del self._pipelines[stream_id]

    def get(self, stream_id: str) -> Optional[Pipeline]:
        return self._pipelines.get(stream_id)

    def list_ids(self) -> list:
        return list(self._pipelines.keys())

    def stop_all(self):
        with self._lock:
            for p in self._pipelines.values():
                p.stop()
            self._pipelines.clear()


def jpeg_stream(pipeline: Pipeline, fps_cap: float = 15.0) -> Generator[bytes, None, None]:
    """
    Generator that yields MJPEG frames (for HTTP streaming).
    """
    interval = 1.0 / fps_cap
    while True:
        t0 = time.time()
        frame = pipeline.get_latest_frame()
        if frame is not None:
            _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + buf.tobytes()
                + b"\r\n"
            )
        elapsed = time.time() - t0
        sleep_time = max(0, interval - elapsed)
        time.sleep(sleep_time)
