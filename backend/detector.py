"""
Person Detection using YOLOv8
Detects people in frames and returns bounding boxes + confidence scores.
"""
import numpy as np
import cv2
from dataclasses import dataclass
from typing import List
import logging

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    track_id: int = -1  # assigned by tracker

    @property
    def width(self):
        return self.x2 - self.x1

    @property
    def height(self):
        return self.y2 - self.y1

    @property
    def center(self):
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    def crop(self, frame: np.ndarray, padding: int = 10) -> np.ndarray:
        h, w = frame.shape[:2]
        x1 = max(0, self.x1 - padding)
        y1 = max(0, self.y1 - padding)
        x2 = min(w, self.x2 + padding)
        y2 = min(h, self.y2 + padding)
        return frame[y1:y2, x1:x2]


class PersonDetector:
    """
    Wraps YOLOv8 for real-time person detection with optional tracking.
    Model is downloaded automatically from Ultralytics on first use.
    """

    PERSON_CLASS_ID = 0  # COCO class 0 = person

    def __init__(self, model_path: str = "yolov8n.pt", confidence: float = 0.5):
        self.confidence = confidence
        self._model = None
        self._model_path = model_path
        logger.info(f"PersonDetector initialised (model={model_path}, conf={confidence})")

    def _load_model(self):
        """Lazy-load to avoid slow startup."""
        if self._model is None:
            try:
                from ultralytics import YOLO
                self._model = YOLO(self._model_path)
                logger.info("YOLO model loaded successfully")
            except ImportError:
                raise ImportError(
                    "ultralytics not installed. Run: pip install ultralytics"
                )

    def detect(self, frame: np.ndarray, track: bool = True) -> List[Detection]:
        """
        Run person detection on a single frame.
        If track=True, uses YOLOv8 ByteTrack to assign consistent track IDs.
        """
        self._load_model()

        if track:
            results = self._model.track(
                frame,
                classes=[self.PERSON_CLASS_ID],
                conf=self.confidence,
                persist=True,
                verbose=False,
            )
        else:
            results = self._model(
                frame,
                classes=[self.PERSON_CLASS_ID],
                conf=self.confidence,
                verbose=False,
            )

        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for i, box in enumerate(boxes.xyxy):
                x1, y1, x2, y2 = map(int, box.tolist())
                conf = float(boxes.conf[i])
                track_id = int(boxes.id[i]) if (track and boxes.id is not None) else i
                detections.append(
                    Detection(x1=x1, y1=y1, x2=x2, y2=y2, confidence=conf, track_id=track_id)
                )

        return detections

    def annotate_frame(
        self,
        frame: np.ndarray,
        detections: List[Detection],
        actions: dict = None,  # {track_id: action_label}
        alert_actions: set = None,
    ) -> np.ndarray:
        """Draw bounding boxes + action labels on frame."""
        annotated = frame.copy()
        actions = actions or {}
        alert_actions = alert_actions or set()

        for det in detections:
            action = actions.get(det.track_id, "detecting...")
            is_alert = action in alert_actions

            color = (0, 0, 255) if is_alert else (0, 255, 120)
            thickness = 2

            # Bounding box
            cv2.rectangle(annotated, (det.x1, det.y1), (det.x2, det.y2), color, thickness)

            # Label background
            label = f"ID:{det.track_id} | {action} ({det.confidence:.0%})"
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(
                annotated,
                (det.x1, det.y1 - lh - 8),
                (det.x1 + lw + 4, det.y1),
                color,
                -1,
            )
            cv2.putText(
                annotated,
                label,
                (det.x1 + 2, det.y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )

            if is_alert:
                cv2.putText(
                    annotated,
                    "⚠ ALERT",
                    (det.x1, det.y2 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

        return annotated
