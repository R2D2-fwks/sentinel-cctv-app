"""
Alert & Event Manager
Records detection events, triggers alerts, and optionally saves flagged clips.
"""
import os
import cv2
import time
import json
import logging
import threading
from collections import deque
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Callable
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class Event:
    event_id: str
    stream_id: str
    track_id: int
    action: str
    confidence: float
    timestamp: float
    is_alert: bool
    clip_path: Optional[str] = None
    thumbnail_path: Optional[str] = None

    @property
    def datetime_str(self) -> str:
        return datetime.fromtimestamp(self.timestamp).strftime("%Y-%m-%d %H:%M:%S")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["datetime"] = self.datetime_str
        return d


class AlertManager:
    """
    Tracks per-person action history, fires alerts for flagged actions,
    and saves short video clips around alert moments.
    """

    def __init__(
        self,
        alert_actions: set,
        clips_dir: str = "/tmp/cctv_clips",
        clip_duration_sec: float = 10.0,
        cooldown_sec: float = 30.0,
        on_alert: Optional[Callable[[Event], None]] = None,
    ):
        self.alert_actions = alert_actions
        self.clips_dir = clips_dir
        self.clip_duration_sec = clip_duration_sec
        self.cooldown_sec = cooldown_sec
        self.on_alert = on_alert  # callback e.g. send webhook / email

        os.makedirs(clips_dir, exist_ok=True)

        self._events: deque = deque(maxlen=1000)
        self._last_alert: Dict[str, float] = {}  # key: f"{stream_id}_{action}"
        self._clip_buffers: Dict[str, deque] = {}  # stream_id → frame buffer
        self._lock = threading.Lock()
        self._event_counter = 0

    # ── Frame buffer (for clip saving) ────────────────────────────────────

    def buffer_frame(self, stream_id: str, frame, fps: float = 25.0):
        """Call this every frame to keep a rolling buffer for clip export."""
        key = stream_id
        max_frames = int(fps * (self.clip_duration_sec + 5))
        if key not in self._clip_buffers:
            self._clip_buffers[key] = deque(maxlen=max_frames)
        self._clip_buffers[key].append((frame, fps))

    # ── Alert processing ──────────────────────────────────────────────────

    def process_action(
        self,
        stream_id: str,
        track_id: int,
        action: str,
        confidence: float,
        frame=None,
    ) -> Optional[Event]:
        """
        Call this with each recognized action.
        Returns an Event if an alert was triggered, else None.
        """
        is_alert = action in self.alert_actions
        cooldown_key = f"{stream_id}_{action}"
        now = time.time()

        # Deduplicate: only fire if outside cooldown window
        if is_alert:
            with self._lock:
                last = self._last_alert.get(cooldown_key, 0)
                if now - last < self.cooldown_sec:
                    is_alert = False  # still in cooldown
                else:
                    self._last_alert[cooldown_key] = now

        with self._lock:
            self._event_counter += 1
            event_id = f"evt_{self._event_counter:06d}"

        event = Event(
            event_id=event_id,
            stream_id=stream_id,
            track_id=track_id,
            action=action,
            confidence=confidence,
            timestamp=now,
            is_alert=is_alert,
        )

        # Save thumbnail
        if frame is not None and is_alert:
            thumb_path = os.path.join(
                self.clips_dir, f"{event_id}_thumb.jpg"
            )
            cv2.imwrite(thumb_path, frame)
            event.thumbnail_path = thumb_path

        # Save clip asynchronously
        if is_alert:
            t = threading.Thread(
                target=self._save_clip,
                args=(event, stream_id),
                daemon=True,
            )
            t.start()

            if self.on_alert:
                try:
                    self.on_alert(event)
                except Exception as e:
                    logger.warning(f"Alert callback error: {e}")

        with self._lock:
            self._events.append(event)

        return event if is_alert else None

    def _save_clip(self, event: Event, stream_id: str):
        """Write buffered frames to an MP4 clip file."""
        buf = self._clip_buffers.get(stream_id)
        if not buf:
            return

        frames = list(buf)
        if not frames:
            return

        clip_path = os.path.join(self.clips_dir, f"{event.event_id}_clip.mp4")
        sample_frame, fps = frames[0]
        h, w = sample_frame.shape[:2]

        out = cv2.VideoWriter(
            clip_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (w, h),
        )
        for frame, _ in frames:
            out.write(frame)
        out.release()

        event.clip_path = clip_path
        logger.info(f"Saved alert clip: {clip_path}")

    # ── Query ──────────────────────────────────────────────────────────────

    def get_recent_events(self, limit: int = 50, alerts_only: bool = False) -> List[dict]:
        with self._lock:
            events = list(self._events)
        if alerts_only:
            events = [e for e in events if e.is_alert]
        return [e.to_dict() for e in events[-limit:]]

    def get_stats(self) -> dict:
        with self._lock:
            events = list(self._events)
        total = len(events)
        alerts = sum(1 for e in events if e.is_alert)
        action_counts: Dict[str, int] = {}
        for e in events:
            action_counts[e.action] = action_counts.get(e.action, 0) + 1
        return {
            "total_events": total,
            "total_alerts": alerts,
            "action_breakdown": action_counts,
        }
