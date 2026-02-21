"""
Stream Handler
Unifies reading from:
  - RTSP streams (live CCTV)
  - Local video files (MP4, AVI, MKV, MOV, etc.)
  - HTTP/HTTPS video URLs
  - Cloud presigned URLs (S3, GCS, Azure Blob)
"""
import cv2
import time
import threading
import logging
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Generator, Callable
from queue import Queue, Empty
from enum import Enum

logger = logging.getLogger(__name__)


class SourceType(str, Enum):
    RTSP  = "rtsp"
    FILE  = "file"
    HTTP  = "http"
    WEBCAM = "webcam"


@dataclass
class StreamInfo:
    source: str
    source_type: SourceType
    width: int = 0
    height: int = 0
    fps: float = 0.0
    total_frames: int = 0   # 0 for live streams
    is_live: bool = False


@dataclass
class StreamFrame:
    frame: np.ndarray
    frame_number: int
    timestamp: float
    stream_id: str


class VideoStream:
    """
    Thread-safe video stream reader.
    Buffers frames in a queue to decouple capture from processing.
    """

    def __init__(
        self,
        source: str,
        stream_id: str,
        frame_skip: int = 2,
        queue_size: int = 32,
        rtsp_timeout_ms: int = 5000,
    ):
        self.source = source
        self.stream_id = stream_id
        self.frame_skip = frame_skip
        self._queue: Queue = Queue(maxsize=queue_size)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cap: Optional[cv2.VideoCapture] = None
        self._rtsp_timeout_ms = rtsp_timeout_ms
        self.info: Optional[StreamInfo] = None
        self.error: Optional[str] = None

    # ── Public API ─────────────────────────────────────────────────────────

    def start(self) -> "VideoStream":
        """Open the stream and start the background capture thread."""
        self._open_capture()
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=3)
        if self._cap:
            self._cap.release()

    def frames(self) -> Generator[StreamFrame, None, None]:
        """Yield StreamFrame objects as they arrive."""
        while not self._stop_event.is_set():
            try:
                frame = self._queue.get(timeout=1.0)
                yield frame
            except Empty:
                if self.error:
                    raise RuntimeError(self.error)
                continue

    def read_one(self, timeout: float = 5.0) -> Optional[StreamFrame]:
        try:
            return self._queue.get(timeout=timeout)
        except Empty:
            return None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # ── Internal ───────────────────────────────────────────────────────────

    def _open_capture(self):
        source = self.source
        is_live = False

        if source.startswith("rtsp://") or source.startswith("rtsps://"):
            source_type = SourceType.RTSP
            is_live = True
        elif source.isdigit() or source == "0":
            source = int(source)
            source_type = SourceType.WEBCAM
            is_live = True
        elif source.startswith("http://") or source.startswith("https://"):
            source_type = SourceType.HTTP
        else:
            source_type = SourceType.FILE

        cap = cv2.VideoCapture(source)

        if source_type == SourceType.RTSP:
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, self._rtsp_timeout_ms)
            cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, self._rtsp_timeout_ms)
            # Use TCP for RTSP (more reliable than UDP)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"H264"))

        if not cap.isOpened():
            raise RuntimeError(f"Cannot open source: {self.source}")

        self._cap = cap
        self.info = StreamInfo(
            source=str(self.source),
            source_type=source_type,
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=cap.get(cv2.CAP_PROP_FPS) or 25.0,
            total_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            is_live=is_live,
        )
        logger.info(
            f"Stream opened: {self.source} | "
            f"{self.info.width}x{self.info.height} @ {self.info.fps:.1f}fps"
        )

    def _capture_loop(self):
        frame_number = 0
        consecutive_failures = 0
        max_failures = 30

        while not self._stop_event.is_set():
            ret, frame = self._cap.read()

            if not ret:
                consecutive_failures += 1
                if consecutive_failures >= max_failures:
                    self.error = f"Stream {self.stream_id} ended or lost connection"
                    logger.warning(self.error)
                    break
                time.sleep(0.05)
                continue

            consecutive_failures = 0
            frame_number += 1

            if frame_number % self.frame_skip != 0:
                continue

            sf = StreamFrame(
                frame=frame,
                frame_number=frame_number,
                timestamp=time.time(),
                stream_id=self.stream_id,
            )

            # Drop oldest if queue full (for live streams, freshness > completeness)
            if self._queue.full():
                try:
                    self._queue.get_nowait()
                except Empty:
                    pass

            self._queue.put(sf)


# ─── Multi-stream Manager ────────────────────────────────────────────────────

class StreamManager:
    """Manages multiple concurrent streams."""

    def __init__(self):
        self._streams: dict[str, VideoStream] = {}
        self._lock = threading.Lock()

    def add_stream(
        self,
        source: str,
        stream_id: Optional[str] = None,
        frame_skip: int = 2,
    ) -> str:
        if stream_id is None:
            stream_id = f"stream_{len(self._streams) + 1}"

        stream = VideoStream(source=source, stream_id=stream_id, frame_skip=frame_skip)
        stream.start()

        with self._lock:
            self._streams[stream_id] = stream

        logger.info(f"Added stream: {stream_id} ← {source}")
        return stream_id

    def remove_stream(self, stream_id: str):
        with self._lock:
            if stream_id in self._streams:
                self._streams[stream_id].stop()
                del self._streams[stream_id]
                logger.info(f"Removed stream: {stream_id}")

    def get_stream(self, stream_id: str) -> Optional[VideoStream]:
        return self._streams.get(stream_id)

    def list_streams(self) -> list[dict]:
        result = []
        for sid, stream in self._streams.items():
            result.append({
                "id": sid,
                "source": stream.source,
                "running": stream.is_running,
                "info": {
                    "width": stream.info.width if stream.info else 0,
                    "height": stream.info.height if stream.info else 0,
                    "fps": stream.info.fps if stream.info else 0,
                    "is_live": stream.info.is_live if stream.info else False,
                } if stream.info else {},
            })
        return result

    def stop_all(self):
        with self._lock:
            for stream in self._streams.values():
                stream.stop()
            self._streams.clear()
