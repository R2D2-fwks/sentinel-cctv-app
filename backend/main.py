"""
CCTV Action Recognition — FastAPI Backend
Run: uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""
import os
import uuid
import shutil
import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import (
    FastAPI, HTTPException, UploadFile, File, Form,
    BackgroundTasks, Query
)
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import config
from stream_handler import StreamManager
from pipeline import PipelineManager, jpeg_stream
from alert_manager import AlertManager
from cloud_handler import resolve_video_source

# ─── Logging ────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ─── App state ─────────────────────────────────────────────────────────────

os.makedirs(config.UPLOAD_DIR, exist_ok=True)
os.makedirs(config.CLIPS_DIR, exist_ok=True)

stream_manager = StreamManager()
alert_manager = AlertManager(
    alert_actions=config.ALERT_ACTIONS,
    clips_dir=config.CLIPS_DIR,
    cooldown_sec=30.0,
)
pipeline_manager = PipelineManager(alert_manager=alert_manager)


# ─── Lifespan ───────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("CCTV Action Recognition server starting...")
    yield
    logger.info("Shutting down — stopping all streams...")
    pipeline_manager.stop_all()
    stream_manager.stop_all()
    logger.info("Shutdown complete.")


# ─── FastAPI ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="CCTV Action Recognition API",
    description="Real-time person detection and action recognition from CCTV feeds.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend
frontend_dir = os.path.join(os.path.dirname(__file__), "..", "frontend")
if os.path.isdir(frontend_dir):
    app.mount("/ui", StaticFiles(directory=frontend_dir, html=True), name="frontend")


# ─── Request/Response models ────────────────────────────────────────────────

class AddStreamRequest(BaseModel):
    source: str                          # RTSP URL, file path, S3 URI, HTTP URL
    stream_id: Optional[str] = None
    action_backend: Optional[str] = None # skeleton | cnn | llm
    frame_skip: int = 2


class StreamResponse(BaseModel):
    stream_id: str
    source: str
    status: str


# ─── Stream endpoints ────────────────────────────────────────────────────────

@app.post("/streams", response_model=StreamResponse, tags=["Streams"])
async def add_stream(req: AddStreamRequest):
    """
    Add a new video source.
    source can be:
      - rtsp://camera_ip:554/stream
      - /path/to/video.mp4
      - s3://my-bucket/footage.mp4
      - gs://my-bucket/footage.mp4
      - https://example.com/video.mp4
    """
    try:
        resolved = resolve_video_source(req.source)
        stream_id = stream_manager.add_stream(
            source=resolved,
            stream_id=req.stream_id or f"cam_{uuid.uuid4().hex[:6]}",
            frame_skip=req.frame_skip,
        )
        stream = stream_manager.get_stream(stream_id)
        pipeline_manager.add(stream, action_backend=req.action_backend)

        return StreamResponse(
            stream_id=stream_id,
            source=req.source,
            status="running",
        )
    except Exception as e:
        logger.error(f"Failed to add stream: {e}")
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/streams/upload", response_model=StreamResponse, tags=["Streams"])
async def upload_video(
    file: UploadFile = File(...),
    stream_id: Optional[str] = Form(None),
    action_backend: Optional[str] = Form(None),
    frame_skip: int = Form(2),
):
    """Upload a video file (MP4, AVI, MKV, MOV) and start processing it."""
    allowed_exts = {".mp4", ".avi", ".mkv", ".mov", ".webm", ".ts", ".flv"}
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in allowed_exts:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format: {ext}. Allowed: {', '.join(allowed_exts)}",
        )

    sid = stream_id or f"upload_{uuid.uuid4().hex[:6]}"
    dest = os.path.join(config.UPLOAD_DIR, f"{sid}{ext}")

    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)

    logger.info(f"Uploaded {file.filename} → {dest}")

    try:
        sm_id = stream_manager.add_stream(source=dest, stream_id=sid, frame_skip=frame_skip)
        stream = stream_manager.get_stream(sm_id)
        pipeline_manager.add(stream, action_backend=action_backend)

        return StreamResponse(stream_id=sid, source=file.filename, status="processing")
    except Exception as e:
        os.remove(dest)
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/streams/{stream_id}", tags=["Streams"])
async def remove_stream(stream_id: str):
    """Stop and remove a stream."""
    pipeline_manager.remove(stream_id)
    stream_manager.remove_stream(stream_id)
    return {"status": "stopped", "stream_id": stream_id}


@app.get("/streams", tags=["Streams"])
async def list_streams():
    """List all active streams."""
    streams = stream_manager.list_streams()
    for s in streams:
        p = pipeline_manager.get(s["id"])
        if p:
            s["pipeline_state"] = p.get_state()
    return {"streams": streams}


@app.get("/streams/{stream_id}", tags=["Streams"])
async def get_stream(stream_id: str):
    """Get state of a specific stream."""
    stream = stream_manager.get_stream(stream_id)
    if not stream:
        raise HTTPException(status_code=404, detail="Stream not found")
    p = pipeline_manager.get(stream_id)
    return {
        "stream_id": stream_id,
        "info": stream.info.__dict__ if stream.info else {},
        "pipeline": p.get_state() if p else None,
    }


# ─── Video feed endpoint ─────────────────────────────────────────────────────

@app.get("/streams/{stream_id}/feed", tags=["Video"])
async def video_feed(stream_id: str, fps: float = Query(default=15.0)):
    """
    MJPEG video feed — embed in <img> tags or display in browser.
    Example: <img src="/streams/cam1/feed" />
    """
    pipeline = pipeline_manager.get(stream_id)
    if not pipeline:
        raise HTTPException(status_code=404, detail="Stream not found or not yet ready")

    return StreamingResponse(
        jpeg_stream(pipeline, fps_cap=fps),
        media_type="multipart/x-mixed-replace;boundary=frame",
    )


@app.get("/streams/{stream_id}/snapshot", tags=["Video"])
async def snapshot(stream_id: str):
    """Return the latest annotated frame as a JPEG."""
    import cv2
    pipeline = pipeline_manager.get(stream_id)
    if not pipeline:
        raise HTTPException(status_code=404, detail="Stream not found")
    frame = pipeline.get_latest_frame()
    if frame is None:
        raise HTTPException(status_code=503, detail="No frame available yet")
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return StreamingResponse(
        iter([buf.tobytes()]),
        media_type="image/jpeg",
        headers={"Cache-Control": "no-cache"},
    )


# ─── Events & Alerts ─────────────────────────────────────────────────────────

@app.get("/events", tags=["Events"])
async def get_events(
    limit: int = Query(default=50, le=500),
    alerts_only: bool = Query(default=False),
    stream_id: Optional[str] = Query(default=None),
):
    """Retrieve recent action events."""
    events = alert_manager.get_recent_events(limit=limit, alerts_only=alerts_only)
    if stream_id:
        events = [e for e in events if e.get("stream_id") == stream_id]
    return {"events": events, "total": len(events)}


@app.get("/events/stats", tags=["Events"])
async def get_stats():
    """Get aggregate statistics across all streams."""
    return alert_manager.get_stats()


@app.get("/clips/{filename}", tags=["Events"])
async def serve_clip(filename: str):
    """Download a saved alert clip."""
    path = os.path.join(config.CLIPS_DIR, filename)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Clip not found")
    return FileResponse(path, media_type="video/mp4")


# ─── Config ──────────────────────────────────────────────────────────────────

@app.get("/config", tags=["Config"])
async def get_config():
    return {
        "alert_actions": list(config.ALERT_ACTIONS),
        "confidence_threshold": config.CONFIDENCE_THRESHOLD,
        "frame_skip": config.FRAME_SKIP,
        "action_backend": os.getenv("ACTION_BACKEND", "skeleton"),
    }


@app.put("/config/alert-actions", tags=["Config"])
async def update_alert_actions(actions: list[str]):
    """Update which actions trigger alerts."""
    config.ALERT_ACTIONS = set(actions)
    alert_manager.alert_actions = config.ALERT_ACTIONS
    return {"alert_actions": list(config.ALERT_ACTIONS)}


# ─── Health ──────────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
async def health():
    return {
        "status": "ok",
        "active_streams": len(stream_manager.list_streams()),
        "uptime_seconds": time.time() - app.state.start_time if hasattr(app.state, "start_time") else 0,
    }


@app.on_event("startup")
async def startup():
    app.state.start_time = time.time()


# ─── Dev entrypoint ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host=config.HOST, port=config.PORT, reload=True)
