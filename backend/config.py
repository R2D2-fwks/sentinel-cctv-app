"""
Configuration for CCTV Action Recognition App
"""
import os

# ─── Server ───────────────────────────────────────────────────────────────────
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", 8000))

# ─── Model Paths ──────────────────────────────────────────────────────────────
YOLO_MODEL = os.getenv("YOLO_MODEL", "yolov8n.pt")          # auto-downloaded on first run
ACTION_MODEL = os.getenv("ACTION_MODEL", "mmaction")         # see action_recognizer.py

# ─── Video Processing ─────────────────────────────────────────────────────────
FRAME_SKIP = int(os.getenv("FRAME_SKIP", 2))                # process every Nth frame
CONFIDENCE_THRESHOLD = float(os.getenv("CONF_THRESHOLD", 0.5))
ACTION_WINDOW_FRAMES = int(os.getenv("ACTION_WINDOW", 16))   # frames per action clip

# ─── Cloud Storage ────────────────────────────────────────────────────────────
AWS_ACCESS_KEY = os.getenv("AWS_ACCESS_KEY_ID", "")
AWS_SECRET_KEY = os.getenv("AWS_SECRET_ACCESS_KEY", "")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")

GCP_CREDENTIALS = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "")

AZURE_CONN_STRING = os.getenv("AZURE_STORAGE_CONNECTION_STRING", "")

# ─── Storage ──────────────────────────────────────────────────────────────────
UPLOAD_DIR = os.getenv("UPLOAD_DIR", "/tmp/cctv_uploads")
CLIPS_DIR = os.getenv("CLIPS_DIR", "/tmp/cctv_clips")       # flagged clips saved here

# ─── Alert Actions ────────────────────────────────────────────────────────────
# Actions that trigger an alert (add/remove as needed)
ALERT_ACTIONS = {
    "fighting",
    "falling",
    "running",
    "loitering",
    "phone_usage",
    "theft",
}

# ─── RTSP ─────────────────────────────────────────────────────────────────────
RTSP_TIMEOUT_MS = int(os.getenv("RTSP_TIMEOUT_MS", 5000))
