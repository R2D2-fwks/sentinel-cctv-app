# 🔍 SENTINEL — CCTV Action Intelligence

Real-time person detection and action recognition from CCTV feeds, uploaded videos, and cloud storage.

---

## Architecture

```
Video Sources
  ├── RTSP streams (live CCTV cameras)
  ├── Uploaded files (MP4, AVI, MKV, MOV…)
  ├── AWS S3  (s3://bucket/video.mp4)
  ├── Google Cloud Storage (gs://bucket/video.mp4)
  └── Azure Blob / HTTP URLs

        ↓
FastAPI Backend (Python)
  ├── VideoStream      — threaded frame capture
  ├── PersonDetector   — YOLOv8 + ByteTrack
  ├── ActionRecognizer — 3 backends (see below)
  ├── AlertManager     — events, cooldown, clip saving
  └── MJPEG feed       — annotated video to browser

        ↓
Surveillance Dashboard (HTML/JS)
  ├── Quad / single camera grid
  ├── Live event feed with alert highlighting
  ├── Action statistics + breakdown bars
  └── Configurable alert trigger actions
```

---

## Action Recognition Backends

| Backend    | How it works                          | Hardware | Setup                        |
|------------|---------------------------------------|----------|------------------------------|
| `skeleton` | MediaPipe pose keypoints + rules      | CPU ✅   | Just install mediapipe       |
| `cnn`      | SlowFast R50 (Kinetics-400 pretrained)| GPU ✅   | pip install torch pytorchvideo |
| `llm`      | GPT-4o vision API                     | Cloud ✅ | Set `OPENAI_API_KEY`         |

Default is `skeleton` — works out of the box on any machine.

---

## Quick Start

### Option A — Docker (recommended)

```bash
# Clone or copy this project
cd cctv-app

# Start with Docker Compose
docker compose up --build

# Open dashboard
open http://localhost:8000/ui
```

### Option B — Local Python

```bash
cd cctv-app/backend

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the server
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Then open `frontend/index.html` in your browser or visit `http://localhost:8000/ui`.

---

## Video Sources

### Live CCTV (RTSP)
```
rtsp://username:password@192.168.1.100:554/stream1
rtsp://192.168.1.101:554/h264Preview_01_main
```

### Cloud Storage
```
s3://my-bucket/security/cam01.mp4
gs://my-gcs-bucket/footage/clip.mp4
https://my-account.blob.core.windows.net/container/video.mp4
```

### Uploaded Files
Drag and drop or use the upload button in the dashboard.
Supported: `.mp4`, `.avi`, `.mkv`, `.mov`, `.webm`, `.ts`, `.flv`

---

## API Reference

| Method | Endpoint                    | Description                      |
|--------|------------------------------|----------------------------------|
| POST   | `/streams`                  | Add RTSP/URL stream              |
| POST   | `/streams/upload`           | Upload a video file              |
| DELETE | `/streams/{id}`             | Remove a stream                  |
| GET    | `/streams`                  | List all active streams          |
| GET    | `/streams/{id}/feed`        | MJPEG video feed                 |
| GET    | `/streams/{id}/snapshot`    | Single JPEG snapshot             |
| GET    | `/events`                   | Recent action events             |
| GET    | `/events/stats`             | Aggregate statistics             |
| GET    | `/config`                   | Current configuration            |
| PUT    | `/config/alert-actions`     | Update alert trigger actions     |

Interactive docs: `http://localhost:8000/docs`

---

## Detected Actions (skeleton backend)

| Action        | Trigger condition                          |
|---------------|--------------------------------------------|
| `standing`    | Upright torso, not moving                  |
| `sitting`     | Hips and knees close vertically            |
| `crouching`   | Ankles close to hips                       |
| `running`     | Wide knee spread                           |
| `falling`     | Torso tilted >60° from vertical            |
| `arms_raised` | Wrists above shoulders, elbows wide        |
| `phone_usage` | Wrist near face level                      |

Add your own rules in `backend/action_recognizer.py` → `_classify()`.

---

## Alert Configuration

Alerts fire when a detected action matches the alert list. Configurable via the **CONFIG** tab in the dashboard or via API:

```bash
curl -X PUT http://localhost:8000/config/alert-actions \
  -H "Content-Type: application/json" \
  -d '["fighting", "falling", "running", "loitering"]'
```

When an alert fires:
- A ⚠ badge appears on the video feed
- An event is logged with timestamp and stream ID
- A JPEG thumbnail is saved to `/tmp/cctv_clips/`
- A short video clip is saved around the moment

---

## Environment Variables

See `.env.example` for the full list. Key ones:

```bash
ACTION_BACKEND=skeleton     # skeleton | cnn | llm
YOLO_MODEL=yolov8n.pt       # n (fast) → s → m → l → x (accurate)
CONF_THRESHOLD=0.5          # detection confidence 0.0–1.0
FRAME_SKIP=2                # process every Nth frame
```

---

## Extending

### Add a new action (skeleton backend)
Edit `backend/action_recognizer.py`, find `_classify()`, add a new rule:

```python
# Example: detect squatting
if mid_hip[1] > mid_ankle[1] - 30:
    return "squatting", 0.75
```

### Connect to a webhook for alerts
Edit `backend/main.py`, pass `on_alert` callback to `AlertManager`:

```python
def my_webhook(event):
    requests.post("https://your-webhook.com", json=event.to_dict())

alert_manager = AlertManager(..., on_alert=my_webhook)
```

### Use a different YOLO model
```bash
YOLO_MODEL=yolov8x.pt  # most accurate, needs more GPU memory
```

---

## Project Structure

```
cctv-app/
├── backend/
│   ├── main.py               FastAPI application & routes
│   ├── config.py             All configuration / env vars
│   ├── detector.py           YOLOv8 person detection + tracking
│   ├── action_recognizer.py  3-backend action classification
│   ├── stream_handler.py     RTSP / file / URL stream reader
│   ├── cloud_handler.py      S3, GCS, Azure download helpers
│   ├── alert_manager.py      Event storage, alerts, clip saving
│   ├── pipeline.py           End-to-end processing pipeline
│   └── requirements.txt
├── frontend/
│   └── index.html            Surveillance dashboard (single-file)
├── Dockerfile
├── docker-compose.yml
├── .env.example
└── README.md
```

---

## Next Steps / Roadmap

- [ ] WebSocket live updates (replace polling)
- [ ] Multi-person re-ID across cameras
- [ ] Zone / ROI-based alerts (only alert if person enters a region)
- [ ] SMTP / Telegram / Slack alert notifications
- [ ] Timeline scrubber for uploaded videos
- [ ] Heatmap of person activity over time
- [ ] Database persistence (PostgreSQL / SQLite) for events
- [ ] Authentication / multi-user support
