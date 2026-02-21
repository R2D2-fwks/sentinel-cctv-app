"""
Action Recognition Module
Supports multiple backends:
  1. Skeleton-based (MediaPipe Pose + rule engine)  ← works out of the box, no GPU needed
  2. CNN-based (SlowFast / VideoMAE via torch hub)  ← better accuracy, needs GPU
  3. LLM-based (send frame crop to vision model)    ← most flexible, needs API key

Switch via ACTION_BACKEND env var: "skeleton" | "cnn" | "llm"
"""
import os
import time
import numpy as np
import cv2
import logging
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple

logger = logging.getLogger(__name__)

ACTION_BACKEND = os.getenv("ACTION_BACKEND", "skeleton")


# ─── Shared types ─────────────────────────────────────────────────────────────

@dataclass
class ActionResult:
    label: str
    confidence: float
    timestamp: float = field(default_factory=time.time)
    backend: str = ACTION_BACKEND


# ─── 1. Skeleton / Rule-Based (default, no GPU) ───────────────────────────────

class SkeletonActionRecognizer:
    """
    Uses MediaPipe Pose keypoints + hand-crafted rules to classify common actions.
    Works on CPU. No pretrained action model needed.
    """

    # Smoothing window: last N action labels per track
    HISTORY_LEN = 10

    def __init__(self):
        try:
            import mediapipe as mp
            self.mp_pose = mp.solutions.pose
            self.pose = self.mp_pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                smooth_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            logger.info("MediaPipe Pose loaded")
        except ImportError:
            raise ImportError("Run: pip install mediapipe")

        self._history: Dict[int, deque] = defaultdict(lambda: deque(maxlen=self.HISTORY_LEN))
        self._prev_centers: Dict[int, Tuple] = {}
        self._prev_time: Dict[int, float] = {}

    def process(self, crop: np.ndarray, track_id: int) -> ActionResult:
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        result = self.pose.process(rgb)

        if not result.pose_landmarks:
            return ActionResult(label="unknown", confidence=0.3)

        lm = result.pose_landmarks.landmark
        action, conf = self._classify(lm, crop.shape, track_id)

        self._history[track_id].append(action)
        # majority vote over recent history
        if len(self._history[track_id]) >= 3:
            from collections import Counter
            action = Counter(self._history[track_id]).most_common(1)[0][0]

        return ActionResult(label=action, confidence=conf, backend="skeleton")

    def _classify(self, lm, shape, track_id) -> Tuple[str, float]:
        """Rule-based action classification from pose landmarks."""
        h, w = shape[:2]

        def pt(idx):
            l = lm[idx]
            return np.array([l.x * w, l.y * h])

        # Key landmarks
        nose      = pt(0)
        l_shoulder = pt(11); r_shoulder = pt(12)
        l_hip      = pt(23); r_hip      = pt(24)
        l_knee     = pt(25); r_knee     = pt(26)
        l_ankle    = pt(27); r_ankle    = pt(28)
        l_wrist    = pt(15); r_wrist    = pt(16)
        l_elbow    = pt(13); r_elbow    = pt(14)

        mid_shoulder = (l_shoulder + r_shoulder) / 2
        mid_hip      = (l_hip + r_hip) / 2
        mid_ankle    = (l_ankle + r_ankle) / 2

        # Torso vector (shoulder → hip)
        torso_vec = mid_hip - mid_shoulder
        torso_angle = abs(np.degrees(np.arctan2(torso_vec[0], torso_vec[1])))

        # Leg spread
        knee_spread = abs(l_knee[0] - r_knee[0])
        torso_height = np.linalg.norm(torso_vec) + 1e-6

        # Arm raise check
        arms_raised = (
            l_wrist[1] < l_shoulder[1] - 20 or
            r_wrist[1] < r_shoulder[1] - 20
        )
        elbows_wide = (
            abs(l_elbow[0] - mid_shoulder[0]) > torso_height * 0.6 or
            abs(r_elbow[0] - mid_shoulder[0]) > torso_height * 0.6
        )

        # ── Rules ──────────────────────────────────────────────────────────
        # Fallen / lying down
        if torso_angle > 60:
            return "falling", 0.85

        # Sitting (hips close to knees vertically)
        hip_knee_dist = abs(mid_hip[1] - ((l_knee[1] + r_knee[1]) / 2))
        if hip_knee_dist < torso_height * 0.4 and torso_angle < 30:
            return "sitting", 0.80

        # Crouching (ankles close to hips)
        hip_ankle_dist = abs(mid_hip[1] - mid_ankle[1])
        if hip_ankle_dist < torso_height * 0.8 and torso_angle < 40:
            return "crouching", 0.75

        # Arms raised (surrender / waving)
        if arms_raised and elbows_wide:
            return "arms_raised", 0.78

        # Phone usage (one wrist near face)
        if (np.linalg.norm(l_wrist - nose) < torso_height * 0.4 or
                np.linalg.norm(r_wrist - nose) < torso_height * 0.4):
            return "phone_usage", 0.72

        # Running / walking (knee spread variation)
        if knee_spread > torso_height * 0.5:
            return "running", 0.70

        return "standing", 0.82


# ─── 2. CNN / Video Transformer ───────────────────────────────────────────────

class CNNActionRecognizer:
    """
    Uses a pretrained video understanding model via torch hub.
    SlowFast or VideoMAE — requires GPU for real-time use.
    """
    KINETICS_LABELS_URL = (
        "https://raw.githubusercontent.com/deepmind/kinetics-i3d/"
        "master/data/label_map.txt"
    )

    def __init__(self):
        import torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Loading SlowFast on {self.device} ...")

        self.model = torch.hub.load(
            "facebookresearch/pytorchvideo",
            "slowfast_r50",
            pretrained=True,
        )
        self.model.eval().to(self.device)

        self._frame_buffers: Dict[int, deque] = defaultdict(
            lambda: deque(maxlen=32)  # 32 frames per clip
        )
        self._labels = self._load_labels()
        logger.info("SlowFast ready")

    def _load_labels(self) -> List[str]:
        try:
            import urllib.request
            url = self.KINETICS_LABELS_URL
            with urllib.request.urlopen(url) as f:
                return [line.decode().strip() for line in f]
        except Exception:
            return [f"action_{i}" for i in range(400)]

    def process(self, crop: np.ndarray, track_id: int) -> ActionResult:
        import torch
        buf = self._frame_buffers[track_id]
        resized = cv2.resize(crop, (256, 256))
        buf.append(resized)

        if len(buf) < 32:
            return ActionResult(label="buffering...", confidence=0.0)

        frames = np.stack(list(buf))  # (32, 256, 256, 3)
        tensor = torch.from_numpy(frames).float().permute(3, 0, 1, 2) / 255.0
        tensor = tensor.unsqueeze(0).to(self.device)

        slow = tensor[:, :, ::4, :, :]  # 8 frames
        fast = tensor                    # 32 frames

        with torch.no_grad():
            preds = self.model([slow, fast])
            probs = torch.softmax(preds, dim=1)[0]
            top_idx = int(probs.argmax())
            conf = float(probs[top_idx])

        label = self._labels[top_idx] if top_idx < len(self._labels) else f"class_{top_idx}"
        return ActionResult(label=label, confidence=conf, backend="cnn")


# ─── 3. LLM / Vision Model ────────────────────────────────────────────────────

class LLMActionRecognizer:
    """
    Sends a JPEG crop to an OpenAI-compatible vision API.
    Most flexible — works with any action, no training needed.
    Set OPENAI_API_KEY or ANTHROPIC_API_KEY in environment.
    """

    SYSTEM_PROMPT = (
        "You are a security analyst reviewing CCTV footage. "
        "Given an image crop of a person, describe their action in 2-4 words. "
        "Be concise. Examples: 'walking', 'sitting on bench', 'using phone', "
        "'running away', 'fighting', 'picking up object', 'standing idle'. "
        "Reply ONLY with the action label, nothing else."
    )

    def __init__(self):
        self.api_key = os.getenv("OPENAI_API_KEY") or os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("Set OPENAI_API_KEY or ANTHROPIC_API_KEY for LLM backend")
        self._cache: Dict[int, ActionResult] = {}
        self._last_call: Dict[int, float] = {}
        self._min_interval = 1.0  # max 1 call/second/track to control cost

    def process(self, crop: np.ndarray, track_id: int) -> ActionResult:
        now = time.time()
        if track_id in self._last_call:
            if now - self._last_call[track_id] < self._min_interval:
                return self._cache.get(track_id, ActionResult("detecting...", 0.5))

        import base64
        import urllib.request
        import json

        _, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 70])
        b64 = base64.b64encode(buf).decode()

        payload = {
            "model": "gpt-4o-mini",
            "messages": [
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                },
            ],
            "max_tokens": 20,
        }

        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read())
                label = data["choices"][0]["message"]["content"].strip().lower()
        except Exception as e:
            logger.warning(f"LLM call failed: {e}")
            return self._cache.get(track_id, ActionResult("unknown", 0.0))

        result = ActionResult(label=label, confidence=0.90, backend="llm")
        self._cache[track_id] = result
        self._last_call[track_id] = now
        return result


# ─── Factory ──────────────────────────────────────────────────────────────────

def create_action_recognizer(backend: Optional[str] = None):
    backend = backend or ACTION_BACKEND
    logger.info(f"Creating action recognizer with backend: {backend}")
    if backend == "skeleton":
        return SkeletonActionRecognizer()
    elif backend == "cnn":
        return CNNActionRecognizer()
    elif backend == "llm":
        return LLMActionRecognizer()
    else:
        raise ValueError(f"Unknown backend: {backend}. Choose: skeleton | cnn | llm")
