"""Application settings.

Settings come from (lowest to highest priority):
  1. defaults in this file
  2. ``config.json`` in the project root (or the path in ``ANPR_CONFIG``)
  3. environment variables prefixed ``ANPR_`` for a few top-level keys

Per-camera settings (zones, calibration, fps...) live in the SQLite ``cameras``
table and are edited from the dashboard; the values here are global defaults.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class PlatePattern:
    name: str
    regex: str


DEFAULT_PATTERNS = [
    # UK current format: AB12CDE
    PlatePattern("uk", r"^[A-Z]{2}[0-9]{2}[A-Z]{3}$"),
    # Many EU countries / generic alphanumeric with at least one letter and one digit
    PlatePattern("eu_generic", r"^(?=.*[A-Z])(?=.*[0-9])[A-Z0-9]{5,8}$"),
    # US-style (all alphanumerics, 5-8 chars, at least one digit)
    PlatePattern("us_generic", r"^(?=.*[0-9])[A-Z0-9]{5,8}$"),
]


@dataclass
class Settings:
    data_dir: str = str(ROOT / "data")
    models_dir: str = str(ROOT / "models")
    db_path: str = ""  # default: <data_dir>/anpr.db
    backup_dir: str = ""  # default: <data_dir>/backups
    backup_interval_hours: float = 24.0
    backup_keep: int = 7
    host: str = "127.0.0.1"
    port: int = 8000

    # Models
    device: str = "auto"  # auto | cpu | cuda | cuda:0 | mps
    vehicle_model: str = "yolov8n.pt"
    vehicle_conf: float = 0.35
    vehicle_imgsz: int = 640
    plate_detector: str = "auto"  # auto | yolo | classical
    plate_model: str = "license-plate-finetune-v1n.pt"
    plate_model_url: str = (
        "https://huggingface.co/morsetechlab/yolov11-license-plate-detection/"
        "resolve/main/license-plate-finetune-v1n.pt"
    )
    plate_conf: float = 0.25
    plate_imgsz: int = 320
    ocr_engine: str = "easyocr"
    ocr_languages: list[str] = field(default_factory=lambda: ["en"])
    ocr_allowlist: str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

    # Processing defaults (per camera overridable)
    processing_fps: float = 8.0
    frame_skip: int = 0  # extra frames dropped between processed frames
    max_cameras: int = 4
    queue_size: int = 2
    max_frame_width: int = 3840  # frames wider than this are downscaled first (plates are cropped from the processed frame, so keep resolution high)

    # OCR / plate logic
    ocr_reads_per_track: int = 6
    ocr_min_sharpness: float = 30.0
    min_plate_width_px: int = 40
    ocr_min_confidence: float = 0.55  # below this the result is flagged
    vote_min_agreement: float = 0.6
    require_format_match: bool = True
    plate_patterns: list[PlatePattern] = field(default_factory=lambda: list(DEFAULT_PATTERNS))

    # Tracking / events
    track_lost_seconds: float = 2.0
    presence_timeout_minutes: float = 0  # 0 = vehicles stay "inside" until an exit event

    # Speed
    speed_limit_kmh: float = 50.0
    min_speed_track_seconds: float = 0.4

    # Live view
    stream_jpeg_quality: int = 70
    stream_max_width: int = 960

    def resolved_db_path(self) -> Path:
        return Path(self.db_path) if self.db_path else Path(self.data_dir) / "anpr.db"

    def resolved_backup_dir(self) -> Path:
        return Path(self.backup_dir) if self.backup_dir else Path(self.data_dir) / "backups"

    @property
    def images_dir(self) -> Path:
        return Path(self.data_dir) / "images"

    @property
    def uploads_dir(self) -> Path:
        return Path(self.data_dir) / "uploads"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_ENV_KEYS = {
    "ANPR_HOST": ("host", str),
    "ANPR_PORT": ("port", int),
    "ANPR_DEVICE": ("device", str),
    "ANPR_DATA_DIR": ("data_dir", str),
    "ANPR_PLATE_DETECTOR": ("plate_detector", str),
    "ANPR_PROCESSING_FPS": ("processing_fps", float),
}


def load_settings(path: str | os.PathLike | None = None, **overrides: Any) -> Settings:
    s = Settings()
    cfg_path = Path(path or os.environ.get("ANPR_CONFIG", ROOT / "config.json"))
    if cfg_path.exists():
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        for k, v in raw.items():
            if k == "plate_patterns":
                v = [PlatePattern(**p) for p in v]
            if hasattr(s, k):
                setattr(s, k, v)
    for env, (key, typ) in _ENV_KEYS.items():
        if env in os.environ:
            setattr(s, key, typ(os.environ[env]))
    for k, v in overrides.items():
        setattr(s, k, v)
    for d in (Path(s.data_dir), s.images_dir, s.uploads_dir, s.resolved_backup_dir(), Path(s.models_dir)):
        d.mkdir(parents=True, exist_ok=True)
    return s
