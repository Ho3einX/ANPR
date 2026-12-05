"""Application container shared by the API routes."""
from __future__ import annotations

import logging
import threading

from ..camera.manager import CameraManager
from ..config import Settings
from ..db.database import BackupScheduler, Database
from ..models import ModelRegistry
from .broadcast import Broadcaster

log = logging.getLogger(__name__)


class AppState:
    def __init__(self, settings: Settings, models=None):
        self.settings = settings
        self.db = Database(settings.resolved_db_path())
        saved_limit = self.db.get_setting("speed_limit_kmh")
        if saved_limit is not None:
            settings.speed_limit_kmh = float(saved_limit)
        self.models = models or ModelRegistry.get(settings)
        self.broadcaster = Broadcaster()
        self.cameras = CameraManager(settings, self.db, self.models, self.broadcaster.emit)
        self.backups = BackupScheduler(self.db, settings.resolved_backup_dir(), settings.backup_interval_hours,
                                       settings.backup_keep)

    def start(self, preload_models: bool = False) -> None:
        self.backups.start()
        if preload_models:
            threading.Thread(target=self._preload, name="model-preload", daemon=True).start()

    def _preload(self) -> None:
        try:
            self.models.vehicle_detector()
            self.models.plate_detector()
            self.models.ocr()
            log.info("Models preloaded: %s", self.models.status())
        except Exception:
            log.exception("Model preload failed")

    def shutdown(self) -> None:
        self.cameras.shutdown()
        self.backups.stop()
        self.db.close()
