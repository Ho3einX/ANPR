# Mini ANPR Traffic Monitor

A lightweight vehicle and licence-plate recognition app with a web dashboard. It covers four jobs and nothing else: vehicle detection, plate recognition, entry/exit recording and speed estimation.
It runs on an ordinary PC. It uses an NVIDIA GPU (or Apple MPS) when one is present and falls back to the CPU otherwise.

* **Inputs:** USB/laptop webcams, IP cameras (RTSP or HTTP/MJPEG), uploaded MP4/AVI/MOV/MKV files. You connect, disconnect, start and stop each source from the dashboard.
* **Pipeline:** YOLO vehicle detection (car, motorcycle, bus, truck) → ByteTrack tracking → YOLO plate detection inside each vehicle → plate enhancement (CLAHE, gamma, denoising, night mode, glare reduction) → blur detection and best-frame selection → EasyOCR → format validation → multi-frame voting.
* **Plate honesty:** the app never invents characters. A result that is uncertain, low-confidence, disagreeing between frames or in the wrong format is saved with a **needs review** flag. You can correct it from the Records page.
* **Entry/exit:** counting lines (with direction) or zones that you draw on a camera snapshot. Each visible track is recorded once, and duplicates caused by tracker ID switches are merged by plate. The app keeps a "currently inside" list.
* **Speed:** single-camera homography calibration from 4 road points, or dual-camera average speed (plate matched between two cameras a known distance apart). An uncalibrated camera **never** shows km/h; its measurements are marked `uncalibrated`.
* **Storage:** SQLite (created automatically) holds detections, events, traffic records, speed measurements, camera configs and image paths. It is backed up on a schedule and on demand.
* **Dashboard:** dark and responsive, with exactly four sections: Live Monitoring, Traffic Records, Camera Settings and Statistics.

---

## 1. Install

Requirements: Python 3.9–3.12 (64-bit) and about 2 GB of disk space for PyTorch and the models. Internet is needed for the first install.

### Windows

```bat
install.bat          REM CPU build of PyTorch
install.bat --gpu    REM NVIDIA GPU (CUDA 12.1 wheel)
run.bat              REM opens http://localhost:8000
```

PowerShell users can run `.\install.ps1 [-Gpu]` and `.\run.ps1` instead. If scripts are blocked, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

### Linux / macOS

```bash
./install.sh         # or ./install.sh --gpu
./run.sh             # http://localhost:8000
```

The installer creates `.venv`, installs PyTorch and `requirements.txt`, copies `config.example.json` to `config.json` and downloads the models into `models/`:

| Model | File | Source |
|---|---|---|
| Vehicle detector | `yolov8n.pt` (COCO) | Ultralytics assets |
| Plate detector | `license-plate-finetune-v1n.pt` (YOLOv11n fine-tuned on licence plates) | [morsetechlab/yolov11-license-plate-detection](https://huggingface.co/morsetechlab/yolov11-license-plate-detection) (AGPL-3.0) |
| OCR | EasyOCR `craft_mlt_25k` + `english_g2` | EasyOCR model hub |

Weights are not stored in git. They download on first install or first start. If the plate weight can't be downloaded (offline machine), the app switches automatically to the built-in **classical OpenCV plate localiser** (`plate_detector: "classical"`). Either way, the active detector is shown in the dashboard header.

Command-line options: `python -m anpr --host 0.0.0.0 --port 8080 --device cpu --config my.json --no-preload`.
Use `--host 0.0.0.0` to open the dashboard from other machines on your network.

---

## 2. Adding cameras (Camera Settings → Add camera)

### USB / laptop webcam
Choose **USB / laptop webcam** and press **Detect webcams**. The server lists the device indices that deliver frames. Usually `0` is the built-in camera and `1` is the first USB camera.
On Windows the DirectShow backend is used, which opens quickly. A camera already in use by another app (Teams, Zoom, the Windows Camera app) cannot be opened.

### IP camera over RTSP
Choose **IP camera (RTSP)** and paste the stream URL. Common formats:

| Brand | Main stream URL |
|---|---|
| Hikvision | `rtsp://user:pass@192.168.1.64:554/Streaming/Channels/101` (`102` = sub-stream) |
| Dahua / Amcrest | `rtsp://user:pass@192.168.1.108:554/cam/realmonitor?channel=1&subtype=0` |
| Reolink | `rtsp://user:pass@192.168.1.20:554/h264Preview_01_main` |
| Axis | `rtsp://user:pass@192.168.1.90/axis-media/media.amp` |
| Uniview | `rtsp://user:pass@192.168.1.30:554/unicast/c1/s0/live` |
| Generic ONVIF | see the camera's web UI / ONVIF Device Manager |

RTSP is read over **TCP**, which is reliable on Wi-Fi. A dropped stream reconnects automatically with back-off. Tips:
* Prefer a stream of **1080p or higher** for plate reading. Use the sub-stream only if the camera is very close to the plates.
* A shutter of 1/500 s or faster and an IR/"LPR mode" if the camera has one reduce motion blur and night glare far more than any software can.
* Test the URL in VLC first (Media → Open Network Stream).

### IP camera over HTTP / MJPEG
Choose **IP camera (HTTP / MJPEG)**, e.g. `http://192.168.1.50:8080/video` for the Android "IP Webcam" app, or `http://cam/mjpg/video.mjpg`.

### Video files
* **Upload MP4:** this sends a file from your browser. It is stored in `data/uploads/` and appears as a camera.
* **Video file on server:** this points to a path that already exists on the server machine.
* Files are analysed **deterministically** by default: every *k*-th frame, where *k* = video fps ÷ processing fps, using media timestamps. Nothing is skipped because the PC is slow, and speeds use the video's own time base.
* Tick **Real-time pacing** to play the file like a live camera (frames are dropped when the PC can't keep up). Tick **Loop** to restart at the end.

### Buttons
* **Connect** opens the source and shows the plain preview.
* **Start** runs analysis (and connects first if needed).
* **Stop** pauses analysis while keeping the stream open.
* **Disconnect** releases the camera.
* **Watch** opens it in Live Monitoring.
* **Configure** opens the zone and calibration editor.
* **Delete** removes the camera; its records are kept.

---

## 3. Entry/exit lines and zones (Camera Settings → Configure)

1. Press **Configure** on a camera. A snapshot from the camera is loaded. Press **Refresh snapshot** to grab a new one.
2. **Draw entry/exit line:** click two points across the lane(s). The green arrow shows the **entry** direction: a vehicle whose ground point (bottom-centre of its box) crosses in the arrow's direction is an *entry*, and crossing the other way is an *exit*.
   * Flip it with "entry = opposite".
   * Restrict a line to "entry only" or "exit only", e.g. one line per gate lane.
3. **Draw zone:** click the corners of a polygon, then press **Finish zone**. Moving into the zone is an entry and moving out is an exit.
4. Press **Save lines & zones**. The change applies immediately, even while the camera is running.

Coordinates are stored normalised (0–1), so a stream resolution change does not break the setup.
Records:
* an entry opens a record (the vehicle is "currently inside");
* an exit closes the most recent open record with the same plate, even if it was seen by another camera;
* an exit with no matching entry is stored as an exit-only record.

---

## 4. Speed calibration

### Single camera (homography)
1. In the editor choose **Calibration points** and click **4 points on the road surface**. They must not all lie on a line; the corners of a lane segment work well.
   Click in this order: near-left, near-right, far-right, far-left.
2. Enter each point's real position in metres. The **Rectangle helper** fills a W × L rectangle for you, for example:
   * lane width 3.5 m × 12 m between two dash starts;
   * two parking-bay lines;
   * a stretch you have measured with a tape.
3. Press **Save calibration**. The quadrilateral becomes the **measurement zone** (the purple outline in the live view). Speed is computed only from track positions inside it, by fitting a least-squares velocity to the road-plane positions over time.
4. Check the calibration: choose **Measure**, click two points with a known real distance, and compare the result.

Accuracy tips:
* Use a long zone, about 15–30 m, that vehicles cross in at least about 1 second.
* Pick points on the road plane, never on vehicles or poles.
* Use the highest processing FPS your PC can sustain.
* Measurements with too few samples, too short a duration or erratic motion get a low confidence and are marked "low conf."
* Only calibrated, reliable measurements count towards the average speed and the over-threshold statistic.

**Without calibration** the app still tracks pixel motion, but the speed is stored as `uncalibrated`, shown as "uncalibrated" and never converted to km/h.

### Dual camera (average speed)
In **Dual-camera speed sections**, choose camera A (first) and camera B (second) and enter the road distance between them in metres.
When a validated plate (one not flagged for review) is seen at both cameras within the maximum travel time, the average speed is computed as distance ÷ (t_B − t_A).
Both cameras need synchronised clocks; use NTP on IP cameras and on the PC. For video files, timestamps are file-relative, so dual-camera speed only makes sense for live sources.

The speed threshold for "over limit" statistics is set under **Speed limit & database**.

---

## 5. Plate formats and OCR languages

Edit `plate_patterns` in `config.json`. Patterns are regular expressions matched against the normalised plate (A–Z, 0–9, without spaces), tried **in order**, so put your own country's format first:

```json
"plate_patterns": [
  {"name": "uk", "regex": "^[A-Z]{2}[0-9]{2}[A-Z]{3}$"},
  {"name": "de", "regex": "^[A-Z]{1,3}[A-Z]{1,2}[0-9]{1,4}[EH]?$"},
  {"name": "fr", "regex": "^[A-Z]{2}[0-9]{3}[A-Z]{2}$"}
]
```

With `require_format_match: true`, a read that matches no pattern is flagged for review.
Look-alike glyphs (O/0, I/1, S/5, B/8, Z/2, G/6, J/3, …) are reinterpreted only when one unique swap combination makes the text match a *more preferred* pattern. The raw OCR text is stored next to it (`plate_raw`), so every change can be audited.

`ocr_languages` takes [EasyOCR language codes](https://www.jaided.ai/easyocr/). For Latin plates keep `["en"]` and the A–Z0–9 `ocr_allowlist`. For other scripts (for example Persian digits on Iranian plates: `["fa", "en"]`) also widen `ocr_allowlist` and the patterns.

---

## 6. Performance tuning

| Setting | Where | Effect |
|---|---|---|
| `processing_fps` | per camera / config | Frames analysed per second (default 8). Lower = less CPU. 4–8 is enough for entry/exit; use 8+ for speed. |
| `frame_skip` | per camera / config | Extra frames dropped after each analysed frame. |
| `device` | config / `--device` | `auto` (CUDA → MPS → CPU), or force `cpu` / `cuda:0`. |
| `vehicle_imgsz` | config | YOLO input size (640). 480 is faster; 800 detects distant vehicles better. |
| `vehicle_model` | config | `yolov8n.pt` (fast) → `yolov8s.pt` (more accurate). |
| `ocr_reads_per_track` | config | OCR attempts per vehicle (6). OCR only runs on crops sharper/larger than any read so far, so the cost stays bounded. |
| `max_cameras` | config | Hard cap on simultaneously running cameras (4). |
| `queue_size` | config | Frames buffered per camera (2). Live sources keep only the newest frames. |
| `stream_max_width`, `stream_jpeg_quality` | config | Size and quality of the live view. |
| `max_frame_width` | config | Frames wider than this are downscaled before analysis. Plates are cropped from the analysed frame, so keep it high for small plates. |

Resource model:
* Models are loaded **once per process** and shared by all cameras.
* Inference on a shared model is serialised, so N cameras take turns instead of oversubscribing the CPU.
* Each camera uses one capture thread and one processing thread with a bounded queue, so memory does not grow when the PC falls behind.
* A camera that is not started uses no threads.

Measured on the 2-vCPU, no-GPU build machine with 4K input: about 1 analysed frame/s with 15–20 vehicles in view. A modern desktop CPU is several times faster, and a CUDA GPU makes detection negligible.
On a slow PC:
* use 1080p input (or the camera's sub-stream if plates stay ≥ 100 px wide);
* use `processing_fps` 3–5;
* place the camera close to the plates.

---

## 7. Data, images and backups

* `data/anpr.db`: SQLite database. It is created automatically and runs in WAL mode.
* `data/images/YYYY-MM-DD/`: images per track: `*_vehicle.jpg`, `*_plate.jpg` (original best crop) and `*_plate_enh.jpg` (enhanced crop), stored separately.
* `data/backups/`: automatic backup every `backup_interval_hours` (default 24 h; the newest `backup_keep` = 7 are kept). **Back up database now** creates one on demand.
  To restore, stop the app and copy a backup over `data/anpr.db`.

Main tables:

| Table | Holds |
|---|---|
| `cameras` | Camera configs |
| `detections` | One row per vehicle track: plate, raw OCR, reads, confidence, review reasons, images |
| `events` | Line/zone crossings |
| `records` | Visits: entry/exit timestamps, cameras, direction, images, confidence, speed |
| `speeds` | Method `single` / `dual` / `uncalibrated`, confidence, reliable flag |
| `camera_pairs` | Dual-camera sections |
| `app_settings` | Saved settings |

## 8. HTTP API (used by the dashboard)

`GET /api/cameras`, `POST /api/cameras`, `POST /api/cameras/upload`, `PUT|DELETE /api/cameras/{id}`, `POST /api/cameras/{id}/connect|start|stop|disconnect`, `GET /api/cameras/{id}/snapshot`, `PUT /api/cameras/{id}/zones`, `PUT|DELETE /api/cameras/{id}/calibration`, `POST /api/calibration/measure`, `GET /api/webcams`, `GET /api/stream/{id}` (MJPEG), `GET /api/frame/{id}`, `GET /api/records` (filters: plate, camera_id, date_from, date_to, status, review), `PATCH /api/records/{id}`, `GET /api/records/inside`, `GET /api/events/recent`, `GET /api/detections/recent`, `GET /api/speeds/recent`, `GET /api/stats?date=`, `GET|PUT /api/settings`, `GET|POST|DELETE /api/camera-pairs`, `POST /api/backup`, `GET /api/backups`, `WS /ws` (live events). Interactive docs are at `/docs`.

## 9. Project layout

```
anpr/
  config.py             settings (config.json + env)
  models.py             model registry (singletons), device auto-detect, downloads
  camera/               sources.py (webcam/RTSP/HTTP/file), manager.py (bounded workers)
  detection/            vehicle.py (YOLO COCO), plate.py (YOLO plate model | classical OpenCV)
  enhancement/          enhance.py (CLAHE, gamma, denoise, night, glare, blur, best frame)
  ocr/                  engine.py (EasyOCR), voting.py, validation.py
  tracking/             tracker.py (ByteTrack), track_state.py
  events/               zones.py, entry_exit.py (line/zone crossing), records.py (visits)
  speed/                calibration.py (homography), estimator.py, dual.py
  pipeline/             processor.py (per-camera pipeline), annotate.py
  db/                   database.py (schema, queries, backups)
  api/                  app.py, routes_cameras.py, routes_data.py, broadcast.py (WebSocket)
  web/static/           index.html, app.css, app.js (dashboard)
scripts/                download_models.py, e2e_video.py, serve_test_stream.py, make_synthetic_video.py
tests/                  pytest suite
```

## 10. Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The unit tests cover:
* enhancement;
* OCR voting and validation;
* entry/exit logic and de-duplication;
* ByteTrack tracking;
* speed maths against synthetic calibration data with exact ground-truth speeds;
* the database and backups;
* the full per-camera pipeline;
* every API endpoint, including real MP4 upload and processing.

The tests use light model fakes so they finish in under a minute. The real models are exercised by the end-to-end script:

```bash
python -m anpr &                                    # start the server
python scripts/e2e_video.py path/to/traffic.mp4 --fps 6 \
    --line 0.20,0.62,0.78,0.62 --calibration calib.json --out reports/e2e.json
```

To test the live-stream path without a camera, serve a file as an MJPEG stream and add it as an HTTP camera:
```bash
python scripts/serve_test_stream.py path/to/traffic.mp4 --port 8090   # http://127.0.0.1:8090/video.mjpg
```

See `reports/TEST_REPORT.md` for the results of the last verification run.

## 11. Limitations

* OCR accuracy depends mostly on the footage. Plates need roughly ≥ 100 px width, little motion blur and no heavy glare. Soft or compressed video produces many **needs review** results. That is by design: the app flags them rather than guessing.
* EasyOCR's English model is a general text recogniser, not a dedicated plate recogniser. Square two-line plates are handled by line grouping but are less reliable.
* Speed accuracy can be no better than the calibration. Vehicle height and box jitter introduce a few percent of error, and very short zones increase it.
* Dual-camera speed requires synchronised clocks.

## 12. Licences

The app code is yours to license. Ultralytics YOLO and the default plate-detection weight are **AGPL-3.0**; EasyOCR is Apache-2.0. If AGPL does not fit your use, use the classical plate detector (`"plate_detector": "classical"`), which needs no weight, and review the Ultralytics licensing options.
