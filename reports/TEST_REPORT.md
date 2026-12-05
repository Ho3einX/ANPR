# Test Report

Last verification: 2026-12-05, Linux sandbox, Python 3.12, 2 CPUs, no GPU.

## Automated tests

`pytest -q`: **83 passed**, 0 failed. Covers image enhancement, blur detection, OCR voting and plate-format validation, classical plate detector fallback, ByteTrack tracking, entry/exit lines and zones with de-duplication, single- and dual-camera speed maths, SQLite storage and backups, the processing pipeline, every API endpoint, the live MJPEG stream, and a smoke test with the real models.

## Speed calculation against calibration data

Synthetic calibration with known ground-truth speeds of 20, 50, 90 and 130 km/h: error under 1%. With 2 px tracking noise: under 5%. Full pipeline, vehicle at 54 km/h: within 3%. Uncalibrated cameras report no km/h and mark speed as unreliable.

## End-to-end run on real footage

Pexels traffic clip 2103099 (UK plates, 4K, first 20 s), uploaded through the MP4 path, processed at 6 FPS. Raw results: `e2e_pexels_2103099.json`, `e2e_run.log`, annotated frames in `frames/`.

- 51 vehicle tracks (45 cars, 4 trucks, 2 buses), 34 with a plate crop.
- 19 tracks with OCR text; 1 passed validation without review (EF10DZT). Others flagged for manual review; no characters were invented.
- 27 entry/exit events (16 entries, 11 exits) and 27 traffic records.
- 16 speed measurements, 44 to 64 km/h. The calibration (`calibration_pexels_2103099.json`) is assumed from UK lane geometry, so these values are illustrative.
- Throughput about 0.4 to 1.1 FPS on 2 CPUs.

## Live streams

No physical camera was available. The clip was served locally as an HTTP MJPEG stream and an RTSP stream (mediamtx + ffmpeg) and run as two simultaneous cameras. Connect, snapshot, start, live view, stop and disconnect worked. Results: `live_check.json`, `live_check.log`.

## Not verified

- Physical USB webcam or real IP/RTSP camera.
- Windows `.bat` and `.ps1` scripts (written, not run on Windows).
- GPU acceleration (CPU path only).
- Dual-camera speed on live streams (unit-tested only).
- Webcam selection, upload, zone drawing and calibration driven by clicks in a real browser (their endpoints are covered by API tests).
