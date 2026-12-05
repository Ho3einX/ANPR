# Mini ANPR Traffic Monitor — Specification (from user, 2026-12-05)

Lightweight, fast, fully functional vehicle licence plate recognition and traffic monitoring app in Python with a simple web dashboard. Scope: vehicle detection, plate recognition, entry/exit recording, speed estimation only.

## 1. Stack
Python, FastAPI, OpenCV, YOLO, PaddleOCR or EasyOCR, ByteTrack, SQLite, HTML/CSS/JS, WebSocket live updates. Lightweight, no unnecessary deps.

## 2. Inputs
USB webcams, laptop cameras, IP cameras, RTSP, uploaded MP4, live processing. Connect/disconnect/start/stop sources from the dashboard.

## 3. Plate recognition pipeline
Detect vehicles; detect plates; crop; contrast enhancement; denoising; CLAHE + gamma; night handling; reduce over-exposure where possible; motion-blur detection; pick clearest frame across consecutive frames; OCR; validate plate formats; combine multiple OCR results (voting). Store original and enhanced plate images separately. Never invent unreadable characters; mark uncertain results for manual review.

## 4. Entry/exit
Automatic detection. Record: plate, track ID, vehicle category, entry ts, exit ts, camera ID, direction, vehicle image, plate image, confidence. No duplicates while vehicle stays visible. Simple config for entry/exit lines or zones. Show vehicles currently inside.

## 5. Speed
Single-camera calibrated (measurement zone, reference distances, perspective calibration/homography, tracking, speed from timestamps + calibrated distance). Dual-camera (distance between cameras, match vehicle across cameras e.g. by plate, average speed from travel time). Show km/h, plate, time, method, confidence. Never report reliable real-world speeds without calibration (mark uncalibrated).

## 6. Dashboard (dark, responsive, modern) — only these sections
Live Monitoring: live video, boxes, plate overlays, speed, entry/exit events.
Traffic Records: plate, entry, exit, speed, vehicle image, search/filter.
Camera Settings: add camera, RTSP URL, select webcam, configure zones, calibrate speed, start/stop.
Statistics: total vehicles today, entries, exits, currently present, average speed, vehicles over configured threshold.

## 7. Performance
Ordinary PCs: GPU when available, CPU fallback, configurable processing FPS, frame skipping, efficient memory, models loaded once, no needless background processes, multiple cameras with bounded resources.

## 8. Database
SQLite: detections, entry/exit events, speed measurements, camera configs, image refs. Auto init and backup.

## 9. Structure
Modular: camera mgmt, vehicle detection, plate detection, OCR, enhancement, tracking, speed, entry/exit, database, API, web UI. No monolith.

## 10. Final
Complete working app; no fake detection data; no non-functional buttons; no enterprise extras; simple install; Windows install scripts; complete README; camera config instructions; test uploaded videos and live streams; verify speed calc with calibration data; test entry/exit; all modules integrated. Push to https://github.com/Ho3einX/ANPR.git
