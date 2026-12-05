"""Serve a video file as a looping live MJPEG stream over HTTP.

Used to exercise the live-stream code path (HTTP IP camera) without a physical
camera:

    python scripts/serve_test_stream.py data/videos/traffic.mp4 --port 8090
    # then add a camera of type "HTTP" with URL http://127.0.0.1:8090/video.mjpg
"""
from __future__ import annotations

import argparse
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2


class Feed:
    def __init__(self, path: str, fps: float | None, width: int):
        self.path, self.width = path, width
        cap = cv2.VideoCapture(path)
        self.fps = fps or cap.get(cv2.CAP_PROP_FPS) or 25
        cap.release()
        self.jpeg: bytes | None = None
        self.seq = 0
        self.cond = threading.Condition()
        self.stopped = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def stop(self):
        self.stopped.set()
        self._t.join(timeout=5)

    def _run(self):
        cap = cv2.VideoCapture(self.path)
        while not self.stopped.is_set():
            t0 = time.time()
            ok, img = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            if img.shape[1] > self.width:
                s = self.width / img.shape[1]
                img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            with self.cond:
                self.jpeg, self.seq = buf.tobytes(), self.seq + 1
                self.cond.notify_all()
            time.sleep(max(0.0, 1.0 / self.fps - (time.time() - t0)))
        cap.release()


def make_handler(feed: Feed):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if not self.path.startswith("/video"):
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            seq = 0  # feed.seq is 0 until the first frame is encoded
            try:
                while True:
                    with feed.cond:
                        while feed.seq == seq and not feed.stopped.is_set():
                            feed.cond.wait(0.5)
                        seq, jpg = feed.seq, feed.jpeg
                    if feed.stopped.is_set():
                        break
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpg))
                    self.wfile.write(jpg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--fps", type=float)
    ap.add_argument("--width", type=int, default=1920)
    a = ap.parse_args()
    feed = Feed(a.video, a.fps, a.width)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(feed))
    print(f"MJPEG stream on http://127.0.0.1:{a.port}/video.mjpg ({feed.fps:.1f} fps)")
    srv.serve_forever()


if __name__ == "__main__":
    main()
