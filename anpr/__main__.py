"""Entry point: ``python -m anpr [--host 0.0.0.0] [--port 8000] [--config config.json]``."""
from __future__ import annotations

import argparse
import logging


def main() -> None:
    ap = argparse.ArgumentParser(description="Mini ANPR Traffic Monitor")
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    ap.add_argument("--config", help="path to config.json")
    ap.add_argument("--device", help="auto | cpu | cuda | cuda:0 | mps")
    ap.add_argument("--no-preload", action="store_true", help="load models on first use instead of at startup")
    ap.add_argument("--log-level", default="INFO")
    a = ap.parse_args()
    logging.basicConfig(level=a.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    import uvicorn

    from .api.app import create_app
    from .config import load_settings

    over = {}
    if a.device:
        over["device"] = a.device
    s = load_settings(a.config, **over)
    if a.host:
        s.host = a.host
    if a.port:
        s.port = a.port
    app = create_app(s, preload_models=not a.no_preload)
    print(f"\n  Mini ANPR dashboard: http://{'localhost' if s.host in ('0.0.0.0', '127.0.0.1') else s.host}:{s.port}\n")
    uvicorn.run(app, host=s.host, port=s.port, log_level=a.log_level.lower(), ws_ping_interval=20)


if __name__ == "__main__":
    main()
