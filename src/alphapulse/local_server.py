from __future__ import annotations

import errno
from http.client import HTTPConnection, HTTPException
import json
import logging
import os
import socket
import sys
from threading import Thread
from time import sleep
import webbrowser

import uvicorn

from . import __version__


LOGGER = logging.getLogger(__name__)


def dashboard_ready(port: int, sample: bool, instance_id: str | None = None) -> bool:
    connection = HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        connection.request("GET", "/health")
        response = connection.getresponse()
        if response.status != 200:
            return False
        data = json.loads(response.read(4096))
        return (isinstance(data, dict) and data.get("app") == "AlphaPulse" and data.get("status") == "ok"
                and data.get("version") == __version__ and data.get("paper_only") is True and data.get("sample") is sample
                and (instance_id is None or data.get("instance_id") == instance_id))
    except (OSError, HTTPException, ValueError):
        return False
    finally:
        connection.close()


def _open(url: str) -> None:
    try:
        if webbrowser.open(url, new=2):
            return
    except (OSError, webbrowser.Error):
        pass
    print(f"[AlphaPulse] Could not open the browser. Open {url} in your browser.", file=sys.stderr, flush=True)


def serve_local(app, port: int, *, browser: bool, sample: bool, reuse: bool, background: bool = False) -> int:
    url = f"http://127.0.0.1:{port}"
    instance_id = app.state.instance_id
    launch_browser = browser and not background and os.getenv("ALPHAPULSE_NO_BROWSER") != "1"

    def announce(message: str, error: bool = False) -> None:
        if background:
            LOGGER.log(logging.ERROR if error else logging.INFO, message)
        else:
            print(message, file=sys.stderr if error else sys.stdout, flush=True)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        if sys.platform == "win32":
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            listener.bind(("127.0.0.1", port))
        except OSError as error:
            unavailable = error.errno in {errno.EADDRINUSE, errno.EACCES} or getattr(error, "winerror", None) in {10013, 10048}
            if reuse and unavailable:
                for _ in range(12):
                    if dashboard_ready(port, sample, instance_id):
                        announce(f"[AlphaPulse] Dashboard already running at {url}")
                        if launch_browser:
                            _open(url)
                        return 0
                    sleep(0.2)
            if unavailable:
                announce(f"[AlphaPulse] Port {port} is unavailable. Try Launch-AlphaPulse.cmd --serve --port 8766 --open-browser.", True)
            else:
                announce(f"[AlphaPulse] Cannot listen on {url}: {error.strerror}", True)
            return 1
        log_config = None if background else uvicorn.config.LOGGING_CONFIG
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_config=log_config, access_log=not background))
        announce(f"AlphaPulse v{__version__} | {url} | PAPER-ONLY")
        if launch_browser:
            def open_when_ready() -> None:
                for _ in range(300):
                    if server.started and dashboard_ready(port, sample, instance_id):
                        _open(url)
                        return
                    if server.should_exit:
                        return
                    sleep(0.1)

            Thread(target=open_when_ready, daemon=True).start()
        server.run(sockets=[listener])
        return int(not server.started)
