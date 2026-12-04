"""Entry point of the project for the Flask application.

Run:  ``python run_app.py``  then call http://127.0.0.1:5000/

Host and port come from ``src/conf/design.json`` -> ``api``. The environment
variables ``CVP_API_HOST`` / ``CVP_API_PORT`` override them (Docker sets the host
to ``0.0.0.0`` so the port can be published).
"""
from __future__ import annotations

import os

from src.conf.config import get_config
from src.template_app import create_app
from src.utils.logger import get_logger

log = get_logger("run_app")
app = create_app()


def main() -> None:
    """Start the development server."""
    api = get_config()["api"]
    host = os.environ.get("CVP_API_HOST", api["host"])
    port = int(os.environ.get("CVP_API_PORT", api["port"]))
    log.info("Starting Flask API on %s:%d", host, port)
    app.run(host=host, port=port, debug=False)


if __name__ == "__main__":
    main()
