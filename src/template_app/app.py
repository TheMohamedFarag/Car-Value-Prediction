"""Flask web application: API endpoints around the production prediction pipeline.

Endpoints:
    GET  /            list of endpoints
    GET  /health      is the model loadable?
    GET  /model-info  model name, parameters and test metrics
    POST /predict     one car (JSON object), a list of cars, or {"records": [...]};
                      an optional asking_price adds a deal verdict

The app only translates HTTP to :func:`src.main.predict.predict_price`; cleaning,
validation and the model live in ``src/main``.
"""
from __future__ import annotations

from typing import Any

from flask import Flask, Response, jsonify, request

from src.conf.config import get_config
from src.main.predict import load_metadata, load_model, predict_price
from src.utils.logger import get_logger

log = get_logger(__name__)


def _error(message: str, status: int) -> tuple[Response, int]:
    log.warning("API error %d: %s", status, message)
    return jsonify({"error": message}), status


def _records(payload: Any) -> list[dict[str, Any]]:
    """Normalise the accepted body shapes to a list of car dictionaries."""
    if isinstance(payload, dict) and "records" in payload:
        payload = payload["records"]
    if isinstance(payload, dict):
        payload = [payload]
    if not isinstance(payload, list) or not payload:
        raise ValueError("Send a JSON object, a list of objects, or {\"records\": [...]}.")
    if not all(isinstance(r, dict) and r for r in payload):
        raise ValueError("Every record must be a non-empty JSON object.")
    return payload


def create_app() -> Flask:
    """Build the Flask application.

    Returns:
        A configured :class:`flask.Flask` instance.
    """
    app = Flask(__name__)
    limit = get_config()["api"]["max_records"]

    @app.get("/")
    def index() -> Response:
        return jsonify({"name": get_config()["app"]["title"],
                        "endpoints": {"GET /health": "service status",
                                      "GET /model-info": "model and metrics",
                                      "POST /predict": "estimate car prices"}})

    @app.get("/health")
    def health() -> Any:
        try:
            load_model()
        except FileNotFoundError as exc:
            return _error(str(exc), 503)
        return jsonify({"status": "ok"})

    @app.get("/model-info")
    def model_info() -> Any:
        try:
            meta = load_metadata()
        except FileNotFoundError as exc:
            return _error(str(exc), 503)
        keys = ("model", "params", "cv_metrics", "test_metrics", "input_columns", "exported_at")
        return jsonify({k: meta[k] for k in keys})

    @app.post("/predict")
    def predict() -> Any:
        payload = request.get_json(silent=True)
        if payload is None:
            return _error("Body must be valid JSON with Content-Type application/json.", 400)
        try:
            records = _records(payload)
            if len(records) > limit:
                return _error(f"At most {limit} records per request.", 413)
            result = predict_price(records)
        except ValueError as exc:
            return _error(str(exc), 400)
        except FileNotFoundError as exc:
            return _error(str(exc), 503)
        predictions = [{"predicted_price": round(float(p)), "price_low": round(float(lo)),
                        "price_high": round(float(hi))}
                       for p, lo, hi in zip(result.price, result.low, result.high)]
        if result.verdicts is not None:  # an asking_price was sent
            for row, asking, verdict in zip(predictions, result.asking, result.verdicts):
                if verdict:
                    row.update(asking_price=round(float(asking)), verdict=verdict,
                               difference=round(float(asking)) - row["predicted_price"])
        log.info("API /predict: %d record(s)", len(predictions))
        return jsonify({"predictions": predictions, "warnings": result.warnings})

    return app
