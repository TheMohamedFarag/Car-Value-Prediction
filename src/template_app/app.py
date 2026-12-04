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
from src.utils.logger import get_logger, quiet_third_party_warnings

log = get_logger(__name__)

MAX_TEXT = 100                  # longest text value accepted in a record
MAX_BODY_BYTES = 2 * 1024 * 1024  # largest request body accepted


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
    for record in payload:
        for key, value in record.items():
            if value is not None and (isinstance(value, bool)
                                      or not isinstance(value, (str, int, float))):
                raise ValueError(f"'{key[:40]}' must be text or a number.")
            if isinstance(value, str) and len(value) > MAX_TEXT:
                raise ValueError(f"'{key[:40]}' is longer than {MAX_TEXT} characters.")
    return payload


def create_app() -> Flask:
    """Build the Flask application.

    Returns:
        A configured :class:`flask.Flask` instance.
    """
    quiet_third_party_warnings()
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_BODY_BYTES
    limit = get_config()["api"]["max_records"]

    @app.errorhandler(413)
    def too_large(_: Exception) -> tuple[Response, int]:
        return _error("Request body is too large.", 413)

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
        if result.issues is not None:  # details that never occur together
            for row, issues in zip(predictions, result.issues):
                row["consistent"], row["issues"] = not issues, issues
        if result.verdicts is not None:  # an asking_price was sent
            for row, asking, verdict in zip(predictions, result.asking, result.verdicts):
                if verdict:
                    row.update(asking_price=round(float(asking)), verdict=verdict,
                               difference=round(float(asking)) - row["predicted_price"])
        log.info("API /predict: %d record(s)", len(predictions))
        return jsonify({"predictions": predictions, "warnings": result.warnings})

    return app
