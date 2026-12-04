"""Flask API and command-line entry point."""
from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("flask")

from src.template_app import create_app  # noqa: E402

CAR = {"make": "toyota", "model": "camry", "year": 2015, "mileage": 90000}


@pytest.fixture()
def client(real_model: Any) -> Any:
    app = create_app()
    app.testing = True
    return app.test_client()


def test_index_and_health(client: Any) -> None:
    assert "POST /predict" in client.get("/").get_json()["endpoints"]
    assert client.get("/health").get_json() == {"status": "ok"}


def test_model_info(client: Any) -> None:
    body = client.get("/model-info").get_json()
    assert body["model"] == "xgboost" and body["test_metrics"]["r2"] > 0.75


@pytest.mark.parametrize("payload,n", [(CAR, 1), ([CAR, CAR], 2), ({"records": [CAR]}, 1)])
def test_predict_shapes(client: Any, payload: Any, n: int) -> None:
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    preds = response.get_json()["predictions"]
    assert len(preds) == n and preds[0]["price_low"] <= preds[0]["predicted_price"]


@pytest.mark.parametrize("payload", [[], {}, [1, 2], "text", {"records": []}])
def test_predict_rejects_bad_input(client: Any, payload: Any) -> None:
    response = client.post("/predict", json=payload)
    assert response.status_code == 400 and "error" in response.get_json()


def test_predict_rejects_non_json(client: Any) -> None:
    response = client.post("/predict", data="not json", content_type="text/plain")
    assert response.status_code == 400


def test_predict_limit(client: Any) -> None:
    from src.conf.config import get_config

    too_many = [CAR] * (get_config()["api"]["max_records"] + 1)
    assert client.post("/predict", json=too_many).status_code == 413


def test_cli_parser() -> None:
    from run import build_parser

    args = build_parser().parse_args(["predict", "--make", "ford", "--year", "2012"])
    assert args.make == "ford" and args.year == "2012" and args.csv is None


def test_predict_with_asking_price(client: Any) -> None:
    body = client.post("/predict", json={**CAR, "asking_price": 90000}).get_json()
    row = body["predictions"][0]
    assert row["verdict"] == "Overpriced" and row["difference"] > 0
    assert "verdict" not in client.post("/predict", json=CAR).get_json()["predictions"][0]
