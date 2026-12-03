"""Deal verdict, market summary and the three Streamlit pages."""
from __future__ import annotations

from typing import Any

import pytest

from src.conf.config import PROJECT_ROOT, resolve_path
from src.main.predict import predict_price, price_verdict

CAR = {"make": "toyota", "model": "camry", "year": 2015, "mileage": 90000}


@pytest.mark.parametrize("asking,expected", [
    (8000, "Good Deal"), (9000, "Good Deal"), (9001, "Fair Price"), (10000, "Fair Price"),
    (10999, "Fair Price"), (11000, "Overpriced"), (15000, "Overpriced"),
    (None, None), (float("nan"), None), (0, None)])
def test_verdict_boundaries(asking: Any, expected: Any) -> None:
    assert price_verdict(asking, 10000.0) == expected


def test_asking_price_is_not_a_model_input(real_model: Any) -> None:
    model, meta = real_model
    plain = predict_price(CAR, model, meta)
    with_ask = predict_price({**CAR, "asking_price": "$50,000"}, model, meta)
    assert with_ask.price[0] == plain.price[0] and with_ask.verdicts == ["Overpriced"]
    assert not any("asking_price" in w for w in with_ask.warnings)
    frame = with_ask.to_frame()
    assert frame.loc[0, "difference"] == round(50000 - plain.price[0])


def test_market_summary_tables() -> None:
    from src.utils.io import load_json

    path = resolve_path("market_summary")
    if not path.exists():
        pytest.skip("run `python run.py evaluate` first")
    s = load_json(path)
    assert sum(r["listings"] for r in s["price_bands"]) == s["listings"]
    assert s["by_year"] and s["by_make"] and s["by_condition"] and s["by_type"]


@pytest.mark.parametrize("page", ["market_insights", "model_performance", "price_check"])
def test_page_runs(page: str, real_model: Any) -> None:
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(PROJECT_ROOT / "streamlit_app.py"), default_timeout=60)
    app.switch_page(f"app_pages/{page}.py").run()
    assert not app.exception, [e.value for e in app.exception]


def test_price_check_shows_a_verdict(real_model: Any) -> None:
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(PROJECT_ROOT / "streamlit_app.py"), default_timeout=60)
    app.switch_page("app_pages/price_check.py").run()
    ask = next(n for n in app.number_input if n.label.startswith("Asking price"))
    ask.set_value(99000)
    next(b for b in app.button if b.label == "Check price").click().run()
    assert not app.exception
    assert any("negotiate" in w.value.lower() for w in app.warning)
