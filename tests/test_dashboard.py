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


def test_plain_escapes_markdown_and_keeps_the_text() -> None:
    from src.main.dashboard import plain

    text = "asking $18,000: [x](http://a.b) *bold*"
    escaped = plain(text)
    assert chr(92) + "1" not in escaped and escaped.replace(chr(92), "") == text
    assert escaped.startswith("asking " + chr(92) + "$18,000" + chr(92) + ":")


def test_downloads_cannot_run_formulas() -> None:
    import pandas as pd

    from src.main.dashboard import csv_safe

    out = csv_safe(pd.DataFrame({"=cmd": ["=1+1", "+2", "-3", "@x", "camry"], "n": [-1, 2, 3, 4, 5]}))
    assert list(out.columns) == ["'=cmd", "n"]
    assert out["'=cmd"].tolist() == ["'=1+1", "'+2", "'-3", "'@x", "camry"]
    assert out["n"].tolist() == [-1, 2, 3, 4, 5]


@pytest.mark.parametrize("page", ["market_insights", "model_performance", "price_check"])
def test_page_shows_no_error_or_warning(page: str, real_model: Any) -> None:
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(PROJECT_ROOT / "streamlit_app.py"), default_timeout=60)
    app.switch_page(f"app_pages/{page}.py").run()
    assert not app.exception
    assert not app.error, [e.value for e in app.error]
    assert not app.warning, [w.value for w in app.warning]


def test_every_make_prices_its_top_models_cleanly(real_model: Any) -> None:
    from src.main.compatibility import CASCADE, load_compatibility

    model, meta = real_model
    compat = load_compatibility()
    cars = []
    for make in compat.makes():
        for name in compat.models(make)[:3]:
            lo, hi = compat.year_range(make, name)
            car = {"make": compat.label(make), "model": compat.label(make, name),
                   "year": min(max(2015, lo), hi), "mileage": 90000, "condition": "good",
                   "title_status": "clean"}
            for field in CASCADE:
                car[field] = compat.options(make, name, car, field, car["year"])[0]
            cars.append(car)
    result = predict_price(cars, model, meta)
    assert not result.warnings, result.warnings
    assert (result.price > 500).all() and (result.low < result.price).all()


def test_names_are_readable() -> None:
    from src.main.labels import make_name, model_name, value_name

    assert make_name("land_rover") == "Land Rover" and make_name("bmw") == "BMW"
    assert model_name("ford", "f150 supercrew") == "F-150 SuperCrew"
    assert model_name("honda", "crv exl") == "CR-V EXL"
    assert model_name("mercedes-benz", "cclass") == "C-Class"
    assert value_name("drive", "4wd") == "4WD / AWD" and value_name("type", "mini-van") == "Minivan"
    assert value_name("fuel", "unknown") == "Not sure"


def test_price_meter_positions_are_ordered_and_inside() -> None:
    from src.main.ui import meter_scale

    for asking in (None, 100, 9000, 10000, 16000, 5_000_000):
        p = meter_scale(10000, 6700, 13400, asking, 0.9, 1.1)
        assert all(0 <= v <= 100 for v in p.values()), (asking, p)
        assert p["low"] < p["good"] < p["price"] < p["over"] < p["high"]
        if asking:
            assert (asking <= 9000) == (p["asking"] <= p["good"])
            assert (asking >= 11000) == (p["asking"] >= p["over"])


def test_result_panel_escapes_typed_names() -> None:
    from src.main.ui import result_html

    html = result_html('2015 <img src=x onerror=alert(1)>', 10000, 6700, 13400, 16000,
                       "Overpriced", 0.9, 1.1, 80)
    assert "<img" not in html and "&lt;img" in html
    assert "Overpriced" in html and "$10,000" in html and "$16,000" in html
