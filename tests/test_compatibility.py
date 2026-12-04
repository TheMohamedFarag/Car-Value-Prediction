"""Which details go together, and the dependent dropdowns on the Price check page."""
from __future__ import annotations

from typing import Any

import pytest

from src.conf.config import PROJECT_ROOT

CAMRY = dict(make="toyota", model="camry", year=2015, type="sedan", fuel="gas",
             cylinders="4 cylinders", drive="fwd", transmission="automatic")


@pytest.fixture(scope="module")
def compat() -> Any:
    from src.main.compatibility import load_compatibility

    c = load_compatibility()
    if c is None:
        pytest.skip("run `python -m src.main.compatibility` first")
    return c


def opts(compat: Any, make: str, model: str, field: str, **chosen: str) -> list[str]:
    m, d = compat.keys(make, model)
    return compat.options(m, d, chosen, field)


def test_electric_cars_have_no_cylinders(compat: Any) -> None:
    assert opts(compat, "tesla", "model 3", "fuel")[:-2] == ["electric"]
    assert opts(compat, "tesla", "model 3", "cylinders", fuel="electric")[:-2] == ["none"]
    assert "none" not in opts(compat, "toyota", "camry", "cylinders", fuel="gas")


def test_body_types_follow_the_model(compat: Any) -> None:
    assert "hatchback" not in opts(compat, "toyota", "camry", "type")
    assert "hatchback" in opts(compat, "honda", "civic", "type")
    assert "pickup" in opts(compat, "ford", "f-150", "type")


def test_options_always_allow_not_sure(compat: Any) -> None:
    for field in ("type", "fuel", "cylinders", "drive", "transmission"):
        assert opts(compat, "toyota", "camry", field)[-2:] == ["other", "unknown"]


def test_consistent_car_passes(compat: Any) -> None:
    assert compat.check(CAMRY) == []
    assert compat.check({**CAMRY, "type": "unknown", "cylinders": "unknown"}) == []


@pytest.mark.parametrize("change,fragment", [
    ({"type": "pickup"}, "Body type 'Pickup'"),
    ({"model": "civic"}, "sold by Honda"),
    ({"year": 1960}, "Year 1960"),
    ({"make": "tesla", "model": "model 3", "year": 2020, "fuel": "electric",
      "cylinders": "6 cylinders"}, "Cylinders '6 cylinders'"),
])
def test_inconsistent_cars_are_flagged(compat: Any, change: dict, fragment: str) -> None:
    assert any(fragment in issue for issue in compat.check({**CAMRY, **change}))


def test_bad_value_does_not_cascade(compat: Any) -> None:
    issues = compat.check({**CAMRY, "make": "tesla", "model": "model 3", "year": 2020,
                           "fuel": "electric", "cylinders": "6 cylinders", "drive": "rwd"})
    assert len(issues) == 1


def test_predictions_report_consistency(real_model: Any) -> None:
    from src.main.predict import predict_price

    model, meta = real_model
    res = predict_price([CAMRY, {**CAMRY, "type": "pickup"}], model, meta)
    assert res.issues[0] == [] and res.issues[1]
    frame = res.to_frame()
    assert frame.loc[0, "consistency"] == "ok" and "Pickup" in frame.loc[1, "consistency"]
    assert any("do not go together" in w for w in res.warnings)


def _page() -> Any:
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(PROJECT_ROOT / "streamlit_app.py"), default_timeout=60)
    app.switch_page("app_pages/price_check.py").run()
    assert not app.exception
    return app


def test_dropdowns_follow_the_make(real_model: Any) -> None:
    app = _page()
    assert "Hatchback" not in app.selectbox(key="pc_type").options  # shown labels
    app.selectbox(key="pc_make").set_value("tesla").run()
    assert not app.exception
    assert app.selectbox(key="pc_fuel").value == "electric"
    assert app.selectbox(key="pc_cylinders").value == "none"
    assert [o for o in app.selectbox(key="pc_fuel").options if o not in ("Other", "Not sure")] \
        == ["Electric"]
    assert any("changed to" in i.value for i in app.info)
    assert not app.error


def test_typed_model_from_another_make_is_blocked(real_model: Any) -> None:
    app = _page()
    app.selectbox(key="pc_model").set_value("__other__").run()
    app.text_input(key="pc_custom").input("civic").run()
    assert any("sold by Honda" in e.value for e in app.error)
    assert next(b for b in app.button if b.label == "Check price").disabled


def at(compat: Any, make: str, model: str, field: str, year: int, **chosen: str) -> list[str]:
    m, d = compat.keys(make, model)
    return compat.options(m, d, chosen, field, year)[:-2]


@pytest.mark.parametrize("make,model,year", [
    ("ford", "f-150", 2018), ("chevrolet", "silverado 1500", 2018), ("ram", "1500", 2018),
    ("toyota", "tacoma", 2018), ("chevrolet", "tahoe", 2018), ("ford", "f-250", 2015),
    ("tesla", "model 3", 2021), ("porsche", "911", 2015), ("ford", "mustang", 2016),
])
def test_rear_drive_based_cars_never_offer_front_drive(compat: Any, make: str, model: str,
                                                       year: int) -> None:
    assert at(compat, make, model, "drive", year) and "fwd" not in at(compat, make, model, "drive", year)


def test_drive_follows_the_model_year(compat: Any) -> None:
    assert at(compat, "toyota", "camry", "drive", 2015) == ["fwd"]
    assert set(at(compat, "toyota", "camry", "drive", 2022)) == {"fwd", "4wd"}


def test_trim_names_do_not_narrow_the_model(compat: Any) -> None:
    assert "6 cylinders" in at(compat, "toyota", "tacoma sr5", "cylinders", 2018)
    assert "4wd" in at(compat, "infiniti", "g37", "drive", 2012)
    assert at(compat, "bmw", "x1 xdrive28i", "drive", 2016) == ["4wd"]
    assert "sedan" not in at(compat, "bmw", "x1 xdrive28i", "type", 2016)


@pytest.mark.parametrize("make,model", [
    ("ford", "f150"), ("toyota", "camry"), ("honda", "civic"), ("chevrolet", "silverado 1500"),
    ("tesla", "model 3"), ("ford", "maverick"), ("gmc", "topkick"), ("bmw", "3series"),
])
def test_every_selectable_car_passes_the_check(compat: Any, make: str, model: str) -> None:
    m, d = compat.keys(make, model)
    lo, hi = compat.year_range(m, d)
    for year in (lo, hi):
        cars = [{}]
        for field in ("type", "fuel", "cylinders", "drive", "transmission"):
            cars = [{**car, field: v} for car in cars
                    for v in (compat.options(m, d, car, field, year)[:-2] or ["unknown"])]
        for car in cars:
            assert compat.check({"make": make, "model": model, "year": year, **car}) == []


@pytest.mark.parametrize("make,model,year,absent", [
    ("honda", "accord", 2020, "coupe"), ("toyota", "camry", 2015, "wagon"),
    ("ford", "mustang", 2018, "hatchback"), ("chevrolet", "spark", 2018, "sedan"),
])
def test_body_styles_follow_the_year(compat: Any, make: str, model: str, year: int,
                                     absent: str) -> None:
    assert absent not in at(compat, make, model, "type", year)


def test_old_bodies_are_still_offered_for_old_years(compat: Any) -> None:
    assert "coupe" in at(compat, "honda", "accord", "type", 2015)
    assert "wagon" in at(compat, "toyota", "camry", "type", 1995)


def test_year_slider_stays_inside_production_years(compat: Any) -> None:
    assert compat.year_range(*compat.keys("ford", "crown victoria"))[1] <= 2012
    assert compat.year_range(*compat.keys("tesla", "model 3"))[0] >= 2016


def test_junk_names_are_not_listed(compat: Any) -> None:
    listed = {m for make in compat.makes() for m in compat.models(make)}
    assert not listed & {"2012", "dr", "altima 2", "davidson"}
    assert {"datsun", "morgan", "harley-davidson"}.isdisjoint(compat.makes())
    assert "panamera 4" in compat.models("porsche") or "panamera" in compat.models("porsche")
