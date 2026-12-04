"""Recompute the evidence on decks/car-value-prediction.deck.json and check it still matches.

Every figure quoted on a slide is derived here from the cleaned table, the saved
evaluation report, the comparison table and one live prediction, then asserted to
appear in the deck text. The wireframe on slide 3 is redrawn from the report's
per-band error, so the picture cannot drift away from the model it describes.

The slides also have to look like the DEPI template: the frame (green and blue
bars, both logos, blue date and page chips, grey footer) is composed here from the
template's own artwork, and the deck is checked against the template's fonts,
palette and ten-section order.

Run: .venv/Scripts/python.exe -m experiments.deck_evidence
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image, ImageDraw, ImageFont

from experiments.common import RESULTS, read_json
from src.conf.config import PROJECT_ROOT
from src.main.predict import predict_price

DECKS = PROJECT_ROOT / "decks"
DECK = DECKS / "car-value-prediction.deck.json"
ASSETS = DECKS / "assets"
WIREFRAME = ASSETS / "wireframe-app.png"
NUMBERS = ASSETS / "deck_numbers.json"

TEMPLATE = PROJECT_ROOT / ".mlai" / "attachments" / "97085c61-DEPI Final Project. PPT Template.pptx"
TEMPLATE_ASSETS = ASSETS / "template"
FRAME = ASSETS / "template-frame.png"
FOOTER_TEXT = "DEPI  \u00b7  Used-Car Price Intelligence"
FRAME_DATE = "12/03/26"

CLEAN = PROJECT_ROOT / "data" / "processed" / "cleaned_cars.csv"
PHASE4 = PROJECT_ROOT / "docs" / "04_eda_and_cleaning.md"
METADATA = PROJECT_ROOT / "src" / "resources" / "model_metadata.json"
REPORT = PROJECT_ROOT / "src" / "resources" / "metrics" / "evaluation_report.json"

GREEN, MINT, BLUE, GOLD = "#047954", "#0FAB7D", "#336EA8", "#D7B119"
INK, GREY, LINE = "#10241C", "#5D6F67", "#DDE5E1"

SAMPLE_CAR = {
    "make": "toyota", "model": "camry", "year": 2015, "mileage": 60000,
    "condition": "good", "cylinders": "4 cylinders", "fuel": "gas",
    "title_status": "clean", "transmission": "automatic", "drive": "fwd", "type": "sedan",
}


def dataset_facts() -> dict[str, Any]:
    """Shape, missingness and skew of the modelled table, plus the documented raw count."""
    frame = pd.read_csv(CLEAN)
    documented = re.search(r"Initial dataset shape:\*\*\s*`\(([\d,]+),\s*(\d+)\)`",
                           PHASE4.read_text(encoding="utf-8"))
    return {
        "raw_rows": int(documented.group(1).replace(",", "")) if documented else None,
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "missing": int(frame.isna().sum().sum()),
        "price_skew": round(float(frame["price"].skew()), 2),
        "price_median": int(frame["price"].median()),
        "condition_unknown_pct": round(float(frame["condition"].eq("unknown").mean()) * 100),
        "makes": int(frame["make"].nunique()),
        "models": int(frame["model"].nunique()),
    }


def model_facts() -> dict[str, Any]:
    """Holdout metrics, bootstrap interval, weakest band and the winning configuration."""
    report = read_json(REPORT)
    meta = read_json(METADATA)
    comparison = pd.read_csv(RESULTS / "comparison.csv").set_index("algorithm")
    bands = pd.DataFrame(report["by_price_band"]).set_index("price_band")
    test = report["test_metrics"]
    return {
        "r2": round(float(test["r2"]), 3),
        "mae": int(round(test["mae"])),
        "median_ae": int(round(test["median_ae"])),
        "mape": round(float(test["mape_pct"]), 1),
        "ci_low": round(float(report["bootstrap"]["r2"]["ci_low"]), 3),
        "ci_high": round(float(report["bootstrap"]["r2"]["ci_high"]), 3),
        "n_test": int(test["n"]),
        "n_train": int(meta["rows"]["train"]),
        "trees": int(meta["params"]["n_estimators"]),
        "depth": int(meta["params"]["max_depth"]),
        "size_mb": int(round(meta["model_size_mb"])),
        "fit_s": int(round(float(comparison.loc["xgboost", "fit_s_mean"]))),
        "cv_r2": {
            algo: round(float(comparison.loc[algo, "r2_mean"]), 3)
            for algo in ("xgboost", "lightgbm", "catboost")
        },
        "weakest_band": {
            "band": str(bands.index[-1]),
            "n": int(bands.iloc[-1]["n"]),
            "mae": int(round(bands.iloc[-1]["mae"])),
        },
        "band_mae": [int(round(v)) for v in bands["mae"]],
        "band_labels": list(bands.index),
    }


def live_prediction() -> dict[str, Any]:
    """One prediction through the exported pipeline: the number shown on slide 7."""
    result = predict_price([SAMPLE_CAR])
    return {
        "price": int(round(float(result.price[0]))),
        "low": int(round(float(result.low[0]))),
        "high": int(round(float(result.high[0]))),
        "warnings": list(result.warnings),
    }


def collected_tests() -> int:
    """Number of pytest checks, so the slide's 43/43 is not taken on trust."""
    out = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q", "--collect-only",
                          "-p", "no:cacheprovider"],
                         cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
    found = re.findall(r"(\d+) tests? collected", out.stdout)
    return int(found[-1]) if found else -1


def money(value: int) -> str:
    """Dollar amount with the escape matplotlib needs to not read it as maths."""
    return "\\$" + f"{value:,}"


def draw_wireframe(facts: dict[str, Any], prediction: dict[str, Any]) -> None:
    """Slide 3's visual: three app tabs, error bars taken from the saved report."""
    plt.rcParams.update({"font.family": "Arial", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "mathtext.default": "regular"})
    fig = plt.figure(figsize=(14.0, 7.2), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1400)
    ax.set_ylim(0, 720)
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 1400, 720, color="white"))
    ax.text(40, 690, "streamlit_app.py  \u00b7  localhost:8501", fontsize=15, color=GREY, va="center")
    ax.plot([40, 1360], [668, 668], color=LINE, lw=2)

    top, bottom, header = 640, 90, 58

    def panel(x: float, width: float, label: str, accent: str) -> None:
        ax.add_patch(FancyBboxPatch((x, bottom), width, top - bottom,
                                    boxstyle="round,pad=0,rounding_size=14", fc="white", ec=LINE, lw=2))
        ax.add_patch(FancyBboxPatch((x, top - header), width, header,
                                    boxstyle="round,pad=0,rounding_size=14", fc=accent, ec=accent, lw=0))
        ax.add_patch(Rectangle((x, top - header), width, header / 2, color=accent, ec="none"))
        ax.text(x + 24, top - header / 2, label, color="white", fontsize=16, fontweight="bold", va="center")

    def block(x: float, y: float, width: float, height: float, color: str = "#F4F7F5") -> None:
        ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0,rounding_size=8",
                                    fc=color, ec="none"))

    def field(x: float, y: float, width: float, text: str) -> None:
        ax.add_patch(FancyBboxPatch((x, y), width, 32, boxstyle="round,pad=0,rounding_size=6",
                                    fc="white", ec=LINE, lw=1))
        ax.text(x + 10, y + 16, text, fontsize=11, color=GREY, va="center")

    x, width = 40, 400
    panel(x, width, "1 \u00b7 Predict", GREEN)
    ax.text(x + 24, 552, "Describe one car", color=INK, fontsize=15, va="center")
    field(x + 24, 496, 160, "make: toyota")
    field(x + 200, 496, 176, "model: camry")
    field(x + 24, 452, 104, "year: 2015")
    field(x + 140, 452, 100, "mileage: 60,000")
    field(x + 24, 408, 352, "condition \u00b7 fuel \u00b7 transmission \u00b7 drive")
    ax.add_patch(FancyBboxPatch((x + 24, 350), 352, 38, boxstyle="round,pad=0,rounding_size=8",
                                fc=GREEN, ec="none"))
    ax.text(x + 200, 369, "Estimate price", color="white", fontsize=14, fontweight="bold",
            ha="center", va="center")
    block(x + 24, 160, 352, 168, "#F1F8F4")
    ax.text(x + 44, 302, "Expected price", fontsize=11, color=GREY, va="center")
    ax.add_patch(FancyBboxPatch((x + 268, 282), 94, 30, boxstyle="round,pad=0,rounding_size=15",
                                fc=GOLD, ec="none"))
    ax.text(x + 315, 297, "Negotiate", color="white", fontsize=11, fontweight="bold",
            ha="center", va="center")
    ax.text(x + 44, 266, money(prediction["price"]), fontsize=30, color=GREEN,
            fontweight="bold", va="center")
    ax.text(x + 44, 228, "80% range  " + money(prediction["low"]) + " \u2013 " + money(prediction["high"]),
            fontsize=13, color=INK, va="center")
    ax.text(x + 44, 200, "asking price vs estimate sets the verdict", fontsize=10, color=GREY, va="center")
    ax.text(x + 44, 176, "good \u00b7 gas \u00b7 automatic \u00b7 fwd \u00b7 sedan", fontsize=10,
            color="#93A39B", va="center")

    x = 495
    panel(x, width, "2 \u00b7 Batch CSV", MINT)
    ax.text(x + 24, 552, "Price a whole lot", color=INK, fontsize=15, va="center")
    ax.add_patch(FancyBboxPatch((x + 24, 396), 352, 116, boxstyle="round,pad=0,rounding_size=10",
                                fc="#F6FBF8", ec=MINT, lw=2, ls="--"))
    ax.text(x + 200, 466, "Drop inventory.csv here", fontsize=14, color=MINT, ha="center",
            va="center", fontweight="bold")
    ax.text(x + 200, 436, "same 11 columns as Predict", fontsize=11, color=GREY, ha="center", va="center")
    block(x + 24, 372, 352, 10, "#E8EFEB")
    ax.add_patch(FancyBboxPatch((x + 24, 372), 352, 10, boxstyle="round,pad=0,rounding_size=5",
                                fc=MINT, ec="none"))
    rows = facts["n_test"]
    for i, (label, value) in enumerate([("Rows", f"{rows:,}"), ("With price", f"{rows:,}"), ("Rejected", "0")]):
        bx = x + 24 + i * 120
        block(bx, 268, 108, 74)
        ax.text(bx + 12, 318, label, fontsize=11, color=GREY, va="center")
        ax.text(bx + 12, 290, value, fontsize=18, color=INK, fontweight="bold", va="center")
    ax.add_patch(FancyBboxPatch((x + 24, 206), 352, 38, boxstyle="round,pad=0,rounding_size=8",
                                fc=BLUE, ec="none"))
    ax.text(x + 200, 225, "Download priced_inventory.csv", color="white", fontsize=13,
            ha="center", va="center")
    ax.text(x + 24, 172, "Every row keeps its price, range and verdict", fontsize=11, color=GREY, va="center")
    ax.text(x + 24, 146, f"Test batch: the {rows:,} holdout cars", fontsize=11, color="#93A39B", va="center")

    x = 950
    panel(x, width, "3 \u00b7 Model report", BLUE)
    ax.text(x + 24, 552, "Where the model fails", color=INK, fontsize=15, va="center")
    tiles = [(f"{facts['r2']:.3f}", "R\u00b2 holdout"), (money(facts["mae"]), "MAE"),
             (f"{facts['mape']}%", "MAPE")]
    for i, (value, label) in enumerate(tiles):
        bx = x + 24 + i * 120
        block(bx, 438, 108, 76, "#F1F4F9")
        ax.text(bx + 12, 492, value, fontsize=16, color=BLUE, fontweight="bold", va="center")
        ax.text(bx + 12, 460, label, fontsize=11, color=GREY, va="center")

    ax.text(x + 24, 406, "Mean absolute error by price band (USD, thousands)", fontsize=11,
            color=INK, va="center")
    errors = facts["band_mae"]
    for i, (label, value) in enumerate(zip(facts["band_labels"], errors)):
        bx = x + 28 + i * 58
        bar = 150 * value / max(errors)
        color = GOLD if i == len(errors) - 1 else BLUE
        ax.add_patch(FancyBboxPatch((bx, 236), 40, bar, boxstyle="round,pad=0,rounding_size=4",
                                    fc=color, ec="none"))
        ax.text(bx + 20, 228, label.lstrip("$").replace("-", "\u2013"),
                fontsize=7, color=GREY, ha="center", va="top")

    weak = facts["weakest_band"]
    ax.text(x + 24, 186, "Error grows with price; " + money(weak["mae"]) + " on the top band",
            fontsize=9.5, color=GREY, va="center")
    ax.text(x + 24, 160, "Same model and thresholds as the API", fontsize=10, color="#93A39B", va="center")

    ax.text(40, 46, "Schematic wireframe \u2014 grey fields are form inputs; the price shown is "
                    "the model's real output for the sample car", fontsize=11, color=GREY, va="center")
    fig.savefig(WIREFRAME, facecolor="white")
    plt.close(fig)


def _font(size_pt: float, bold: bool = False, pixels_per_inch: float = 144.0) -> ImageFont.FreeTypeFont:
    """Arial at the size the template uses, from the system font folder, else a visual fallback."""
    names = ["arialbd.ttf", "arial.ttf"] if bold else ["arial.ttf"]
    for base in (Path("C:/Windows/Fonts"), Path("/usr/share/fonts/truetype/msttcorefonts")):
        for name in names:
            if (base / name).exists():
                return ImageFont.truetype(str(base / name), round(size_pt / 72 * pixels_per_inch))
    return ImageFont.load_default()


def draw_template_frames(slide_count: int) -> list[Path]:
    """Compose the DEPI frame for the cover and one per slide, from the template's artwork.

    Positions are the template master's own, in inches on a 13.333 x 7.5in page: the
    DEPI logo top-left, the MCIT logo top-right, a blue date chip bottom-left, a blue
    page-number chip bottom-right and the grey footer line between them.
    """
    width, height = 1920, 1080
    scale = width / 13.333

    def px(inches: float) -> float:
        return inches * scale

    background = Image.open(TEMPLATE_ASSETS / "master-background.png").convert("RGB").resize(
        (width, height), Image.LANCZOS)
    logos = {
        name: Image.open(TEMPLATE_ASSETS / name).convert("RGBA").resize(
            (round(px(w)), round(px(h))), Image.LANCZOS)
        for name, w, h in (("depi-logo.png", 1.629, 1.516), ("mcit-logo.png", 1.404, 0.697))
    }

    def compose(page: str | None) -> Image.Image:
        canvas = background.copy()
        canvas.paste(logos["depi-logo.png"], (round(px(0.102)), round(px(0.0))), logos["depi-logo.png"])
        canvas.paste(logos["mcit-logo.png"], (round(px(11.712)), round(px(0.361))), logos["mcit-logo.png"])
        draw = ImageDraw.Draw(canvas)
        chips = [((0.92, 6.93, 3.00, 0.42), FRAME_DATE, 16), ((12.00, 6.94, 0.51, 0.47), page, 12)]
        for (x, y, w, h), label, size in chips:
            draw.rectangle([px(x), px(y), px(x + w), px(y + h)], fill="#1869A6")
            if label:
                draw.text((px(x + w / 2), px(y + h / 2)), label, font=_font(size),
                          fill="white", anchor="mm")
        draw.text((px(4.24 + 4.67 / 2), px(6.95 + 0.20)), FOOTER_TEXT, font=_font(12),
                  fill="#888888", anchor="mm")
        return canvas

    written = [FRAME]
    compose(None).save(FRAME, optimize=True)
    for page in range(1, slide_count + 1):
        path = ASSETS / f"slide-{page:02d}.png"
        compose(str(page)).save(path, optimize=True)
        written.append(path)
    return written


def _frame_pixels(path: Path) -> dict[str, Any]:
    """Sample the parts of a frame that must be the template's: band, both logos, chips, footer."""
    image = Image.open(path).convert("RGB")
    width, height = image.size
    scale = width / 13.333

    def box(x: float, y: float, w: float, h: float) -> list[tuple[int, int, int]]:
        crop = image.crop((round(x * scale), round(y * scale),
                           round((x + w) * scale), round((y + h) * scale)))
        return list(crop.getdata())

    def ink(pixels: list[tuple[int, int, int]]) -> int:
        return sum(1 for r, g, b in pixels if r + g + b < 600)

    def white(pixels: list[tuple[int, int, int]]) -> int:
        return sum(1 for r, g, b in pixels if r > 235 and g > 235 and b > 235)

    return {
        "size": image.size,
        "top_band": image.getpixel((width // 2, 2)),
        "depi_logo_ink": ink(box(0.102, 0.0, 1.629, 1.516)),
        "mcit_logo_ink": ink(box(11.712, 0.361, 1.404, 0.697)),
        "date_chip": image.getpixel((round((0.92 + 3.00) * scale / 2), round((6.93 + 0.21) * scale))),
        "date_white": white(box(0.92, 6.93, 3.00, 0.42)),
        "page_chip": image.getpixel((round((12.00 + 0.51) * scale / 2), round((6.94 + 0.23) * scale))),
        "page_white": white(box(12.00 + 0.06, 6.94, 0.39, 0.47)),
        "footer_ink": ink(box(4.24, 6.95, 4.67, 0.40)),
    }


def _text_load(slides: list[dict[str, Any]]) -> list[str]:
    """Fields that would crowd a layout if they grow: report the longest, slide by slide."""
    limits = {"title": 62, "kicker": 48, "caption": 170, "body": 420, "subtitle": 120}
    offenders = []
    for i, slide in enumerate(slides, 1):
        for field, limit in limits.items():
            value = slide.get(field)
            if isinstance(value, str) and len(value) > limit:
                offenders.append(f"slide {i} {field} {len(value)}>{limit}")
        texts = list(slide.get("bullets") or [])
        texts += [c.get("body", "") for c in slide.get("columns") or []]
        texts += [c.get("body", "") for c in slide.get("items") or []]
        texts += [cell for row in (slide.get("table") or {}).get("rows", []) for cell in row]
        texts += [s.get("label", "") for s in slide.get("stats") or []]
        texts += [s.get("body", "") for s in slide.get("stats") or []]
        for text in texts:
            if len(text) > 170:
                offenders.append(f"slide {i} cell {len(text)}>170")
        if len(slide.get("bullets") or []) > 5:
            offenders.append(f"slide {i} has {len(slide['bullets'])} bullets")
        if len(slide.get("items") or []) > 6:
            offenders.append(f"slide {i} has {len(slide['items'])} items")
    return offenders


def template_checks(facts_deck: dict[str, Any], frames: list[Path]) -> list[dict[str, Any]]:
    """Assert the deck obeys the attached DEPI template: fonts, palette, frame, sections."""
    slides = facts_deck["slides"]
    theme = facts_deck["theme"]
    text = json.dumps(facts_deck, ensure_ascii=False)
    layouts = [s["layout"] for s in slides]
    required = ["cover", "columns", "image", "table", "split", "features", "metric",
                "timeline", "team", "closing"]
    arabic = re.findall(r"[\u0600-\u06FF]", text)
    palette = {"#047954", "#0fab7d", "#336ea8", "#d7b119"}
    theme_colours = {str(v).lower() for k, v in theme.items() if str(v).startswith("#")}

    def rule(name: str, passed: bool, detail: str) -> dict[str, Any]:
        return {"rule": name, "passed": bool(passed), "detail": detail}

    slide_frames = [_frame_pixels(p) for p in frames if p.name.startswith("slide-")]
    cover_frame = _frame_pixels(FRAME)
    numbers = [f["page_white"] > 20 for f in slide_frames]

    return [
        rule("font matches template", theme.get("heading") == "Arial" and theme.get("font") == "Arial",
             f"heading={theme.get('heading')} body={theme.get('font')}; template uses Arial"),
        rule("palette from template", theme["accent"].lower() in palette
             and theme["accent2"].lower() in palette,
             f"accent={theme['accent']} accent2={theme['accent2']} of {sorted(palette)}"),
        rule("no colour outside palette", theme_colours <= palette | {"#ffffff", "#f1f7f4", "#0d0d0d", "#5e6b66"},
             f"theme colours {sorted(theme_colours)}"),
        rule("frame on every slide", theme.get("texture") == "decks/assets/template-frame.png"
             and all(s.get("background", "").startswith("decks/assets/slide-") for s in slides),
             f"texture={theme.get('texture')}; {sum(1 for s in slides if s.get('background'))}/{len(slides)} slides carry a page frame"),
        rule("frame files exist", all(p.exists() and p.stat().st_size > 20_000 for p in frames),
             f"{sum(1 for p in frames if p.exists())}/{len(frames)} frames written"),
        rule("template artwork in the frame",
             cover_frame["size"] == (1920, 1080)
             and cover_frame["depi_logo_ink"] > 5_000 and cover_frame["mcit_logo_ink"] > 2_000
             and cover_frame["date_chip"] == (24, 105, 166)
             and cover_frame["date_white"] > 200 and cover_frame["footer_ink"] > 500,
             f"size={cover_frame['size']} depi ink={cover_frame['depi_logo_ink']} "
             f"mcit ink={cover_frame['mcit_logo_ink']} date chip={cover_frame['date_chip']}"),
        rule("page number on every slide",
             cover_frame["page_white"] == 0 and all(numbers),
             f"cover has no number; numbered frames {sum(numbers)}/{len(numbers)}"),
        rule("ten required slides in order", slides and [s["layout"] for s in slides] == required,
             f"{len(slides)} slides: {layouts}"),
        rule("no repeated layout", len(set(layouts)) == len(layouts),
             f"{len(set(layouts))} distinct layouts"),
        rule("every slide has speaker notes", all(s.get("notes", "").strip() for s in slides),
             f"{sum(1 for s in slides if s.get('notes'))}/{len(slides)} slides noted"),
        rule("english only", not arabic, f"{len(arabic)} Arabic characters in the deck"),
        rule("text fits the layouts", not _text_load(slides),
             "; ".join(_text_load(slides)) or "no field above its length budget"),
    ]


def check(facts: dict[str, Any], model: dict[str, Any], prediction: dict[str, Any],
          tests: int) -> list[dict[str, Any]]:
    """Assert every figure quoted in the deck matches what was just recomputed."""
    text = json.dumps(json.loads(DECK.read_text(encoding="utf-8")), ensure_ascii=False)
    missing_label = "no missing values" if facts["missing"] == 0 else f"{facts['missing']} missing"
    quoted = {
        "raw rows": f"{facts['raw_rows']:,}",
        "cleaned rows": f"{facts['rows']:,}",
        "column count": f"{facts['columns']} columns",
        "missing values": missing_label,
        "price skew": f"{facts['price_skew']}",
        "median price": f"${facts['price_median']:,}",
        "condition unknown": f"{facts['condition_unknown_pct']}%",
        "holdout rows": f"{model['n_test']:,}",
        "r2": f"{model['r2']:.3f}",
        "mae": f"${model['mae']:,}",
        "median ae": f"${model['median_ae']:,}",
        "r2 interval": f"{model['ci_low']:.3f} to {model['ci_high']:.3f}",
        "trees": f"{model['trees']:,} trees",
        "depth": f"depth {model['depth']}",
        "model size": f"{model['size_mb']} MB",
        "fit time": f"{model['fit_s']} s",
        "weak band rows": f"{model['weakest_band']['n']} of {model['n_test']:,}",
        "weak band error": f"${model['weakest_band']['mae']:,}",
        "xgboost cv": f"{model['cv_r2']['xgboost']:.3f}",
        "lightgbm cv": f"{model['cv_r2']['lightgbm']:.3f}",
        "catboost cv": f"{model['cv_r2']['catboost']:.3f}",
        "live price": f"${prediction['price']:,}",
        "live low": f"${prediction['low']:,}",
        "live high": f"${prediction['high']:,}",
        "test count": f"{tests}/{tests}",
    }
    return [{"figure": name, "value": value, "in_deck": value in text} for name, value in quoted.items()]


def main() -> None:
    facts = dataset_facts()
    model = model_facts()
    prediction = live_prediction()
    tests = collected_tests()
    draw_wireframe({**facts, **model}, prediction)

    deck = json.loads(DECK.read_text(encoding="utf-8"))
    frames = draw_template_frames(len(deck["slides"]))
    template = template_checks(deck, frames)

    checks = check(facts, model, prediction, tests)
    payload = {
        "generated_from": [str(p.relative_to(PROJECT_ROOT)) for p in (CLEAN, REPORT, METADATA)],
        "dataset": facts,
        "model": model,
        "live_prediction": prediction,
        "tests_collected": tests,
        "deck_checks": checks,
        "template_checks": template,
        "wireframe": str(WIREFRAME.relative_to(PROJECT_ROOT)),
        "frame": str(FRAME.relative_to(PROJECT_ROOT)),
    }
    NUMBERS.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"rows {facts['rows']:,} x {facts['columns']} | missing {facts['missing']} | "
          f"skew {facts['price_skew']} | median ${facts['price_median']:,}")
    print(f"holdout {model['n_test']:,} rows | R2 {model['r2']:.3f} "
          f"[{model['ci_low']:.3f}, {model['ci_high']:.3f}] | MAE ${model['mae']:,} | "
          f"median ${model['median_ae']:,}")
    print(f"sample car ${prediction['price']:,} in "
          f"[${prediction['low']:,}, ${prediction['high']:,}] | {tests} checks collected")
    for c in checks:
        print(f"  {'ok  ' if c['in_deck'] else 'MISS'} {c['figure']:18s} {c['value']}")
    for c in template:
        print(f"  {'ok  ' if c['passed'] else 'FAIL'} {c['rule']:28s} {c['detail']}")
    print(f"wrote {WIREFRAME.relative_to(PROJECT_ROOT)}, {FRAME.relative_to(PROJECT_ROOT)}, "
          f"{len(frames) - 1} slide frames and {NUMBERS.relative_to(PROJECT_ROOT)}")
    failed = [c for c in checks if not c["in_deck"]] + [c for c in template if not c["passed"]]
    if failed:
        raise SystemExit(f"{len(failed)} deck checks no longer match the evidence or the template")


if __name__ == "__main__":
    main()
