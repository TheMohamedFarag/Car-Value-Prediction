"""The dashboard's custom look: banner, cards, result panel and price meter.

Colours, fonts and corners come from ``.streamlit/config.toml``. The CSS here
only adds what the theme cannot do, and hooks onto widget ``key``s
(``.st-key-...``). Card surfaces are tints of the current text colour, so the
same rules work in the light and the dark theme.

Everything placed into HTML goes through :func:`html.escape`.
"""
from __future__ import annotations

from html import escape

import streamlit as st

from src.main.dashboard import money

TEAL, GREEN, BLUE, AMBER = "#12B5A0", "#1FA971", "#3B82F6", "#F5A524"
VERDICT_COLOURS = {"Good Deal": GREEN, "Fair Price": BLUE, "Overpriced": AMBER}

STYLE = f"""
<style>
.cvp-hero {{
  position: relative; overflow: hidden; border-radius: 1.4rem; padding: 2rem 2.2rem 2.3rem;
  color: #F4FAFB; margin-bottom: .4rem;
  background: radial-gradient(900px 300px at 88% -20%, rgba(94,234,212,.38), transparent 60%),
              linear-gradient(118deg, #07101E 0%, #0C2C38 48%, #0B6F66 100%);
  box-shadow: 0 18px 40px -22px rgba(6, 95, 88, .75);
}}
.cvp-hero::after {{  /* the road */
  content: ""; position: absolute; left: 0; right: 0; bottom: .8rem; height: 4px;
  background: repeating-linear-gradient(90deg, {AMBER} 0 34px, transparent 34px 62px);
  opacity: .85;
}}
.cvp-eyebrow {{ color: {AMBER}; font-size: .78rem; font-weight: 800; letter-spacing: .2em;
  text-transform: uppercase; }}
.cvp-hero h1 {{ color: #FFFFFF; font-size: clamp(1.7rem, 3.4vw, 2.7rem); font-weight: 800;
  line-height: 1.12; margin: .45rem 0 .5rem; padding: 0; }}
.cvp-hero p {{ margin: 0; max-width: 44rem; color: #C9E4E4; font-size: 1.02rem; }}
.cvp-chips {{ display: flex; flex-wrap: wrap; gap: .6rem; margin-top: 1.1rem; }}
.cvp-chip {{ background: rgba(255,255,255,.09); border: 1px solid rgba(255,255,255,.18);
  border-radius: 2rem; padding: .35rem .9rem; font-size: .86rem; color: #E8F6F6; }}
.cvp-chip b {{ color: #FFFFFF; font-size: 1rem; margin-right: .3rem; }}

[class*="st-key-card_"] {{
  background: color-mix(in srgb, {TEAL} 5%, transparent);
  border: 1px solid color-mix(in srgb, {TEAL} 22%, transparent);
  border-radius: 1.2rem; padding: 1.15rem 1.25rem 1.35rem;
}}
[class*="st-key-kpis_"] [data-testid="stMetric"] {{
  position: relative; overflow: hidden; border-radius: 1.1rem;
  background: color-mix(in srgb, {TEAL} 7%, transparent);
  border: 1px solid color-mix(in srgb, {TEAL} 28%, transparent);
  transition: transform .18s ease, box-shadow .18s ease;
}}
[class*="st-key-kpis_"] [data-testid="stMetric"]::before {{
  content: ""; position: absolute; inset: 0 auto 0 0; width: 5px;
  background: linear-gradient({TEAL}, {AMBER});
}}
[class*="st-key-kpis_"] [data-testid="stMetric"]:hover {{
  transform: translateY(-3px); box-shadow: 0 12px 26px -18px {TEAL};
}}
.cvp-step {{ display: flex; align-items: center; gap: .65rem; font-weight: 800;
  font-size: 1.05rem; }}
.cvp-step span {{ display: inline-grid; place-items: center; width: 1.9rem; height: 1.9rem;
  border-radius: 50%; color: #FFFFFF; font-size: .9rem;
  background: linear-gradient(135deg, {TEAL}, #0B6F66); }}

.st-key-check_price button {{
  background: linear-gradient(90deg, #0B7A70, {TEAL}); border: 0; min-height: 3.2rem;
  color: #FFFFFF; box-shadow: 0 12px 24px -14px {TEAL};
  transition: transform .15s ease, filter .15s ease;
}}
.st-key-check_price button:hover {{ transform: translateY(-2px); filter: brightness(1.08);
  color: #FFFFFF; }}
.st-key-check_price button:disabled {{ filter: grayscale(1); opacity: .5; transform: none; }}
.st-key-check_price button p {{ font-size: 1.1rem; font-weight: 800; }}

.cvp-result {{ border-radius: 1.4rem; padding: 1.5rem 1.7rem 1.2rem; color: #F4FAFB;
  background: linear-gradient(140deg, #0A1424 0%, #0C3640 100%);
  border: 1px solid rgba(94,234,212,.28); animation: cvp-rise .45s ease both; }}
@keyframes cvp-rise {{ from {{ opacity: 0; transform: translateY(10px); }} to {{ opacity: 1; }} }}
@media (prefers-reduced-motion: reduce) {{
  .cvp-result {{ animation: none; }}
  [class*="st-key-"] [data-testid="stMetric"], .st-key-check_price button {{ transition: none; }}
}}
.cvp-top {{ display: flex; flex-wrap: wrap; justify-content: space-between; gap: 1rem; }}
.cvp-car {{ color: #9FD8D2; font-weight: 700; }}
.cvp-price {{ font-size: clamp(2.6rem, 6vw, 3.9rem); font-weight: 800; line-height: 1.05;
  color: #FFFFFF; }}
.cvp-sub {{ color: #B9D3D6; font-size: .92rem; }}
.cvp-badge {{ align-self: flex-start; border-radius: 2rem; padding: .55rem 1.2rem;
  font-weight: 800; font-size: 1.15rem; color: #07101E; }}
.cvp-meter {{ position: relative; height: 8rem; margin: 1.1rem 1.6rem 0; }}
.cvp-zone {{ position: absolute; top: 3.35rem; height: .95rem; }}
.cvp-zone:first-child {{ border-radius: 1rem 0 0 1rem; }}
.cvp-range {{ position: absolute; top: 4.6rem; height: .55rem; border: 2px solid #9FD8D2;
  border-top: 0; }}
.cvp-mark {{ position: absolute; transform: translateX(-50%); white-space: nowrap;
  text-align: center; font-size: .85rem; font-weight: 700; }}
.cvp-pin {{ position: absolute; top: 2.95rem; width: 4px; height: 1.75rem; margin-left: -2px;
  border-radius: 2px; background: #FFFFFF; box-shadow: 0 0 0 2px #0A1424; }}
.cvp-tick {{ position: absolute; top: 3.35rem; width: 2px; height: .95rem; margin-left: -1px;
  background: #07101E; }}
.cvp-legend {{ display: flex; flex-wrap: wrap; gap: 1.1rem; font-size: .8rem; color: #B9D3D6; }}
.cvp-legend i {{ display: inline-block; width: .75rem; height: .75rem; border-radius: 3px;
  margin-right: .35rem; vertical-align: -1px; }}
</style>
"""


def inject_style() -> None:
    """Add the dashboard's CSS to the page."""
    st.html(STYLE)


def hero(eyebrow: str, title: str, text: str, chips: list[tuple[str, str]]) -> None:
    """The banner at the top of every page. ``chips`` are ``(value, label)`` pairs."""
    pills = "".join(f'<span class="cvp-chip"><b>{escape(v)}</b>{escape(k)}</span>'
                    for v, k in chips)
    st.html(f'<div class="cvp-hero"><div class="cvp-eyebrow">{escape(eyebrow)}</div>'
            f"<h1>{escape(title)}</h1><p>{escape(text)}</p>"
            f'<div class="cvp-chips">{pills}</div></div>')


def card(name: str):
    """A rounded panel; ``name`` must be unique on the page."""
    return st.container(key=f"card_{name}", height="stretch")


def kpis(name: str):
    """A row of highlighted metric tiles."""
    return st.container(key=f"kpis_{name}")


def step(number: int, title: str) -> None:
    """A numbered card heading."""
    st.html(f'<div class="cvp-step"><span>{number}</span>{escape(title)}</div>')


def meter_scale(price: float, low: float, high: float, asking: float | None,
                good_below: float, over_above: float) -> dict[str, float]:
    """Positions (percent of the meter's width) of every mark on the price meter.

    The scale always covers the likely range and both verdict limits. An asking
    price far outside it is pinned to the end rather than squashing the rest.
    """
    start = min(low, price * good_below) * 0.85
    end = max(high, price * over_above) * 1.08
    if asking:
        start = max(min(start, asking * 0.95), start * 0.6)
        end = min(max(end, asking * 1.05), end * 1.5)

    def at(value: float) -> float:
        return round(min(max((value - start) / (end - start) * 100, 0.0), 100.0), 2)

    out = {"good": at(price * good_below), "over": at(price * over_above), "price": at(price),
           "low": at(low), "high": at(high)}
    if asking:
        out["asking"] = at(asking)
    return out


def result_html(car: str, price: float, low: float, high: float, asking: float | None,
                verdict: str | None, good_below: float, over_above: float,
                covered: int) -> str:
    """The result panel: estimate, verdict badge and the price meter."""
    p = meter_scale(price, low, high, asking, good_below, over_above)

    def label_at(value: float) -> float:
        return min(max(value, 4.0), 96.0)  # keep labels inside the panel

    zones = "".join(
        f'<div class="cvp-zone" style="left:{a}%;width:{b - a}%;background:{c}"></div>'
        for a, b, c in ((0, p["good"], GREEN), (p["good"], p["over"], BLUE),
                        (p["over"], 100, AMBER)))
    if asking:
        marks = (f'<div class="cvp-mark" style="left:{label_at(p["asking"])}%;top:0">'
                 f"Asking<br>{money(asking)}</div>"
                 f'<div class="cvp-pin" style="left:{p["asking"]}%"></div>')
    else:
        marks = (f'<div class="cvp-mark" style="left:{label_at(p["price"])}%;top:.2rem">'
                 f"Estimate<br>{money(price)}</div>"
                 f'<div class="cvp-pin" style="left:{p["price"]}%"></div>')
    if asking:  # show where the estimate sits relative to the asking price
        marks += f'<div class="cvp-tick" style="left:{p["price"]}%"></div>'
    badge = ""
    if verdict:
        badge = (f'<div class="cvp-badge" style="background:{VERDICT_COLOURS[verdict]}">'
                 f"{escape(verdict)}</div>")
    description = f"Estimate {money(price)}, likely range {money(low)} to {money(high)}"
    if asking:
        description += f", asking {money(asking)}: {verdict}"
    return (
        f'<div class="cvp-result"><div class="cvp-top"><div>'
        f'<div class="cvp-car">{escape(car)}</div>'
        f'<div class="cvp-sub">Fair price estimate</div>'
        f'<div class="cvp-price">{money(price)}</div>'
        f'<div class="cvp-sub">Likely {money(low)} to {money(high)}: about {covered}% of '
        f"comparable listings fell inside such a range in testing.</div></div>{badge}</div>"
        f'<div class="cvp-meter" role="img" aria-label="{escape(description)}">{zones}{marks}'
        f'<div class="cvp-range" style="left:{p["low"]}%;width:{p["high"] - p["low"]}%"></div>'
        f'<div class="cvp-mark" style="left:{label_at((p["low"] + p["high"]) / 2)}%;top:5.4rem">'
        f"Likely range</div></div>"
        f'<div class="cvp-legend"><span><i style="background:{GREEN}"></i>Good Deal: '
        f'{money(price * good_below)} or less</span><span><i style="background:{BLUE}"></i>'
        f'Fair Price: in between</span><span><i style="background:{AMBER}"></i>Overpriced: '
        f"{money(price * over_above)} or more</span>"
        + ("<span>Dark line on the bar: the estimate</span>" if asking else "")
        + "</div></div>")
