"""Draws the moving picture in the README: python glft/animate_quotes.py (needs numpy, scipy).

A market maker quotes with the exact solver around a Brownian mid price. Between fills the fill rates
A exp(-k distance) depend on inventory only, so fill times are drawn exactly. The tape scrolls for ever because
it ends where it began: it stops at a fill that brings inventory back to zero, and the mid is a Brownian bridge.
"""
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from typing import Iterator

import numpy as np

from exact_solver import exact_recursion_quotes

# Illustrative, not fitted to any market; prices in ticks, time in seconds.
PARAMETERS = dict(Q=10, gamma=0.2, k=0.3, A=0.9, mid_price_vol=0.4)
ASSETS = Path(__file__).resolve().parent.parent / "assets"
THEMES = {
    "light": dict(ask="#c2571a", bid="#3b6ea8", text="#1f2328", muted="#59636e", grid="#d1d9e0"),
    "dark": dict(ask="#d9702b", bid="#4f86c6", text="#e6edf3", muted="#9198a1", grid="#30363d"),
}
WIDTH_PX, HEIGHT_PX = 880, 372
LEFT_PX, RIGHT_PX = 40, 879  # both charts
PRICE_TOP_PX, PRICE_BOTTOM_PX = 30, 210
INVENTORY_TOP_PX, INVENTORY_BOTTOM_PX = 262, 342
MARGIN_PX = 10  # between the lines and the frame of their chart
PX_PER_S = (RIGHT_PX - LEFT_PX) / 60
PLAYBACK_SPEED = 4  # simulated seconds per real second


@dataclass(frozen=True)
class Fill:
    time_s: float
    is_buy: bool
    inventory_before: int
    inventory_after: int


def simulate_fills(parameters: dict, rng: np.random.Generator) -> Iterator[Fill]:
    """Endless fills of a market maker who starts with no inventory and always quotes optimally."""
    inventories, bid, ask = exact_recursion_quotes(**parameters)
    # No quote at the inventory limit (NaN) means no fills on that side.
    buy_rate = dict(zip(inventories.tolist(), np.nan_to_num(parameters["A"] * np.exp(-parameters["k"] * bid))))
    sell_rate = dict(zip(inventories.tolist(), np.nan_to_num(parameters["A"] * np.exp(-parameters["k"] * ask))))
    time_s, inventory = 0.0, 0
    while True:
        total_rate = buy_rate[inventory] + sell_rate[inventory]
        time_s += rng.exponential(1 / total_rate)
        is_buy = bool(rng.random() * total_rate < buy_rate[inventory])
        after = inventory + (1 if is_buy else -1)
        yield Fill(time_s, is_buy, inventory, after)
        inventory = after


def fills_until_flat(fills: Iterator[Fill], minimum_s: float) -> list[Fill]:
    """The fills up to the first one after minimum_s that leaves no inventory."""
    taken = []
    for fill in fills:
        taken.append(fill)
        if fill.time_s >= minimum_s and fill.inventory_after == 0:
            return taken
    raise ValueError("the fills ended before the inventory was flat")


def brownian_bridge(times_s: np.ndarray, volatility: float, rng: np.random.Generator) -> np.ndarray:
    """Brownian motion at the given times, conditioned to end where it starts."""
    path = np.concatenate([[0.0], np.cumsum(rng.normal(0, volatility * np.sqrt(np.diff(times_s))))])
    return path - path[-1] * (times_s - times_s[0]) / (times_s[-1] - times_s[0])


def svg_path(x_px: np.ndarray, y_px: np.ndarray) -> str:
    """Line through the points, with a gap wherever y is NaN."""
    parts = []
    for is_drawn, run in groupby(zip(x_px, y_px), key=lambda point: not np.isnan(point[1])):
        if is_drawn:
            parts.append("M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in run))
    return "".join(parts)


def horizontal_axis_lines(values, to_px, colour: dict) -> str:
    return "".join(
        f'<path d="M{LEFT_PX} {to_px(v):.1f}H{RIGHT_PX}" stroke="{colour["grid"]}" stroke-width=".7"/>'
        f'<text x="{LEFT_PX - 8}" y="{to_px(v) + 4:.1f}" text-anchor="end">{f"{v:d}".replace("-", "−")}</text>'
        for v in values)


def draw_tape(theme: str, seed: int) -> str:
    colour = THEMES[theme]
    rng = np.random.default_rng(seed)
    fills = fills_until_flat(simulate_fills(PARAMETERS, rng), minimum_s=300)
    end_s = fills[-1].time_s
    inventories, bid, ask = exact_recursion_quotes(**PARAMETERS)
    row_of = {inventory: row for row, inventory in enumerate(inventories.tolist())}

    # Each fill time appears twice, before and after the fill, so that quotes and inventory jump there.
    fill_times = np.array([fill.time_s for fill in fills])
    unique_times = np.union1d(np.arange(0, end_s, 0.3), fill_times)
    unique_mid = brownian_bridge(unique_times, PARAMETERS["mid_price_vol"], rng)
    times = np.sort(np.concatenate([unique_times, fill_times]))
    mid = np.interp(times, unique_times, unique_mid)
    held = np.array([0] + [fill.inventory_after for fill in fills])
    inventory = held[np.searchsorted(fill_times, times, side="left")]
    second_of_pair = np.concatenate([[False], np.diff(times) == 0])
    inventory[second_of_pair] = held[np.searchsorted(fill_times, times[second_of_pair], side="right")]
    rows = np.array([row_of[q] for q in inventory.tolist()])
    bid_price, ask_price = mid - bid[rows], mid + ask[rows]

    low, high = np.nanmin(bid_price), np.nanmax(ask_price)
    largest = int(max(abs(held)))

    def price_px(price):
        inner_height = PRICE_BOTTOM_PX - PRICE_TOP_PX - 2 * MARGIN_PX
        return PRICE_BOTTOM_PX - MARGIN_PX - (price - low) / (high - low) * inner_height

    def inventory_px(q):
        inner_height = INVENTORY_BOTTOM_PX - INVENTORY_TOP_PX - 2 * MARGIN_PX
        return (INVENTORY_TOP_PX + INVENTORY_BOTTOM_PX) / 2 - q / largest * inner_height / 2

    price_ticks = range(int(np.ceil(low / 5)) * 5, int(high) + 1, 5)
    inventory_step = max(1, largest // 2)
    inventory_ticks = (-2 * inventory_step, -inventory_step, 0, inventory_step, 2 * inventory_step)

    dots = []
    for fill in fills:
        row, mid_at_fill = row_of[fill.inventory_before], np.interp(fill.time_s, unique_times, unique_mid)
        price = mid_at_fill - bid[row] if fill.is_buy else mid_at_fill + ask[row]
        side = "bid" if fill.is_buy else "ask"
        dots.append(f'<circle cx="{LEFT_PX + fill.time_s * PX_PER_S:.1f}" cy="{price_px(price):.1f}" r="3.2" fill="{colour[side]}"/>')

    x = LEFT_PX + times * PX_PER_S
    length_px = end_s * PX_PER_S
    price_frame = f'x="{LEFT_PX}" y="{PRICE_TOP_PX}" width="{RIGHT_PX - LEFT_PX}" height="{PRICE_BOTTOM_PX - PRICE_TOP_PX}"'
    inventory_frame = (f'x="{LEFT_PX}" y="{INVENTORY_TOP_PX}" width="{RIGHT_PX - LEFT_PX}" '
                       f'height="{INVENTORY_BOTTOM_PX - INVENTORY_TOP_PX}"')
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH_PX} {HEIGHT_PX}" width="{WIDTH_PX}" height="{HEIGHT_PX}" role="img" aria-label="Simulated optimal bid and ask quotes moving around a mid price, and, in a second chart, the inventory">
<style>
text {{ font: 12px -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif; fill: {colour["muted"]}; }}
.tape {{ animation: scroll {end_s / PLAYBACK_SPEED:.2f}s linear infinite; }}
@keyframes scroll {{ to {{ transform: translateX(-{length_px:.1f}px); }} }}
@media (prefers-reduced-motion: reduce) {{ .tape {{ animation: none; }} }}
path {{ fill: none; stroke-linejoin: round; }}
.title {{ font-size: 13px; font-weight: 600; fill: {colour["text"]}; }}
.frame {{ fill: none; stroke: {colour["grid"]}; }}
</style>
<defs><clipPath id="charts"><rect {price_frame}/><rect {inventory_frame}/></clipPath></defs>
<text class="title" x="{LEFT_PX}" y="18">Simulated quotes and fills (price in ticks)</text>
<g stroke-width="2.5"><path d="M640 14h18" stroke="{colour["ask"]}"/><path d="M700 14h18" stroke="{colour["muted"]}" stroke-width="1.2"/><path d="M760 14h18" stroke="{colour["bid"]}"/></g>
<circle cx="826" cy="14" r="3.2" fill="{colour["ask"]}"/><circle cx="835" cy="14" r="3.2" fill="{colour["bid"]}"/>
<text x="664" y="18">ask</text><text x="724" y="18">mid</text><text x="784" y="18">bid</text><text x="844" y="18">fills</text>
{horizontal_axis_lines(price_ticks, price_px, colour)}
<rect class="frame" {price_frame}/>
<text class="title" x="{LEFT_PX}" y="{INVENTORY_TOP_PX - 12}">Inventory (lots held)</text>
{horizontal_axis_lines(inventory_ticks, inventory_px, colour)}
<rect class="frame" {inventory_frame}/>
<path d="M{RIGHT_PX - 10 * PX_PER_S:.1f} {HEIGHT_PX - 14}H{RIGHT_PX}" stroke="{colour["muted"]}"/>
<text x="{RIGHT_PX - 10 * PX_PER_S - 8:.1f}" y="{HEIGHT_PX - 10}" text-anchor="end">10 seconds</text>
<g clip-path="url(#charts)">
<g class="tape"><g id="loop">
<path d="{svg_path(x, price_px(mid))}" stroke="{colour["muted"]}" stroke-width="1.2"/>
<path d="{svg_path(x, price_px(ask_price))}" stroke="{colour["ask"]}" stroke-width="2"/>
<path d="{svg_path(x, price_px(bid_price))}" stroke="{colour["bid"]}" stroke-width="2"/>
<path d="{svg_path(x, inventory_px(inventory))}" stroke="{colour["text"]}" stroke-width="1.4"/>
{"".join(dots)}
</g><use href="#loop" x="{length_px:.1f}"/></g>
</g>
</svg>
"""


if __name__ == "__main__":
    ASSETS.mkdir(exist_ok=True)
    for theme in THEMES:
        (ASSETS / f"live-{theme}.svg").write_text(draw_tape(theme, seed=1), encoding="utf-8")
