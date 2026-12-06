"""Number and text formatting shared by every output format."""

from __future__ import annotations

import unicodedata
from typing import Optional


def fmt_pct(fraction: Optional[float], digits: int = 1) -> str:
    if fraction is None:
        return "n/a"
    return "%.*f%%" % (digits, fraction * 100.0)


def fmt_pp(delta_fraction: Optional[float], digits: int = 1) -> str:
    """Format an accuracy delta given as a fraction, in percentage points."""
    if delta_fraction is None:
        return "n/a"
    value = delta_fraction * 100.0
    return "%+.*f pp" % (digits, value)


def fmt_ms(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    if value < 10:
        return "%.2f ms" % value
    if value < 100:
        return "%.1f ms" % value
    return "%.0f ms" % value


def fmt_delta_ms(delta: Optional[float]) -> str:
    if delta is None:
        return "n/a"
    if abs(delta) < 10:
        return "%+.2f ms" % delta
    if abs(delta) < 100:
        return "%+.1f ms" % delta
    return "%+.0f ms" % delta


def fmt_usd(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    if abs(value) >= 1:
        return "$%.2f" % value
    if abs(value) >= 0.0001:
        return "$%.4f" % value
    return "$%.6f" % value


def fmt_delta_usd(delta: Optional[float]) -> str:
    if delta is None:
        return "n/a"
    if abs(delta) >= 1:
        return "%+.2f USD" % delta
    if abs(delta) >= 0.0001:
        return "%+.4f USD" % delta
    return "%+.6f USD" % delta


def fmt_count(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    if float(value).is_integer():
        return "%d" % int(value)
    return "%.1f" % value


def pct_change(baseline: Optional[float], candidate: Optional[float]) -> Optional[float]:
    if baseline is None or candidate is None or baseline == 0:
        return None
    return (candidate - baseline) / abs(baseline) * 100.0


def fmt_change(baseline: Optional[float], candidate: Optional[float]) -> str:
    change = pct_change(baseline, candidate)
    if change is None:
        return ""
    return "(%+.1f%%)" % change


def char_width(char: str) -> int:
    """Terminal cells used by one character (wide CJK counts as two)."""
    if unicodedata.combining(char):
        return 0
    if unicodedata.east_asian_width(char) in ("W", "F"):
        return 2
    return 1


def display_width(text: str) -> int:
    return sum(char_width(char) for char in text)


def truncate(text: Optional[str], width: int) -> str:
    if text is None:
        return ""
    flat = " ".join(text.split())
    if width <= 0 or display_width(flat) <= width:
        return flat
    if width <= 3:
        return ""
    budget = width - 3
    kept = []
    used = 0
    for char in flat:
        step = char_width(char)
        if used + step > budget:
            break
        kept.append(char)
        used += step
    return "".join(kept).rstrip() + "..."


def pad(text: str, width: int, align: str = "left") -> str:
    padding = max(0, width - display_width(text))
    if align == "right":
        return " " * padding + text
    return text + " " * padding


def md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")
