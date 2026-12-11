"""Training schedules, as functions of the progress fraction f = step / steps."""
from __future__ import annotations


def linear_warmup(f: float, span: float) -> float:
    """0 -> 1 over the first `span` of training, then 1 (KL warm-up)."""
    return min(1.0, f / span) if span > 0 else 1.0


def decay_to_floor(f: float, start: float, floor: float, span: float) -> float:
    """start -> floor linearly over the first `span` of training, then floor (entropy bonus)."""
    return floor + (start - floor) * max(0.0, 1.0 - f / span) if span > 0 else floor


def linear_anneal(f: float, start: float, end: float) -> float:
    """start -> end over the whole of training (Gumbel temperature)."""
    return start + (end - start) * min(1.0, f)


def ramp(f: float, start: float, end: float, span: float) -> float:
    """start -> end linearly over the first `span` of training, then end."""
    return start + (end - start) * min(1.0, f / span) if span > 0 else end
