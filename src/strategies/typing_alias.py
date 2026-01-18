from __future__ import annotations
from typing import TypedDict

class PositionSignal(TypedDict):
    side: str  # "long" | "short"
    qty: float