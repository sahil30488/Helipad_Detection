"""Shared types for the helipad state pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Tuple

import numpy as np


class OpState(str, Enum):
    EMPTY = "EMPTY"
    LANDING = "LANDING"
    LANDED = "LANDED"
    TAKING_OFF = "TAKING_OFF"
    UNKNOWN = "UNKNOWN"


BBoxXYXY = Tuple[float, float, float, float]
BBoxXYWH = Tuple[float, float, float, float]


@dataclass
class Detection:
    """One EfficientSAM3 instance (mask + box)."""

    label: str
    score: float
    xyxy: BBoxXYXY
    mask: Optional[np.ndarray] = None  # bool HxW

    @property
    def xywh(self) -> BBoxXYWH:
        x1, y1, x2, y2 = self.xyxy
        return (x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1))

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.xyxy
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    @property
    def centroid(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.xyxy
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)


@dataclass
class TrackResult:
    label: str
    xyxy: BBoxXYXY
    score: float
    mask: Optional[np.ndarray] = None
    active: bool = True

    @property
    def xywh(self) -> BBoxXYWH:
        x1, y1, x2, y2 = self.xyxy
        return (x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1))

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.xyxy
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    @property
    def centroid(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.xyxy
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)


@dataclass
class FrameResult:
    frame_idx: int
    state: OpState
    helicopter: Optional[TrackResult] = None
    helipad: Optional[TrackResult] = None
    detection_ran: bool = False
    notes: str = ""
    extras: dict = field(default_factory=dict)


def xywh_to_xyxy(box: BBoxXYWH) -> BBoxXYXY:
    x, y, w, h = box
    return (float(x), float(y), float(x + w), float(y + h))


def xyxy_to_xywh(box: BBoxXYXY) -> BBoxXYWH:
    x1, y1, x2, y2 = box
    return (float(x1), float(y1), float(max(1.0, x2 - x1)), float(max(1.0, y2 - y1)))


def clip_xyxy(box: BBoxXYXY, width: int, height: int) -> BBoxXYXY:
    x1, y1, x2, y2 = box
    x1 = float(max(0, min(width - 1, x1)))
    y1 = float(max(0, min(height - 1, y1)))
    x2 = float(max(0, min(width - 1, x2)))
    y2 = float(max(0, min(height - 1, y2)))
    if x2 <= x1:
        x2 = min(width - 1, x1 + 1)
    if y2 <= y1:
        y2 = min(height - 1, y1 + 1)
    return (x1, y1, x2, y2)


def box_iou(a: BBoxXYXY, b: BBoxXYXY) -> float:
    """Intersection-over-union of two XYXY boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 1e-6 else 0.0
