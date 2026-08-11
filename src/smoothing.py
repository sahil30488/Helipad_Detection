"""Lightweight box EMA smoother for MixFormer outputs."""

from __future__ import annotations

from typing import Optional, Tuple

from src.types import BBoxXYXY, clip_xyxy


class BoxEMA:
    """Exponential moving average on (cx, cy, w, h)."""

    def __init__(self, alpha: float = 0.35) -> None:
        self.alpha = float(max(0.01, min(1.0, alpha)))
        self._cx: Optional[float] = None
        self._cy: Optional[float] = None
        self._w: Optional[float] = None
        self._h: Optional[float] = None

    def reset(self) -> None:
        self._cx = self._cy = self._w = self._h = None

    @property
    def ready(self) -> bool:
        return self._cx is not None

    def get(self, frame_wh: Optional[Tuple[int, int]] = None) -> Optional[BBoxXYXY]:
        if self._cx is None:
            return None
        out = (
            self._cx - 0.5 * self._w,
            self._cy - 0.5 * self._h,
            self._cx + 0.5 * self._w,
            self._cy + 0.5 * self._h,
        )
        if frame_wh is not None:
            out = clip_xyxy(out, frame_wh[0], frame_wh[1])
        return out

    def update(
        self,
        xyxy: BBoxXYXY,
        *,
        hard: bool = False,
        frame_wh: Optional[Tuple[int, int]] = None,
    ) -> BBoxXYXY:
        x1, y1, x2, y2 = xyxy
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)

        if hard or self._cx is None:
            self._cx, self._cy, self._w, self._h = cx, cy, w, h
        else:
            a = self.alpha
            self._cx = a * cx + (1.0 - a) * self._cx
            self._cy = a * cy + (1.0 - a) * self._cy
            self._w = a * w + (1.0 - a) * self._w
            self._h = a * h + (1.0 - a) * self._h

        out = self.get(frame_wh)
        assert out is not None
        return out
