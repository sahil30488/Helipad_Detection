"""Frame annotation for the helipad pipeline."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from src.types import FrameResult, OpState, TrackResult

STATE_COLORS = {
    OpState.EMPTY: (180, 180, 180),
    OpState.LANDING: (0, 200, 255),
    OpState.LANDED: (0, 220, 0),
    OpState.TAKING_OFF: (0, 140, 255),
    OpState.UNKNOWN: (200, 200, 0),
}

HELI_COLOR = (0, 0, 255)
HELIPAD_COLOR = (255, 180, 50)


def _draw_track(
    frame: np.ndarray,
    track: Optional[TrackResult],
    color: Tuple[int, int, int],
    name: str,
) -> None:
    if track is None:
        return
    x1, y1, x2, y2 = [int(v) for v in track.xyxy]
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    if track.mask is not None:
        overlay = frame.copy()
        mask = track.mask.astype(bool)
        overlay[mask] = (
            (0.55 * overlay[mask] + 0.45 * np.array(color, dtype=np.float32)).astype(np.uint8)
        )
        frame[:] = overlay
    tag = f"{name} {track.score:.2f}"
    cv2.putText(
        frame,
        tag,
        (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
        cv2.LINE_AA,
    )


def annotate(frame_bgr: np.ndarray, result: FrameResult, fps: Optional[float] = None) -> np.ndarray:
    out = frame_bgr.copy()
    _draw_track(out, result.helipad, HELIPAD_COLOR, "helipad")
    _draw_track(out, result.helicopter, HELI_COLOR, "heli")

    color = STATE_COLORS.get(result.state, (255, 255, 255))
    cand = result.extras.get("candidate_state")
    header = f"{result.state.value}"
    if cand and cand != result.state.value:
        header += f" (cand={cand})"
    if result.detection_ran:
        header += " | DET"
    if result.notes:
        header += f" | {result.notes}"
    cv2.putText(out, header, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

    hs = result.extras.get("heli_track_score")
    ps = result.extras.get("helipad_track_score")
    scores = (
        f"mf heli={hs if hs is None else f'{hs:.2f}'}  "
        f"helipad={ps if ps is None else f'{ps:.2f}'}"
    )
    cv2.putText(out, scores, (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)

    y_line = 78
    if fps is not None:
        cv2.putText(
            out,
            f"{fps:.1f} FPS",
            (12, y_line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        y_line += 24

    # Monitor centroid distance and axis gaps (X / Y).
    heli_c = result.extras.get("heli_centroid")
    pad_c = result.extras.get("helipad_centroid")
    centroid_dist = result.extras.get("centroid_dist")
    x_gap = result.extras.get("x_gap")
    y_gap = result.extras.get("y_gap")
    if heli_c is not None and pad_c is not None:
        hx, hy = int(round(heli_c[0])), int(round(heli_c[1]))
        px, py = int(round(pad_c[0])), int(round(pad_c[1]))
        cv2.circle(out, (hx, hy), 6, HELI_COLOR, -1, cv2.LINE_AA)
        cv2.circle(out, (px, py), 6, HELIPAD_COLOR, -1, cv2.LINE_AA)
        cv2.line(out, (hx, hy), (px, py), (255, 255, 255), 1, cv2.LINE_AA)
        # Axis guides: vertical Y-gap and horizontal X-gap.
        cv2.line(out, (hx, hy), (hx, py), (0, 255, 255), 1, cv2.LINE_AA)
        cv2.line(out, (hx, hy), (px, hy), (255, 180, 0), 1, cv2.LINE_AA)
        cv2.putText(
            out,
            f"heli=({hx},{hy})  pad=({px},{py})",
            (12, y_line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        y_line += 22
        cv2.putText(
            out,
            f"centroid_dist={centroid_dist:.1f}px  X_gap={x_gap:.1f}px  Y_gap={y_gap:.1f}px",
            (12, y_line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return out
