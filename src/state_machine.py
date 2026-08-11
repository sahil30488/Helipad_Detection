"""Operational state machine with majority-vote hysteresis."""

from __future__ import annotations

from collections import Counter, deque
from typing import Deque, Optional, Tuple

import cv2
import numpy as np

from src.types import OpState, TrackResult


def warp_mask_to_box(
    mask: Optional[np.ndarray],
    src_xyxy: Tuple[float, float, float, float],
    dst_xyxy: Tuple[float, float, float, float],
    shape_hw: Tuple[int, int],
) -> Optional[np.ndarray]:
    """Roughly place the last detection mask into the current tracker box."""
    if mask is None:
        return None
    h, w = shape_hw
    out = np.zeros((h, w), dtype=np.uint8)
    sx1, sy1, sx2, sy2 = [int(round(v)) for v in src_xyxy]
    dx1, dy1, dx2, dy2 = [int(round(v)) for v in dst_xyxy]
    sx1, sy1 = max(0, sx1), max(0, sy1)
    sx2, sy2 = min(w, sx2), min(h, sy2)
    dx1, dy1 = max(0, dx1), max(0, dy1)
    dx2, dy2 = min(w, dx2), min(h, dy2)
    if sx2 <= sx1 or sy2 <= sy1 or dx2 <= dx1 or dy2 <= dy1:
        return out.astype(bool)
    patch = mask[sy1:sy2, sx1:sx2].astype(np.uint8) * 255
    if patch.size == 0:
        return out.astype(bool)
    resized = cv2.resize(patch, (dx2 - dx1, dy2 - dy1), interpolation=cv2.INTER_NEAREST)
    out[dy1:dy2, dx1:dx2] = (resized > 127).astype(np.uint8)
    return out.astype(bool)


def masks_in_contact(
    mask_a: Optional[np.ndarray],
    mask_b: Optional[np.ndarray],
    dilate_px: int = 6,
) -> bool:
    if mask_a is None or mask_b is None:
        return False
    a = mask_a.astype(np.uint8)
    b = mask_b.astype(np.uint8)
    if dilate_px > 0:
        k = 2 * dilate_px + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        a = cv2.dilate(a, kernel)
        b = cv2.dilate(b, kernel)
    return bool(np.any(a & b))


def _box_diagonal(track: Optional[TrackResult]) -> Optional[float]:
    if track is None or not track.active:
        return None
    x1, y1, x2, y2 = track.xyxy
    diag = float(np.hypot(x2 - x1, y2 - y1))
    return diag if diag > 1e-6 else None


class StateMachine:
    """
    Raw candidate each frame, then majority vote over a window before publish.

    Candidate rules:
      - no helicopter → EMPTY
      - heli stationary + masks in contact → LANDED
      - heli area (optionally / helipad area) trending up → LANDING
      - trending down → TAKING_OFF
      - stationary but not contacting → hold previous published state as candidate
    """

    def __init__(
        self,
        stationary_px: float = 8.0,
        stationary_frames: int = 8,
        area_window: int = 15,
        distance_window: int = 15,
        grow_ratio: float = 1.05,
        shrink_ratio: float = 0.95,
        distance_increase_ratio: float = 1.04,
        distance_decrease_ratio: float = 0.96,
        # Used only while published state is UNKNOWN (escape long UNKNOWN stretches).
        unknown_distance_increase_ratio: float = 1.02,
        unknown_distance_decrease_ratio: float = 0.995,
        # While UNKNOWN, X-gap "up" (takeoff) is ignored unless |X| is large vs |Y|.
        unknown_x_vs_y_min_ratio: float = 0.25,
        vote_window: int = 15,
        vote_majority: int = 12,
        # Reversals also need real displacement, as a fraction of the helipad
        # diagonal, so hover jitter during approach cannot flip the state.
        # LANDING→TAKING_OFF stays harder; TAKING_OFF→LANDING is softer so a
        # real descent after climb is still announced.
        landing_to_taking_off_move_frac: float = 0.25,
        taking_off_to_landing_move_frac: float = 0.15,
        landed_exit_move_frac: float = 0.15,
        unknown_to_taking_off_move_frac: float = 0.05,
        move_smooth_frames: int = 5,
        # Tolerate this many consecutive missing-heli frames before EMPTY + clear.
        heli_miss_hold_frames: int = 5,
        contact_dilate_px: int = 6,
        use_helipad_relative_area: bool = True,
    ) -> None:
        self.stationary_px = float(stationary_px)
        self.stationary_frames = int(stationary_frames)
        self.area_window = int(area_window)
        self.distance_window = int(distance_window)
        self.grow_ratio = float(grow_ratio)
        self.shrink_ratio = float(shrink_ratio)
        self.distance_increase_ratio = float(distance_increase_ratio)
        self.distance_decrease_ratio = float(distance_decrease_ratio)
        self.unknown_distance_increase_ratio = float(unknown_distance_increase_ratio)
        self.unknown_distance_decrease_ratio = float(unknown_distance_decrease_ratio)
        self.unknown_x_vs_y_min_ratio = float(unknown_x_vs_y_min_ratio)
        self.vote_window = int(max(1, vote_window))
        self.vote_majority = int(max(1, min(vote_majority, self.vote_window)))
        self.landing_to_taking_off_move_frac = float(landing_to_taking_off_move_frac)
        self.taking_off_to_landing_move_frac = float(taking_off_to_landing_move_frac)
        self.landed_exit_move_frac = float(landed_exit_move_frac)
        self.unknown_to_taking_off_move_frac = float(unknown_to_taking_off_move_frac)
        self.move_smooth_frames = int(max(1, move_smooth_frames))
        self.heli_miss_hold_frames = int(max(0, heli_miss_hold_frames))
        self.contact_dilate_px = int(contact_dilate_px)
        self.use_helipad_relative_area = bool(use_helipad_relative_area)

        self.state = OpState.UNKNOWN
        self.last_candidate = OpState.UNKNOWN
        self._centroids: Deque[Tuple[float, float]] = deque(maxlen=max(stationary_frames, 3))
        self._areas: Deque[float] = deque(maxlen=max(area_window, 5))
        # 2D centroid distance; if flat, fall back to Y then X axis gaps.
        self._distances: Deque[float] = deque(maxlen=max(distance_window, 5))
        self._y_gaps: Deque[float] = deque(maxlen=max(distance_window, 5))
        self._x_gaps: Deque[float] = deque(maxlen=max(distance_window, 5))
        self._votes: Deque[OpState] = deque(maxlen=self.vote_window)

        # Displacement bookkeeping, reset whenever the published state changes.
        self._scale: Optional[float] = None
        self._recent_distances: Deque[float] = deque(maxlen=self.move_smooth_frames)
        self._recent_displacements: Deque[float] = deque(maxlen=self.move_smooth_frames)
        self._state_entry_centroid: Optional[Tuple[float, float]] = None
        self._state_dist_min: Optional[float] = None
        self._state_dist_max: Optional[float] = None
        self._heli_miss_streak = 0

    def _reset_movement_reference(self) -> None:
        self._state_entry_centroid = self._centroids[-1] if self._centroids else None
        last = self._recent_distances[-1] if self._recent_distances else None
        self._state_dist_min = last
        self._state_dist_max = last
        self._recent_displacements.clear()

    def reset(self) -> None:
        self.state = OpState.UNKNOWN
        self.last_candidate = OpState.UNKNOWN
        self._centroids.clear()
        self._areas.clear()
        self._distances.clear()
        self._y_gaps.clear()
        self._x_gaps.clear()
        self._votes.clear()
        self._scale = None
        self._recent_distances.clear()
        self._recent_displacements.clear()
        self._state_entry_centroid = None
        self._state_dist_min = None
        self._state_dist_max = None
        self._heli_miss_streak = 0

    def _clear_motion_history(self) -> None:
        self._centroids.clear()
        self._areas.clear()
        self._distances.clear()
        self._y_gaps.clear()
        self._x_gaps.clear()
        self._recent_distances.clear()
        self._recent_displacements.clear()
        self._state_entry_centroid = None
        self._state_dist_min = None
        self._state_dist_max = None
        self._scale = None

    def clear_pad_relative_history(self) -> None:
        """Drop distances/gaps tied to the previous pad after unlock/clear.

        Keeps heli centroids, area trend, and vote/published state so a padless
        stretch does not invent LANDING/TAKING_OFF from stale pad-relative cues.
        """
        self._distances.clear()
        self._y_gaps.clear()
        self._x_gaps.clear()
        self._recent_distances.clear()
        self._state_dist_min = None
        self._state_dist_max = None
        self._scale = None

    def _hold_through_heli_miss(self) -> OpState:
        """Keep history and published manoeuvre during a short tracker dropout."""
        if self.state in (OpState.LANDING, OpState.TAKING_OFF, OpState.LANDED):
            return self.state
        return OpState.UNKNOWN

    def would_be_stationary(self, helicopter: Optional[TrackResult]) -> bool:
        """True if appending this heli centroid would pass the stationary test."""
        if helicopter is None or not helicopter.active:
            return False
        pts = list(self._centroids) + [helicopter.centroid]
        if len(pts) < self.stationary_frames:
            return False
        pts = pts[-self.stationary_frames :]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return (max(xs) - min(xs) <= self.stationary_px) and (
            max(ys) - min(ys) <= self.stationary_px
        )

    def _is_stationary(self) -> bool:
        if len(self._centroids) < self.stationary_frames:
            return False
        pts = list(self._centroids)[-self.stationary_frames :]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return (max(xs) - min(xs) <= self.stationary_px) and (
            max(ys) - min(ys) <= self.stationary_px
        )

    def _size_trend(self) -> str:
        if len(self._areas) < max(6, self.area_window // 2):
            return "flat"
        arr = list(self._areas)
        mid = len(arr) // 3
        early = float(np.mean(arr[:mid])) if mid else arr[0]
        late = float(np.mean(arr[-mid:])) if mid else arr[-1]
        if early <= 1e-6:
            return "flat"
        ratio = late / early
        if ratio >= self.grow_ratio:
            return "up"
        if ratio <= self.shrink_ratio:
            return "down"
        return "flat"

    def _dist_thresholds(self) -> Tuple[float, float]:
        if self.state == OpState.UNKNOWN:
            return self.unknown_distance_increase_ratio, self.unknown_distance_decrease_ratio
        return self.distance_increase_ratio, self.distance_decrease_ratio

    def _series_trend(self, series: Deque[float]) -> str:
        """Return 'up', 'down', or 'flat' from early vs late means of a series."""
        if len(series) < max(6, self.distance_window // 2):
            return "flat"
        arr = list(series)
        mid = len(arr) // 3
        early = float(np.mean(arr[:mid])) if mid else arr[0]
        late = float(np.mean(arr[-mid:])) if mid else arr[-1]
        if early <= 1e-6:
            return "flat"
        ratio = late / early
        inc, dec = self._dist_thresholds()
        if ratio >= inc:
            return "up"
        if ratio <= dec:
            return "down"
        return "flat"

    def _x_dominant_vs_y(self) -> bool:
        """True when recent |X| gap is large relative to |Y| (sideways dominates)."""
        if not self._x_gaps or not self._y_gaps:
            return False
        n = min(5, len(self._x_gaps), len(self._y_gaps))
        x = float(np.mean(list(self._x_gaps)[-n:]))
        y = float(np.mean(list(self._y_gaps)[-n:]))
        if y <= 1e-6:
            return x > 1.0
        return (x / y) >= self.unknown_x_vs_y_min_ratio

    def _approach_trend(self) -> str:
        """Centroid-distance trend; if flat, fall back to Y-gap then X-gap.

        'up'   = moving away (takeoff cue)
        'down' = moving toward pad (landing cue)

        While UNKNOWN, raw X-gap takeoff is ignored unless |X| is large vs |Y|
        (avoids false TAKING_OFF from mild sideways jitter during approach).
        """
        centroid_trend = self._series_trend(self._distances)
        if centroid_trend != "flat":
            return centroid_trend
        # Centroid distance roughly constant → prefer vertical, then horizontal.
        y_trend = self._series_trend(self._y_gaps)
        if y_trend != "flat":
            return y_trend
        x_trend = self._series_trend(self._x_gaps)
        if x_trend == "flat":
            return "flat"
        if self.state == OpState.UNKNOWN and x_trend == "up" and not self._x_dominant_vs_y():
            return "flat"
        return x_trend

    def _raw_candidate(
        self,
        helicopter: Optional[TrackResult],
        helipad: Optional[TrackResult],
        heli_mask: Optional[np.ndarray],
        helipad_mask: Optional[np.ndarray],
    ) -> OpState:
        if helicopter is None or not helicopter.active:
            self._heli_miss_streak += 1
            # Brief MixFormer / detection dropouts should not wipe trends or
            # flash EMPTY. Only a sustained miss clears history.
            if (
                self._heli_miss_streak <= self.heli_miss_hold_frames
                and len(self._centroids) > 0
            ):
                return self._hold_through_heli_miss()
            self._clear_motion_history()
            return OpState.EMPTY

        self._heli_miss_streak = 0
        self._centroids.append(helicopter.centroid)
        area = float(helicopter.area)
        if (
            self.use_helipad_relative_area
            and helipad is not None
            and helipad.active
            and helipad.area > 1e-6
        ):
            area = area / float(helipad.area)
        self._areas.append(area)

        self._scale = _box_diagonal(helipad) or _box_diagonal(helicopter)

        if helipad is not None and helipad.active:
            hx, hy = helicopter.centroid
            px, py = helipad.centroid
            dist = float(np.hypot(hx - px, hy - py))
            self._distances.append(dist)
            self._y_gaps.append(float(abs(hy - py)))
            self._x_gaps.append(float(abs(hx - px)))
            self._recent_distances.append(dist)
            self._state_dist_min = (
                dist if self._state_dist_min is None else min(self._state_dist_min, dist)
            )
            self._state_dist_max = (
                dist if self._state_dist_max is None else max(self._state_dist_max, dist)
            )

        if self._state_entry_centroid is None:
            self._state_entry_centroid = helicopter.centroid
        ex, ey = self._state_entry_centroid
        cx, cy = helicopter.centroid
        self._recent_displacements.append(float(np.hypot(cx - ex, cy - ey)))

        if self._is_stationary():
            if masks_in_contact(heli_mask, helipad_mask, self.contact_dilate_px):
                return OpState.LANDED
            # While UNKNOWN, do not hard-stop on "stationary but no contact" —
            # fall through to distance/area so mild approach can still be detected.
            if self.state not in (OpState.UNKNOWN, OpState.EMPTY):
                return self.state

        area_trend = self._size_trend()
        dist_trend = self._approach_trend()

        enough_pad_history = len(self._distances) >= max(6, self.distance_window // 2)
        if enough_pad_history:
            # Pad-relative motion is the primary signal. The one exception is
            # the initial conflict seen with a drifting pad centroid: growing
            # helicopter area is safer evidence of approach than a small
            # distance increase is of takeoff.
            if (
                self.state == OpState.UNKNOWN
                and area_trend == "up"
                and dist_trend == "up"
            ):
                return OpState.LANDING
            if dist_trend == "down":
                return OpState.LANDING
            if dist_trend == "up":
                return OpState.TAKING_OFF
        else:
            # Without a reliable pad history, apparent helicopter size is the
            # only motion cue available.
            if area_trend == "up":
                return OpState.LANDING
            if area_trend == "down":
                return OpState.TAKING_OFF

        if self.state in (OpState.LANDING, OpState.TAKING_OFF, OpState.LANDED):
            return self.state
        return OpState.UNKNOWN

    def _required_move_frac(self, candidate: OpState) -> Optional[float]:
        """Travel a transition must show, as a fraction of the reference scale.

        None means the transition is ungated (votes alone are enough).
        """
        manoeuvres = (OpState.LANDING, OpState.TAKING_OFF)
        if self.state == OpState.UNKNOWN and candidate == OpState.TAKING_OFF:
            return self.unknown_to_taking_off_move_frac
        if self.state == OpState.UNKNOWN and candidate == OpState.LANDING:
            return None
        if self.state == OpState.LANDED and candidate in manoeuvres:
            return self.landed_exit_move_frac
        if self.state == OpState.LANDING and candidate == OpState.TAKING_OFF:
            return self.landing_to_taking_off_move_frac
        if self.state == OpState.TAKING_OFF and candidate == OpState.LANDING:
            return self.taking_off_to_landing_move_frac
        return None

    def _moved_enough(self, candidate: OpState) -> bool:
        """Require sustained travel before committing to a manoeuvre change.

        A helicopter drifts back and forth while hovering, so trend votes alone
        flip the state. Movement is measured against the closest/farthest point
        reached in the current state, so jitter can never accumulate.
        """
        frac = self._required_move_frac(candidate)
        if frac is None or self._scale is None:
            return True
        needed = frac * self._scale

        # Leaving a settled state: how far it has travelled since touching down.
        if self.state == OpState.LANDED:
            if not self._recent_displacements:
                return True
            return float(np.mean(self._recent_displacements)) >= needed

        if self._recent_distances:
            recent = float(np.mean(self._recent_distances))
            if candidate == OpState.TAKING_OFF:
                if self._state_dist_min is None:
                    return True
                return (recent - self._state_dist_min) >= needed
            if self._state_dist_max is None:
                return True
            return (self._state_dist_max - recent) >= needed

        # No helipad reference — fall back to raw helicopter travel since entry.
        if not self._recent_displacements:
            return True
        return float(np.mean(self._recent_displacements)) >= needed

    def _publish(self, candidate: OpState) -> OpState:
        self.last_candidate = candidate
        self._votes.append(candidate)
        if candidate == self.state:
            return self.state
        if len(self._votes) < self.vote_majority:
            return self.state
        if Counter(self._votes)[candidate] < self.vote_majority:
            return self.state
        if not self._moved_enough(candidate):
            return self.state
        self.state = candidate
        # Do not let votes for the old state immediately influence a reverse transition.
        self._votes.clear()
        self._votes.append(candidate)
        self._reset_movement_reference()
        return self.state

    def update(
        self,
        helicopter: Optional[TrackResult],
        helipad: Optional[TrackResult],
        heli_mask: Optional[np.ndarray] = None,
        helipad_mask: Optional[np.ndarray] = None,
    ) -> OpState:
        candidate = self._raw_candidate(helicopter, helipad, heli_mask, helipad_mask)
        return self._publish(candidate)
