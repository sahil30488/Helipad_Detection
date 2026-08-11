"""Pipeline: EfficientSAM3 detection + MixFormerV2-S dual tracking + state machine."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set

import numpy as np

from src.detector import EfficientSam3Detector
from src.mixformer import MixFormerV2Tracker, create_mixformer_session
from src.smoothing import BoxEMA
from src.state_machine import StateMachine, warp_mask_to_box
from src.types import Detection, FrameResult, TrackResult, box_iou


class HelipadPipeline:
    def __init__(
        self,
        detector: EfficientSam3Detector,
        mixformer_onnx: str | Path,
        device: str = "cuda",
        redetect_score: float = 0.50,
        redetect_both: bool = False,
        global_redetect_every_n_frames: int = 0,
        missing_helicopter_redetect_every_n_frames: int = 0,
        missing_helipad_redetect_every_n_frames: int = 0,
        helicopter_track_every_n_frames: int = 1,
        helipad_track_every_n_frames: int = 1,
        # Landmark-style pad: reject MixFormer jumps; clear after sustained miss.
        helipad_hold_max_frames: int = 45,
        helipad_min_update_iou: float = 0.35,
        # When no pad is locked, only probe for one periodically (padless videos).
        helipad_search_every_n_frames: int = 30,
        # Disable online template refresh for pad (drift amplifier on static objects).
        helipad_update_interval: int = 10**9,
        heli_ema_alpha: float = 0.35,
        helipad_ema_alpha: float = 0.20,
        state_machine: Optional[StateMachine] = None,
        search_factor: float = 4.5,
        search_size: int = 224,
        template_factor: float = 2.0,
        template_size: int = 112,
        update_interval: int = 200,
        detector_prompts: Sequence[str] = ("helicopter", "helipad"),
    ) -> None:
        self.detector = detector
        self.mixformer_onnx = str(mixformer_onnx)
        self.device = device
        self.redetect_score = float(redetect_score)
        self.redetect_both = bool(redetect_both)
        self.global_redetect_every_n_frames = int(max(0, global_redetect_every_n_frames))
        self.missing_helicopter_redetect_every_n_frames = int(
            max(0, missing_helicopter_redetect_every_n_frames)
        )
        self.missing_helipad_redetect_every_n_frames = int(
            max(0, missing_helipad_redetect_every_n_frames)
        )
        self.helicopter_track_every_n_frames = int(max(1, helicopter_track_every_n_frames))
        self.helipad_track_every_n_frames = int(max(1, helipad_track_every_n_frames))
        self.helipad_hold_max_frames = int(max(0, helipad_hold_max_frames))
        self.helipad_min_update_iou = float(helipad_min_update_iou)
        self.helipad_search_every_n_frames = int(max(1, helipad_search_every_n_frames))
        self.state_machine = state_machine or StateMachine()

        shared = create_mixformer_session(self.mixformer_onnx, device=device)
        common = dict(
            onnx_path=self.mixformer_onnx,
            device=device,
            search_factor=search_factor,
            search_size=search_size,
            template_factor=template_factor,
            template_size=template_size,
            session=shared,
        )
        self.heli_tracker = MixFormerV2Tracker(**common, update_interval=update_interval)
        self.helipad_tracker = MixFormerV2Tracker(
            **common, update_interval=int(max(1, helipad_update_interval))
        )

        self.heli_ema = BoxEMA(heli_ema_alpha)
        self.helipad_ema = BoxEMA(helipad_ema_alpha)
        prompts = [str(p).strip().lower() for p in detector_prompts if str(p).strip()]
        self.detector_prompts = tuple(prompts) if prompts else ("helicopter", "helipad")

        self._heli_det: Optional[Detection] = None
        self._helipad_det: Optional[Detection] = None
        self._heli_mask: Optional[np.ndarray] = None
        self._helipad_mask: Optional[np.ndarray] = None
        self._heli_mask_box = None
        self._helipad_mask_box = None
        self._last_heli_track: Optional[TrackResult] = None
        self._last_helipad_track: Optional[TrackResult] = None
        self._helipad_locked = False
        # Frame index when the current pad-miss episode began (None = healthy).
        self._helipad_miss_since: Optional[int] = None
        self._frame_idx = -1

    def reset(self) -> None:
        self.heli_tracker.reset()
        self.helipad_tracker.reset()
        self.state_machine.reset()
        self.heli_ema.reset()
        self.helipad_ema.reset()
        self._heli_det = None
        self._helipad_det = None
        self._heli_mask = None
        self._helipad_mask = None
        self._heli_mask_box = None
        self._helipad_mask_box = None
        self._last_heli_track = None
        self._last_helipad_track = None
        self._helipad_locked = False
        self._helipad_miss_since = None
        self._frame_idx = -1

    def _clear_helipad(self, note_parts: Optional[List[str]] = None) -> None:
        """Drop pad lock/tracker — video may have no helipad, or pad was lost."""
        self.helipad_tracker.reset()
        self.helipad_ema.reset()
        self._helipad_det = None
        self._helipad_mask = None
        self._helipad_mask_box = None
        self._last_helipad_track = None
        self._helipad_locked = False
        self._helipad_miss_since = None
        self.state_machine.clear_pad_relative_history()
        if note_parts is not None:
            note_parts.append("pad_cleared")

    def _mark_helipad_miss(self) -> None:
        if self._helipad_miss_since is None:
            self._helipad_miss_since = self._frame_idx

    def _mark_helipad_ok(self) -> None:
        self._helipad_miss_since = None

    def _helipad_miss_frames(self) -> int:
        if self._helipad_miss_since is None:
            return 0
        return max(0, self._frame_idx - self._helipad_miss_since)

    def _accept_helipad_box(self, xyxy, score: float) -> bool:
        """Landmark gate: confident score and no teleport away from last good pad."""
        if score < self.redetect_score:
            return False
        if self._last_helipad_track is None:
            return True
        if self.helipad_min_update_iou <= 0:
            return True
        return box_iou(xyxy, self._last_helipad_track.xyxy) >= self.helipad_min_update_iou

    def _seed_label(self, frame_bgr: np.ndarray, label: str, det: Optional[Detection]) -> None:
        h, w = frame_bgr.shape[:2]
        if label == "helicopter":
            self._heli_det = det
            if det is not None:
                self.heli_tracker.initialize(frame_bgr, det.xyxy)
                self._heli_mask = det.mask
                self._heli_mask_box = det.xyxy
                self.heli_ema.update(det.xyxy, hard=not self.heli_ema.ready, frame_wh=(w, h))
            else:
                self.heli_tracker.reset()
                self.heli_ema.reset()
                self._heli_mask = None
                self._heli_mask_box = None
                self._last_heli_track = None
            return

        if det is not None:
            self._helipad_det = det
            self.helipad_tracker.initialize(frame_bgr, det.xyxy)
            self._helipad_mask = det.mask
            self._helipad_mask_box = det.xyxy
            self.helipad_ema.update(det.xyxy, hard=True, frame_wh=(w, h))
            self._helipad_locked = True
            self._mark_helipad_ok()
            return

        # Redetect returned nothing.
        if self._helipad_locked:
            self._mark_helipad_miss()
            if self._helipad_miss_frames() <= self.helipad_hold_max_frames:
                return
        self._clear_helipad()

    def _seed_from_detections(
        self,
        frame_bgr: np.ndarray,
        dets: Dict[str, Optional[Detection]],
        labels: Optional[Sequence[str]] = None,
    ) -> None:
        targets = list(labels) if labels is not None else ["helicopter", "helipad"]
        for label in targets:
            self._seed_label(frame_bgr, label, dets.get(label))

    def _weak_labels(
        self, heli_score: Optional[float], helipad_score: Optional[float]
    ) -> Set[str]:
        weak: Set[str] = set()
        if self.heli_tracker.initialized and (
            heli_score is None or heli_score < self.redetect_score
        ):
            weak.add("helicopter")
        if self.helipad_tracker.initialized and (
            helipad_score is None or helipad_score < self.redetect_score
        ):
            weak.add("helipad")
        return weak

    def _helipad_missing(
        self,
        helipad_tr: Optional[TrackResult],
        helipad_score: Optional[float],
    ) -> bool:
        return (
            (not self.helipad_tracker.initialized)
            or self._helipad_det is None
            or helipad_tr is None
            or helipad_score is None
            or helipad_score < self.redetect_score
            or self._helipad_miss_since is not None
        )

    def _hold_last_helipad(self) -> Optional[TrackResult]:
        """Reuse last good pad box while inside the miss TTL."""
        if not self._helipad_locked or self._last_helipad_track is None:
            return None
        if self._helipad_miss_frames() > self.helipad_hold_max_frames:
            return None
        cached = self._last_helipad_track
        return TrackResult(
            label="helipad",
            xyxy=cached.xyxy,
            score=float(cached.score),
            mask=cached.mask,
            active=True,
        )

    def process(self, frame_bgr: np.ndarray) -> FrameResult:
        self._frame_idx += 1
        h, w = frame_bgr.shape[:2]
        detection_ran = False
        notes = ""
        note_parts: List[str] = []
        detect_labels: List[str] = []

        heli_score: Optional[float] = None
        helipad_score: Optional[float] = None
        heli_tr: Optional[TrackResult] = None
        helipad_tr: Optional[TrackResult] = None

        run_det = self._frame_idx == 0
        if self._frame_idx == 0:
            detect_labels = ["helicopter", "helipad"]

        # Padless / cold-start: probe periodically instead of every frame.
        if self._frame_idx > 0 and not (
            self.heli_tracker.initialized or self.helipad_tracker.initialized
        ):
            if self._frame_idx % self.helipad_search_every_n_frames == 0:
                run_det = True
                detect_labels = ["helicopter", "helipad"]
                note_parts.append("cold_search")

        if not run_det:
            if self.heli_tracker.initialized:
                should_track_heli = (
                    (self._frame_idx % self.helicopter_track_every_n_frames) == 0
                    or self._last_heli_track is None
                )
                if should_track_heli:
                    out = self.heli_tracker.track(frame_bgr)
                    heli_score = float(out["conf_score"])
                    smooth = self.heli_ema.update(out["target_bbox_xyxy"], frame_wh=(w, h))
                    heli_tr = TrackResult(
                        label="helicopter",
                        xyxy=smooth,
                        score=heli_score,
                        active=heli_score >= self.redetect_score,
                    )
                    self._last_heli_track = TrackResult(
                        label=heli_tr.label,
                        xyxy=heli_tr.xyxy,
                        score=heli_tr.score,
                        mask=heli_tr.mask,
                        active=heli_tr.active,
                    )
                else:
                    cached = self._last_heli_track
                    assert cached is not None
                    heli_score = float(cached.score)
                    heli_tr = TrackResult(
                        label="helicopter",
                        xyxy=cached.xyxy,
                        score=heli_score,
                        mask=cached.mask,
                        active=heli_score >= self.redetect_score,
                    )

            if self.helipad_tracker.initialized:
                should_track_helipad = (
                    (self._frame_idx % self.helipad_track_every_n_frames) == 0
                    or self._last_helipad_track is None
                )
                if should_track_helipad:
                    # track() commits MixFormer state before the IoU gate; snapshot
                    # so a reject rolls the search box (and online templates) back.
                    pad_snap = self.helipad_tracker.snapshot()
                    out = self.helipad_tracker.track(frame_bgr)
                    helipad_score = float(out["conf_score"])
                    raw_xyxy = out["target_bbox_xyxy"]
                    if self._accept_helipad_box(raw_xyxy, helipad_score):
                        smooth = self.helipad_ema.update(raw_xyxy, frame_wh=(w, h))
                        helipad_tr = TrackResult(
                            label="helipad",
                            xyxy=smooth,
                            score=helipad_score,
                            active=True,
                        )
                        self._last_helipad_track = TrackResult(
                            label=helipad_tr.label,
                            xyxy=helipad_tr.xyxy,
                            score=helipad_tr.score,
                            mask=helipad_tr.mask,
                            active=True,
                        )
                        self._mark_helipad_ok()
                    else:
                        # Reject teleport / low-score drift — restore tracker so the
                        # next search stays on the last accepted pad, not a teleport.
                        self.helipad_tracker.restore(pad_snap)
                        self._mark_helipad_miss()
                        note_parts.append("pad_gate_reject")
                        helipad_tr = None
                else:
                    cached = self._last_helipad_track
                    if cached is not None and self._helipad_miss_since is None:
                        helipad_score = float(cached.score)
                        helipad_tr = TrackResult(
                            label="helipad",
                            xyxy=cached.xyxy,
                            score=helipad_score,
                            mask=cached.mask,
                            active=True,
                        )
                    elif cached is not None:
                        # In a miss episode: do not pretend the skip-cache is a fresh OK track.
                        helipad_score = float(cached.score)
                        helipad_tr = None

            weak = self._weak_labels(heli_score, helipad_score)
            if (
                self.missing_helicopter_redetect_every_n_frames > 0
                and self._frame_idx % self.missing_helicopter_redetect_every_n_frames == 0
            ):
                helicopter_missing = (
                    (not self.heli_tracker.initialized)
                    or self._heli_det is None
                    or heli_tr is None
                    or heli_score is None
                    or heli_score < self.redetect_score
                )
                if helicopter_missing:
                    weak.add("helicopter")
            if (
                self.missing_helipad_redetect_every_n_frames > 0
                and self._frame_idx % self.missing_helipad_redetect_every_n_frames == 0
            ):
                if self._helipad_missing(helipad_tr, helipad_score):
                    weak.add("helipad")
            # Heli-only scene: still probe for a pad on a slow cadence.
            if (
                self._helipad_locked is False
                and self.heli_tracker.initialized
                and self._frame_idx % self.helipad_search_every_n_frames == 0
            ):
                weak.add("helipad")
                note_parts.append("padless_search")
            if weak:
                run_det = True
                detect_labels = (
                    list(self.detector_prompts) if self.redetect_both else sorted(weak)
                )
                note_parts.append(f"redetect:{','.join(detect_labels)}")

        if run_det:
            detection_ran = True
            if self._frame_idx == 0 or not detect_labels:
                detect_labels = list(self.detector_prompts)
            pad_ref = None
            if self._last_helipad_track is not None:
                pad_ref = self._last_helipad_track.xyxy
            elif self._helipad_det is not None:
                pad_ref = self._helipad_det.xyxy
            locked_heli = None
            if self._heli_det is not None:
                locked_heli = self._heli_det.xyxy
            elif self._last_heli_track is not None:
                locked_heli = self._last_heli_track.xyxy
            dets = self.detector.detect(
                frame_bgr,
                prompts=tuple(detect_labels),
                helipad_xyxy=pad_ref,
                locked_heli_xyxy=locked_heli,
            )
            merged: Dict[str, Optional[Detection]] = {
                "helicopter": self._heli_det,
                "helipad": self._helipad_det,
            }
            for label in detect_labels:
                merged[label] = dets.get(label)
            self._seed_from_detections(frame_bgr, merged, labels=detect_labels)

            heli_tr = None
            helipad_tr = None
            heli_score = None
            helipad_score = None
            if self._heli_det is not None:
                xyxy = self.heli_ema.get(frame_wh=(w, h)) or self._heli_det.xyxy
                heli_tr = TrackResult(
                    label="helicopter",
                    xyxy=xyxy,
                    score=float(self._heli_det.score),
                    mask=self._heli_det.mask,
                    active=True,
                )
                heli_score = heli_tr.score
                self._last_heli_track = TrackResult(
                    label=heli_tr.label,
                    xyxy=heli_tr.xyxy,
                    score=heli_tr.score,
                    mask=heli_tr.mask,
                    active=heli_tr.active,
                )
            if self._helipad_det is not None and self._helipad_locked:
                xyxy = self.helipad_ema.get(frame_wh=(w, h)) or self._helipad_det.xyxy
                helipad_tr = TrackResult(
                    label="helipad",
                    xyxy=xyxy,
                    score=float(self._helipad_det.score),
                    mask=self._helipad_det.mask,
                    active=True,
                )
                helipad_score = helipad_tr.score
                self._last_helipad_track = TrackResult(
                    label=helipad_tr.label,
                    xyxy=helipad_tr.xyxy,
                    score=helipad_tr.score,
                    mask=helipad_tr.mask,
                    active=helipad_tr.active,
                )
            if self._frame_idx == 0 and not note_parts:
                note_parts.append("detection")

        if heli_tr is not None and not heli_tr.active and not detection_ran:
            heli_tr = None

        # Brief hold of last good pad; clear after TTL (no immortal ghost pad).
        if (helipad_tr is None or not helipad_tr.active) and self._helipad_locked:
            if self._helipad_miss_since is None:
                self._mark_helipad_miss()
            held = self._hold_last_helipad()
            if held is not None:
                helipad_tr = held
                helipad_score = held.score
            else:
                self._clear_helipad(note_parts)
                helipad_tr = None
                helipad_score = None

        heli_mask = None
        helipad_mask = None
        if self.state_machine.would_be_stationary(heli_tr):
            if heli_tr is not None and self._heli_mask is not None and self._heli_mask_box is not None:
                heli_mask = warp_mask_to_box(
                    self._heli_mask, self._heli_mask_box, heli_tr.xyxy, (h, w)
                )
                heli_tr.mask = heli_mask
            if (
                helipad_tr is not None
                and self._helipad_mask is not None
                and self._helipad_mask_box is not None
            ):
                helipad_mask = warp_mask_to_box(
                    self._helipad_mask, self._helipad_mask_box, helipad_tr.xyxy, (h, w)
                )
                helipad_tr.mask = helipad_mask

        state = self.state_machine.update(heli_tr, helipad_tr, heli_mask, helipad_mask)

        centroid_dist = None
        x_gap = None
        y_gap = None
        heli_centroid = None
        helipad_centroid = None
        if heli_tr is not None and helipad_tr is not None:
            hx, hy = heli_tr.centroid
            px, py = helipad_tr.centroid
            heli_centroid = (hx, hy)
            helipad_centroid = (px, py)
            centroid_dist = float(np.hypot(hx - px, hy - py))
            x_gap = float(abs(hx - px))
            y_gap = float(abs(hy - py))

        if note_parts:
            notes = " | ".join(note_parts)

        return FrameResult(
            frame_idx=self._frame_idx,
            state=state,
            helicopter=heli_tr,
            helipad=helipad_tr,
            detection_ran=detection_ran,
            notes=notes,
            extras={
                "heli_track_score": heli_score,
                "helipad_track_score": helipad_score,
                "candidate_state": self.state_machine.last_candidate.value,
                "centroid_dist": centroid_dist,
                "x_gap": x_gap,
                "y_gap": y_gap,
                "heli_centroid": heli_centroid,
                "helipad_centroid": helipad_centroid,
                "helipad_locked": self._helipad_locked,
                "helipad_miss_frames": self._helipad_miss_frames(),
            },
        )
