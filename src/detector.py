"""EfficientSAM3 (SAM3-LiteText) open-vocab detector for helicopter / helipad."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

from src.types import BBoxXYXY, Detection, clip_xyxy

DEFAULT_MODEL = "vil-uob/sam3-litetext-s0"


def _resolve_device(requested: str) -> torch.device:
    req = (requested or "auto").strip().lower()
    if req in ("cpu",):
        return torch.device("cpu")
    if req in ("auto", ""):
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if req.isdigit():
        return torch.device(f"cuda:{req}")
    if req.startswith("cuda"):
        return torch.device(req if ":" in req else "cuda:0")
    return torch.device("cpu")


def _centroid(xyxy: BBoxXYXY) -> Tuple[float, float]:
    x1, y1, x2, y2 = xyxy
    return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)


def _dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def select_helicopter(
    helis: List[Detection],
    pad_xyxy: Optional[BBoxXYXY],
    locked_heli_xyxy: Optional[BBoxXYXY] = None,
    switch_margin_px: float = 40.0,
) -> Optional[Detection]:
    """Pick the mission heli near the pad, preferring the prominent (larger) one.

    Pure centroid-distance fails when the pad box is a wide deck: a small distant
    fly-by can sit nearer the deck centroid than the large landing aircraft.
    Ranking by ``area / (dist_to_pad + eps)`` favors the approaching heli.
    """
    if not helis:
        return None
    if pad_xyxy is None:
        return max(helis, key=lambda d: d.area)

    pad_c = _centroid(pad_xyxy)

    def pad_dist(d: Detection) -> float:
        return _dist(d.centroid, pad_c)

    def mission_score(d: Detection) -> float:
        return float(d.area) / (pad_dist(d) + 1.0)

    best = max(helis, key=mission_score)
    if locked_heli_xyxy is None:
        return best

    locked_c = _centroid(locked_heli_xyxy)
    locked_match = min(helis, key=lambda d: _dist(d.centroid, locked_c))
    # Keep lock unless another candidate is clearly better on the mission score.
    if mission_score(locked_match) >= mission_score(best) * 0.85:
        return locked_match
    # Also require it to be meaningfully closer/larger — avoid tiny flips.
    if pad_dist(best) + float(switch_margin_px) >= pad_dist(locked_match) and best.area <= locked_match.area * 1.15:
        return locked_match
    return best


class EfficientSam3Detector:
    """Text-prompt segmentation via SAM3-LiteText (EfficientSAM3 text stack)."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        device: str = "auto",
        score_threshold: float = 0.40,
        helicopter_score_threshold: Optional[float] = None,
        mask_threshold: float = 0.50,
        # Reject helipad boxes that cover too much of the frame (deck / water).
        max_helipad_area_frac: float = 0.30,
        heli_switch_margin_px: float = 40.0,
    ) -> None:
        self.model_id = model_id
        self.device = _resolve_device(device)
        # Helipad (and default) threshold — kept conservative.
        self.score_threshold = float(score_threshold)
        # Lower heli threshold so multi-heli scenes surface more candidates.
        self.helicopter_score_threshold = float(
            score_threshold if helicopter_score_threshold is None else helicopter_score_threshold
        )
        self.mask_threshold = float(mask_threshold)
        self.max_helipad_area_frac = float(max_helipad_area_frac)
        self.heli_switch_margin_px = float(heli_switch_margin_px)

        self.processor = AutoProcessor.from_pretrained(model_id)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        try:
            self.model = AutoModel.from_pretrained(model_id, dtype=dtype)
        except TypeError:
            self.model = AutoModel.from_pretrained(model_id, torch_dtype=dtype)
        self.model.to(self.device)
        self.model.eval()
        self._dtype = next(self.model.parameters()).dtype

    def _threshold_for(self, phrase: str) -> float:
        if phrase == "helicopter":
            return self.helicopter_score_threshold
        return self.score_threshold

    def _segment_phrase(
        self, image: Image.Image, phrase: str, score_threshold: float
    ) -> List[Detection]:
        inputs = self.processor(images=image, text=phrase, return_tensors="pt")
        inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        for k, v in list(inputs.items()):
            if torch.is_floating_point(v):
                inputs[k] = v.to(dtype=self._dtype)

        with torch.inference_mode():
            outputs = self.model(**inputs)

        target_sizes = inputs.get("original_sizes")
        if target_sizes is None:
            target_sizes = torch.tensor([[image.height, image.width]])
        target_sizes = target_sizes.tolist() if hasattr(target_sizes, "tolist") else target_sizes

        results = self.processor.post_process_instance_segmentation(
            outputs,
            threshold=score_threshold,
            mask_threshold=self.mask_threshold,
            target_sizes=target_sizes,
        )[0]

        masks = results.get("masks", [])
        scores = results.get("scores", [])
        boxes = results.get("boxes", results.get("bounding_boxes", []))
        out: List[Detection] = []
        for i, (mask, score) in enumerate(zip(masks, scores)):
            if hasattr(mask, "cpu"):
                mask_np = mask.cpu().numpy()
            else:
                mask_np = np.asarray(mask)
            mask_np = mask_np.astype(bool)
            if mask_np.ndim == 3:
                mask_np = mask_np.squeeze()

            if i < len(boxes):
                box = boxes[i]
                if hasattr(box, "tolist"):
                    box = box.tolist()
                xyxy = clip_xyxy(tuple(float(v) for v in box[:4]), image.width, image.height)
            else:
                ys, xs = np.where(mask_np)
                if len(xs) == 0:
                    continue
                xyxy = clip_xyxy(
                    (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)),
                    image.width,
                    image.height,
                )

            sc = float(score.item()) if hasattr(score, "item") else float(score)
            out.append(Detection(label=phrase, score=sc, xyxy=xyxy, mask=mask_np))
        return out

    def _filter_helipad(self, dets: List[Detection], frame_area: float) -> List[Detection]:
        if self.max_helipad_area_frac <= 0:
            return dets
        capped: List[Detection] = []
        for d in dets:
            x1, y1, x2, y2 = d.xyxy
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            if area <= self.max_helipad_area_frac * frame_area:
                capped.append(d)
        return capped

    def detect(
        self,
        frame_bgr: np.ndarray,
        prompts: Sequence[str] = ("helicopter", "helipad"),
        *,
        helipad_xyxy: Optional[BBoxXYXY] = None,
        locked_heli_xyxy: Optional[BBoxXYXY] = None,
        heli_switch_margin_px: Optional[float] = None,
    ) -> Dict[str, Optional[Detection]]:
        """
        Run text prompts independently.

        Helipad: keep highest-score instance (after area filter).
        Helicopter: keep all above the heli score threshold, then select the one
        closest to the helipad (fallback: highest score). Optional lock hysteresis
        avoids flipping between two nearby helis on redetect.
        """
        rgb = frame_bgr[:, :, ::-1]
        image = Image.fromarray(rgb)
        phrases = [p.strip().lower() for p in prompts if str(p).strip()]
        best: Dict[str, Optional[Detection]] = {p: None for p in phrases}
        frame_area = float(image.width * image.height)
        margin = (
            self.heli_switch_margin_px
            if heli_switch_margin_px is None
            else float(heli_switch_margin_px)
        )

        pad_xyxy = helipad_xyxy
        if "helipad" in phrases:
            pad_dets = self._segment_phrase(image, "helipad", self._threshold_for("helipad"))
            pad_dets = self._filter_helipad(pad_dets, frame_area)
            if pad_dets:
                best["helipad"] = max(pad_dets, key=lambda d: d.score)
                pad_xyxy = best["helipad"].xyxy

        if "helicopter" in phrases:
            heli_dets = self._segment_phrase(
                image, "helicopter", self._threshold_for("helicopter")
            )
            best["helicopter"] = select_helicopter(
                heli_dets,
                pad_xyxy=pad_xyxy,
                locked_heli_xyxy=locked_heli_xyxy,
                switch_margin_px=margin,
            )

        # Any other prompts (unlikely): keep highest score.
        for phrase in phrases:
            if phrase in ("helicopter", "helipad"):
                continue
            dets = self._segment_phrase(image, phrase, self._threshold_for(phrase))
            if dets:
                best[phrase] = max(dets, key=lambda d: d.score)
        return best
