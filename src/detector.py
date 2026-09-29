"""EfficientSAM3 (SAM3-LiteText) open-vocab detector for helicopter / helipad."""

from __future__ import annotations

import gc
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

from src.types import BBoxXYXY, Detection, clip_xyxy

log = logging.getLogger("helipad")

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


@dataclass
class _ImageEncoding:
    """One frame prepared for segmentation, with vision features reused per prompt."""

    image: Image.Image
    target_sizes: Any
    vision_embeds: Any = None


@dataclass
class _TextPrompt:
    """Text features for one phrase, computed once and reused every frame.

    Handed to the model as ``text_embeds``; its forward only reads
    ``pooler_output``, so this stands in for the text encoder's output object.
    """

    pooler_output: torch.Tensor
    attention_mask: Optional[torch.Tensor]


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
        cache_prompts: Sequence[str] = ("helicopter", "helipad"),
        drop_text_encoder: bool = True,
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
        # SAM3-LiteText exposes the vision tower separately, so one frame encode can
        # serve every prompt. Other checkpoints fall back to a full pass per prompt.
        self._shared_vision = hasattr(self.model, "get_vision_features")
        # Resizing 1008x1008 on CPU costs ~120ms because torch fans it across every
        # core; on the GPU it is ~1.5ms. Cleared if the processor rejects the kwarg.
        self._proc_device = str(self.device) if self.device.type == "cuda" else None

        # The prompts never change at runtime, so their text features are constant.
        # Computing them here lets the 81 MiB text tower be released; the cached
        # tensors are 32 KiB and always match the checkpoint they came from.
        self._text_cache: Dict[str, _TextPrompt] = {}
        phrases = [p.strip().lower() for p in cache_prompts if str(p).strip()]
        for phrase in dict.fromkeys(phrases):
            self._text_cache[phrase] = self._encode_text(phrase)
        if phrases and drop_text_encoder:
            self._drop_text_encoder()

    def _encode_text(self, phrase: str) -> _TextPrompt:
        if self.model.text_encoder is None:
            raise ValueError(
                f"Prompt {phrase!r} was not cached at startup and the text encoder "
                f"has been released. Cached prompts: {sorted(self._text_cache)}. "
                "Pass it via cache_prompts, or construct with drop_text_encoder=False."
            )
        inputs = self._to_model(self.processor(text=phrase, return_tensors="pt"))
        with torch.inference_mode():
            outputs = self.model.get_text_features(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
                return_dict=True,
            )
        return _TextPrompt(
            pooler_output=outputs.pooler_output.clone(),
            attention_mask=inputs.get("attention_mask"),
        )

    def _drop_text_encoder(self) -> None:
        """Release the text tower; every prompt now reads from ``_text_cache``."""
        if self.model.text_encoder is None:
            return
        freed = sum(
            p.numel() * p.element_size()
            for m in (self.model.text_encoder, self.model.text_projection)
            for p in m.parameters()
        )
        self.model.text_encoder = None
        self.model.text_projection = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        log.info(
            "Released SAM3 text encoder (%.1f MiB); %d prompt(s) cached: %s",
            freed / 1024**2,
            len(self._text_cache),
            ", ".join(sorted(self._text_cache)),
        )

    def _text_features(self, phrase: str) -> _TextPrompt:
        cached = self._text_cache.get(phrase)
        return cached if cached is not None else self._encode_text(phrase)

    def _threshold_for(self, phrase: str) -> float:
        if phrase == "helicopter":
            return self.helicopter_score_threshold
        return self.score_threshold

    def _to_model(self, batch: Any) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for key, value in dict(batch).items():
            if hasattr(value, "to"):
                value = value.to(self.device)
                if torch.is_floating_point(value):
                    value = value.to(dtype=self._dtype)
            out[key] = value
        return out

    def _preprocess_image(self, image: Image.Image) -> Any:
        if self._proc_device is not None:
            try:
                return self.processor(
                    images=image, return_tensors="pt", device=self._proc_device
                )
            except TypeError:
                self._proc_device = None
        return self.processor(images=image, return_tensors="pt")

    def _encode_image(self, image: Image.Image) -> _ImageEncoding:
        """Run the SAM vision tower once; every prompt decodes against these features."""
        if not self._shared_vision:
            return _ImageEncoding(
                image=image,
                target_sizes=[[image.height, image.width]],
            )

        inputs = self._to_model(self._preprocess_image(image))
        target_sizes = inputs.get("original_sizes")
        if target_sizes is None:
            target_sizes = torch.tensor([[image.height, image.width]])
        target_sizes = target_sizes.tolist() if hasattr(target_sizes, "tolist") else target_sizes

        with torch.inference_mode():
            vision_embeds = self.model.get_vision_features(pixel_values=inputs["pixel_values"])
        return _ImageEncoding(
            image=image,
            target_sizes=target_sizes,
            vision_embeds=vision_embeds,
        )

    def _run_phrase(self, enc: _ImageEncoding, phrase: str) -> Any:
        """Decode masks for one phrase against the frame's vision features."""
        if enc.vision_embeds is not None:
            vision: Dict[str, Any] = {"vision_embeds": enc.vision_embeds}
        else:  # legacy path: checkpoint has no separable vision tower
            inputs = self._to_model(self._preprocess_image(enc.image))
            vision = {"pixel_values": inputs["pixel_values"]}

        text = self._text_features(phrase)
        with torch.inference_mode():
            return self.model(
                **vision,
                text_embeds=text,
                attention_mask=text.attention_mask,
            )

    def _segment_phrase(
        self, enc: _ImageEncoding, phrase: str, score_threshold: float
    ) -> List[Detection]:
        image = enc.image
        outputs = self._run_phrase(enc, phrase)

        results = self.processor.post_process_instance_segmentation(
            outputs,
            threshold=score_threshold,
            mask_threshold=self.mask_threshold,
            target_sizes=enc.target_sizes,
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

        enc = self._encode_image(image)

        pad_xyxy = helipad_xyxy
        if "helipad" in phrases:
            pad_dets = self._segment_phrase(enc, "helipad", self._threshold_for("helipad"))
            pad_dets = self._filter_helipad(pad_dets, frame_area)
            if pad_dets:
                best["helipad"] = max(pad_dets, key=lambda d: d.score)
                pad_xyxy = best["helipad"].xyxy

        if "helicopter" in phrases:
            heli_dets = self._segment_phrase(
                enc, "helicopter", self._threshold_for("helicopter")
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
            dets = self._segment_phrase(enc, phrase, self._threshold_for(phrase))
            if dets:
                best[phrase] = max(dets, key=lambda d: d.score)
        return best
