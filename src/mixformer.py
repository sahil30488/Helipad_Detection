"""MixFormerV2-S tracker (ONNX Runtime).

Template 112 / search 224 matches the official MixFormerV2-S settings.
Weights: AXERA-TECH/MixFormerV2 onnx/mixformer_v2_sim.onnx
"""

from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from src.types import BBoxXYXY, xywh_to_xyxy, xyxy_to_xywh


def _preload_torch_cuda_libs() -> None:
    """Make pip-shipped NVIDIA libs visible to onnxruntime-gpu."""
    try:
        import nvidia  # type: ignore
    except Exception:
        return
    root = Path(nvidia.__file__).resolve().parent
    lib_dirs = [
        root / "cublas" / "lib",
        root / "cudnn" / "lib",
        root / "cuda_runtime" / "lib",
        root / "cufft" / "lib",
        root / "curand" / "lib",
        root / "cusolver" / "lib",
        root / "cusparse" / "lib",
        root / "nccl" / "lib",
    ]
    existing = [str(p) for p in lib_dirs if p.is_dir()]
    if existing:
        os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(
            existing + ([os.environ["LD_LIBRARY_PATH"]] if os.environ.get("LD_LIBRARY_PATH") else [])
        )
    for d in existing:
        for name in sorted(Path(d).glob("lib*.so*")):
            # Preload core CUDA libs so ORT can resolve them.
            if any(k in name.name for k in ("cublasLt", "cublas.so", "cudart", "cudnn.so")):
                try:
                    ctypes.CDLL(str(name), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


_preload_torch_cuda_libs()
import onnxruntime as ort  # noqa: E402


class _Preprocessor:
    """ImageNet normalization straight to the NCHW float32 array ORT consumes.

    Kept in numpy on purpose: torch spreads these tiny crops over every CPU core,
    and the thread-pool overhead costs ~60ms per call versus ~0.6ms here.
    """

    def __init__(self) -> None:
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

    def process(self, img_arr: np.ndarray) -> np.ndarray:
        img = img_arr.astype(np.float32)
        img = (img / 255.0 - self.mean) / self.std
        return np.ascontiguousarray(img.transpose(2, 0, 1)[None])


def _sample_target(
    im: np.ndarray,
    target_bb: Sequence[float],
    search_area_factor: float,
    output_sz: int,
) -> Tuple[np.ndarray, float]:
    if im is None or getattr(im, "size", 0) == 0 or im.ndim < 2:
        raise ValueError("Empty/invalid frame for MixFormer crop")
    x, y, w, h = [float(v) for v in target_bb]
    if not math.isfinite(w) or not math.isfinite(h) or w <= 0 or h <= 0:
        raise ValueError(f"Invalid MixFormer bbox wh=({w}, {h})")
    crop_sz = math.ceil(math.sqrt(max(1.0, w * h)) * search_area_factor)
    if crop_sz < 1:
        raise ValueError("Too small bounding box for MixFormer crop")

    x1 = int(round(x + 0.5 * w - crop_sz * 0.5))
    y1 = int(round(y + 0.5 * h - crop_sz * 0.5))
    x2 = x1 + crop_sz
    y2 = y1 + crop_sz

    x1_pad = int(max(0, -x1))
    x2_pad = int(max(x2 - im.shape[1] + 1, 0))
    y1_pad = int(max(0, -y1))
    y2_pad = int(max(y2 - im.shape[0] + 1, 0))

    y_a, y_b = y1 + y1_pad, y2 - y2_pad
    x_a, x_b = x1 + x1_pad, x2 - x2_pad
    channels = im.shape[2] if im.ndim == 3 else 1
    if y_b <= y_a or x_b <= x_a:
        # Fully outside the frame — blank pad instead of an empty slice crash.
        im_crop_padded = np.zeros((crop_sz, crop_sz, channels), dtype=im.dtype)
    else:
        im_crop = im[y_a:y_b, x_a:x_b, ...] if im.ndim == 3 else im[y_a:y_b, x_a:x_b]
        if im_crop.size == 0:
            im_crop_padded = np.zeros((crop_sz, crop_sz, channels), dtype=im.dtype)
        else:
            im_crop_padded = cv2.copyMakeBorder(
                im_crop, y1_pad, y2_pad, x1_pad, x2_pad, cv2.BORDER_CONSTANT
            )
    if im_crop_padded.size == 0 or min(im_crop_padded.shape[:2]) < 1:
        raise ValueError("MixFormer crop collapsed to empty image")
    resize_factor = output_sz / float(crop_sz)
    im_crop_padded = cv2.resize(im_crop_padded, (output_sz, output_sz))
    return im_crop_padded, resize_factor


def _clip_xywh(box: List[float], H: int, W: int, margin: int = 0) -> List[float]:
    x1, y1, w, h = box
    x2, y2 = x1 + w, y1 + h
    x1 = min(max(0, x1), W - margin)
    x2 = min(max(margin, x2), W)
    y1 = min(max(0, y1), H - margin)
    y2 = min(max(margin, y2), H)
    w = max(margin, x2 - x1)
    h = max(margin, y2 - y1)
    return [float(x1), float(y1), float(w), float(h)]


def create_mixformer_session(onnx_path: str | Path, device: str = "cuda") -> ort.InferenceSession:
    """Create a shared ONNX Runtime session (reuse across helicopter + helipad trackers)."""
    providers: List[Any]
    device_s = str(device).strip().lower()
    device_id = 0
    if device_s.startswith("cuda:"):
        try:
            device_id = int(device_s.split(":", 1)[1])
        except Exception:
            device_id = 0
    if device_id > 0 and torch.cuda.is_available():
        n = int(torch.cuda.device_count())
        if n <= 0 or device_id >= n:
            device_id = 0
    if device_s.startswith("cuda") and "CUDAExecutionProvider" in ort.get_available_providers():
        providers = [
            ("CUDAExecutionProvider", {"device_id": max(0, device_id)}),
            "CPUExecutionProvider",
        ]
    else:
        providers = ["CPUExecutionProvider"]
    return ort.InferenceSession(str(onnx_path), providers=providers)


class MixFormerV2Tracker:
    """Single-object MixFormerV2-S tracker."""

    def __init__(
        self,
        onnx_path: str | Path,
        device: str = "cuda",
        search_factor: float = 4.5,
        search_size: int = 224,
        template_factor: float = 2.0,
        template_size: int = 112,
        update_interval: int = 200,
        session: Optional[ort.InferenceSession] = None,
    ) -> None:
        self.onnx_path = str(onnx_path)
        self.search_factor = float(search_factor)
        self.search_size = int(search_size)
        self.template_factor = float(template_factor)
        self.template_size = int(template_size)
        self.update_interval = int(update_interval)
        self.max_score_decay = 1.0
        self.online_size = 1
        self.preprocessor = _Preprocessor()
        self.session = session or create_mixformer_session(self.onnx_path, device=device)

        self.state: Optional[List[float]] = None  # xywh
        self.template: Optional[np.ndarray] = None
        self.online_template: Optional[np.ndarray] = None
        self.online_max_template: Optional[np.ndarray] = None
        self.max_pred_score = -1.0
        self.frame_id = 0
        self.initialized = False

    def initialize(self, frame_bgr: np.ndarray, xyxy: BBoxXYXY) -> None:
        xywh = list(xyxy_to_xywh(xyxy))
        z_patch, _ = _sample_target(
            frame_bgr, xywh, self.template_factor, self.template_size
        )
        template = self.preprocessor.process(z_patch)
        self.template = template
        self.online_template = template
        self.online_max_template = template
        self.state = xywh
        self.max_pred_score = -1.0
        self.frame_id = 0
        self.initialized = True

    def _map_box_back(self, pred_box: List[float], resize_factor: float) -> List[float]:
        assert self.state is not None
        cx_prev = self.state[0] + 0.5 * self.state[2]
        cy_prev = self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box
        half_side = 0.5 * self.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return [cx_real - 0.5 * w, cy_real - 0.5 * h, w, h]

    @staticmethod
    def _normalize_score(raw: Any) -> float:
        if hasattr(raw, "reshape"):
            val = float(np.asarray(raw).reshape(-1)[0])
        else:
            val = float(raw)
        # Some exports return logits; sigmoid if outside [0, 1].
        if val < 0.0 or val > 1.0:
            val = 1.0 / (1.0 + math.exp(-val))
        return float(val)

    def track(self, frame_bgr: np.ndarray) -> Dict[str, Any]:
        if not self.initialized or self.state is None or self.template is None:
            raise RuntimeError("MixFormerV2Tracker.initialize() must be called first")

        H, W = frame_bgr.shape[:2]
        self.frame_id += 1
        x_patch, resize_factor = _sample_target(
            frame_bgr, self.state, self.search_factor, self.search_size
        )
        search = self.preprocessor.process(x_patch)

        ort_inputs = {
            "img_t": self.template,
            "img_ot": self.online_template,
            "img_search": search,
        }
        ort_outs = self.session.run(None, ort_inputs)
        pred_boxes = np.asarray(ort_outs[0])
        pred_score = self._normalize_score(ort_outs[1])

        pred_box = (pred_boxes.reshape(-1, 4).mean(axis=0) * self.search_size / resize_factor).tolist()
        self.state = _clip_xywh(self._map_box_back(pred_box, resize_factor), H, W, margin=10)

        self.max_pred_score *= self.max_score_decay
        if pred_score > 0.5 and pred_score > self.max_pred_score:
            z_patch, _ = _sample_target(
                frame_bgr, self.state, self.template_factor, self.template_size
            )
            self.online_max_template = self.preprocessor.process(z_patch)
            self.max_pred_score = pred_score

        if self.frame_id % self.update_interval == 0:
            self.online_template = self.online_max_template
            self.max_pred_score = -1.0
            self.online_max_template = self.template

        return {
            "target_bbox_xywh": tuple(self.state),
            "target_bbox_xyxy": xywh_to_xyxy(tuple(self.state)),  # type: ignore[arg-type]
            "conf_score": pred_score,
        }

    def snapshot(self) -> Dict[str, Any]:
        """Capture mutable track state so a rejected update can be rolled back."""
        return {
            "state": list(self.state) if self.state is not None else None,
            "online_template": self.online_template,
            "online_max_template": self.online_max_template,
            "max_pred_score": float(self.max_pred_score),
            "frame_id": int(self.frame_id),
        }

    def restore(self, snap: Dict[str, Any]) -> None:
        """Undo a track() commit (search box + online template candidates)."""
        state = snap.get("state")
        self.state = list(state) if state is not None else None
        self.online_template = snap.get("online_template")
        self.online_max_template = snap.get("online_max_template")
        self.max_pred_score = float(snap.get("max_pred_score", -1.0))
        self.frame_id = int(snap.get("frame_id", 0))

    def reset(self) -> None:
        self.state = None
        self.template = None
        self.online_template = None
        self.online_max_template = None
        self.max_pred_score = -1.0
        self.frame_id = 0
        self.initialized = False
