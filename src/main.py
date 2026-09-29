#!/usr/bin/env python3
"""CLI: EfficientSAM3 detection + MixFormerV2-S tracking helipad state pipeline."""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detector import EfficientSam3Detector
from src.pipeline import HelipadPipeline
from src.state_machine import StateMachine
from src.types import FrameResult, OpState
from src.visualizer import annotate

log = logging.getLogger("helipad")

CSV_FIELDS = [
    "video",
    "frame",
    "timestamp_s",
    "state",
    "candidate_state",
    "detection_ran",
    "heli_score",
    "heli_bbox",
    "helipad_score",
    "helipad_bbox",
    "heli_track_score",
    "helipad_track_score",
    "notes",
    "fps",
]

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
SourceKind = Union[Path, int, str]

# Tuned keys that must be present. Code fallbacks historically disagreed with
# configs/default.yaml (e.g. vote 12/15 vs 10/14) — missing keys must fail loud.
REQUIRED_CONFIG_KEYS: Dict[str, Any] = {
    "paths": ("input_dir", "output_dir", "mixformer_onnx"),
    "device": None,
    "detection": (
        "model_id",
        "score_threshold",
        "helicopter_score_threshold",
        "mask_threshold",
        "max_helipad_area_frac",
        "heli_switch_margin_px",
        "prompts",
        "drop_text_encoder",
    ),
    "tracking": (
        "redetect_score",
        "redetect_both",
        "global_redetect_every_n_frames",
        "missing_helicopter_redetect_every_n_frames",
        "missing_helipad_redetect_every_n_frames",
        "helicopter_track_every_n_frames",
        "helipad_track_every_n_frames",
        "helipad_hold_max_frames",
        "helipad_min_update_iou",
        "helipad_search_every_n_frames",
        "helipad_update_interval",
        "search_factor",
        "search_size",
        "template_factor",
        "template_size",
        "update_interval",
    ),
    "smoothing": ("heli_ema_alpha", "helipad_ema_alpha"),
    "state_machine": (
        "stationary_px",
        "stationary_frames",
        "area_window",
        "distance_window",
        "grow_ratio",
        "shrink_ratio",
        "distance_increase_ratio",
        "distance_decrease_ratio",
        "unknown_distance_increase_ratio",
        "unknown_distance_decrease_ratio",
        "unknown_x_vs_y_min_ratio",
        "vote_window",
        "vote_majority",
        "landing_to_taking_off_move_frac",
        "taking_off_to_landing_move_frac",
        "landed_exit_move_frac",
        "unknown_to_taking_off_move_frac",
        "move_smooth_frames",
        "heli_miss_hold_frames",
        "contact_dilate_px",
        "use_helipad_relative_area",
    ),
    "output": ("codec", "annotated_suffix", "csv_name"),
}


def setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )


def load_config(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    validate_config(raw, path=path)
    return raw


def validate_config(cfg: Dict[str, Any], path: Optional[Path] = None) -> None:
    """Require all tuned keys; refuse silent fallback to mismatched code defaults."""
    missing: List[str] = []
    for section, keys in REQUIRED_CONFIG_KEYS.items():
        if section not in cfg or cfg[section] is None:
            missing.append(section)
            continue
        if keys is None:
            continue
        block = cfg[section]
        if not isinstance(block, dict):
            missing.append(section)
            continue
        for key in keys:
            if key not in block or block[key] is None:
                missing.append(f"{section}.{key}")
    if missing:
        where = f" in {path}" if path is not None else ""
        raise ValueError(
            "Config missing required key(s)"
            f"{where}: {', '.join(missing)}. "
            "Refusing to run with silent code defaults that may disagree with "
            "configs/default.yaml."
        )


def resolve_device(requested: str) -> str:
    req = str(requested).strip().lower()
    if req in ("auto", ""):
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    if req.isdigit():
        return f"cuda:{req}"
    if req.startswith("cuda"):
        return req if ":" in req else "cuda:0"
    return "cpu"


def list_videos(input_dir: Path) -> List[Path]:
    return sorted(p for p in input_dir.iterdir() if p.suffix.lower() in VIDEO_EXTS)


def resolve_sources(raw: Optional[str], default_dir: Path) -> List[Tuple[SourceKind, str]]:
    if raw is None or raw == "":
        videos = list_videos(default_dir)
        if not videos:
            raise FileNotFoundError(f"No videos found in {default_dir}")
        return [(p, p.name) for p in videos]

    s = str(raw).strip()
    low = s.lower()
    if low.isdigit():
        return [(int(s), f"camera_{s}")]
    if low.startswith(("rtsp://", "http://", "https://", "tcp://")):
        return [(s, "stream")]

    path = Path(s)
    if path.is_file():
        return [(path, path.name)]
    if path.is_dir():
        videos = list_videos(path)
        if not videos:
            raise FileNotFoundError(f"No videos found in {path}")
        return [(p, p.name) for p in videos]
    raise FileNotFoundError(f"Input not found: {s}")


def build_pipeline(cfg: Dict[str, Any], device: str) -> HelipadPipeline:
    det_cfg = cfg.get("detection", {})
    tr_cfg = cfg.get("tracking", {})
    sm_cfg = cfg.get("state_machine", {})
    sm_smooth = cfg.get("smoothing", {})
    paths = cfg.get("paths", {})

    # Fallbacks match configs/default.yaml (defense if validate_config is bypassed).
    detector = EfficientSam3Detector(
        model_id=det_cfg.get("model_id", "vil-uob/sam3-litetext-s0"),
        device=device,
        score_threshold=float(det_cfg.get("score_threshold", 0.30)),
        helicopter_score_threshold=float(
            det_cfg.get(
                "helicopter_score_threshold",
                det_cfg.get("score_threshold", 0.60),
            )
        ),
        mask_threshold=float(det_cfg.get("mask_threshold", 0.50)),
        max_helipad_area_frac=float(det_cfg.get("max_helipad_area_frac", 0.60)),
        heli_switch_margin_px=float(det_cfg.get("heli_switch_margin_px", 40.0)),
        cache_prompts=tuple(det_cfg.get("prompts", ("helicopter", "helipad"))),
        drop_text_encoder=bool(det_cfg.get("drop_text_encoder", True)),
    )
    sm = StateMachine(
        stationary_px=float(sm_cfg.get("stationary_px", 8.0)),
        stationary_frames=int(sm_cfg.get("stationary_frames", 8)),
        area_window=int(sm_cfg.get("area_window", 15)),
        distance_window=int(sm_cfg.get("distance_window", 15)),
        grow_ratio=float(sm_cfg.get("grow_ratio", 1.05)),
        shrink_ratio=float(sm_cfg.get("shrink_ratio", 0.95)),
        distance_increase_ratio=float(sm_cfg.get("distance_increase_ratio", 1.02)),
        distance_decrease_ratio=float(sm_cfg.get("distance_decrease_ratio", 0.98)),
        unknown_distance_increase_ratio=float(
            sm_cfg.get("unknown_distance_increase_ratio", 1.02)
        ),
        unknown_distance_decrease_ratio=float(
            sm_cfg.get("unknown_distance_decrease_ratio", 0.995)
        ),
        unknown_x_vs_y_min_ratio=float(sm_cfg.get("unknown_x_vs_y_min_ratio", 0.25)),
        vote_window=int(sm_cfg.get("vote_window", 14)),
        vote_majority=int(sm_cfg.get("vote_majority", 10)),
        landing_to_taking_off_move_frac=float(
            sm_cfg.get(
                "landing_to_taking_off_move_frac",
                sm_cfg.get("reversal_move_frac", 0.25),
            )
        ),
        taking_off_to_landing_move_frac=float(
            sm_cfg.get(
                "taking_off_to_landing_move_frac",
                sm_cfg.get("reversal_move_frac", 0.15),
            )
        ),
        landed_exit_move_frac=float(sm_cfg.get("landed_exit_move_frac", 0.15)),
        unknown_to_taking_off_move_frac=float(
            sm_cfg.get("unknown_to_taking_off_move_frac", 0.05)
        ),
        move_smooth_frames=int(sm_cfg.get("move_smooth_frames", 5)),
        heli_miss_hold_frames=int(sm_cfg.get("heli_miss_hold_frames", 5)),
        contact_dilate_px=int(sm_cfg.get("contact_dilate_px", 10)),
        use_helipad_relative_area=bool(sm_cfg.get("use_helipad_relative_area", True)),
    )
    onnx = ROOT / paths.get("mixformer_onnx", "weights/mixformer_v2_sim.onnx")
    if not onnx.exists():
        raise FileNotFoundError(f"MixFormer ONNX not found: {onnx}")

    return HelipadPipeline(
        detector=detector,
        mixformer_onnx=onnx,
        device=device,
        redetect_score=float(tr_cfg.get("redetect_score", 0.50)),
        redetect_both=bool(tr_cfg.get("redetect_both", False)),
        global_redetect_every_n_frames=int(tr_cfg.get("global_redetect_every_n_frames", 0)),
        missing_helicopter_redetect_every_n_frames=int(
            tr_cfg.get("missing_helicopter_redetect_every_n_frames", 10)
        ),
        missing_helipad_redetect_every_n_frames=int(
            tr_cfg.get("missing_helipad_redetect_every_n_frames", 10)
        ),
        helicopter_track_every_n_frames=int(tr_cfg.get("helicopter_track_every_n_frames", 3)),
        helipad_track_every_n_frames=int(tr_cfg.get("helipad_track_every_n_frames", 35)),
        helipad_hold_max_frames=int(tr_cfg.get("helipad_hold_max_frames", 45)),
        helipad_min_update_iou=float(tr_cfg.get("helipad_min_update_iou", 0.35)),
        helipad_search_every_n_frames=int(tr_cfg.get("helipad_search_every_n_frames", 30)),
        helipad_update_interval=int(tr_cfg.get("helipad_update_interval", 10**9)),
        heli_ema_alpha=float(sm_smooth.get("heli_ema_alpha", 0.35)),
        helipad_ema_alpha=float(sm_smooth.get("helipad_ema_alpha", 0.20)),
        state_machine=sm,
        search_factor=float(tr_cfg.get("search_factor", 4.5)),
        search_size=int(tr_cfg.get("search_size", 224)),
        template_factor=float(tr_cfg.get("template_factor", 2.0)),
        template_size=int(tr_cfg.get("template_size", 112)),
        update_interval=int(tr_cfg.get("update_interval", 200)),
        detector_prompts=tuple(det_cfg.get("prompts", ("helicopter", "helipad"))),
    )


def process_video(
    pipeline: HelipadPipeline,
    source: SourceKind,
    label: str,
    output_dir: Path,
    write_video: bool,
    codec: str,
    annotated_suffix: str,
    csv_name: str = "detection_log.csv",
    max_frames: Optional[int] = None,
    max_consecutive_errors: int = 30,
) -> Path:
    cap = cv2.VideoCapture(str(source) if not isinstance(source, int) else source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source}")

    fps_in = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = Path(label).stem
    out_video = output_dir / f"{stem}{annotated_suffix}"
    csv_base = Path(csv_name).name or "detection_log.csv"
    csv_stem = Path(csv_base).stem or "detection_log"
    csv_ext = Path(csv_base).suffix or ".csv"
    csv_path = output_dir / f"{csv_stem}_{stamp}{csv_ext}"
    output_dir.mkdir(parents=True, exist_ok=True)

    writer = None
    csv_file = None
    writer_csv = None
    idx = 0
    consecutive_errors = 0
    t_wall0 = time.perf_counter()
    last_result: Optional[FrameResult] = None

    try:
        if write_video:
            fourcc = cv2.VideoWriter_fourcc(*codec)
            writer = cv2.VideoWriter(
                str(out_video), fourcc, fps_in if fps_in > 1e-3 else 24.0, (width, height)
            )

        csv_file = open(csv_path, "w", newline="", encoding="utf-8")
        writer_csv = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        writer_csv.writeheader()

        pipeline.reset()
        log.info(
            "Processing %s (%dx%d @ %.1f fps, %s frames)",
            label,
            width,
            height,
            fps_in,
            total or "?",
        )

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if max_frames is not None and idx >= max_frames:
                break

            t0 = time.perf_counter()
            try:
                result = pipeline.process(frame)
                consecutive_errors = 0
                last_result = result
            except Exception as exc:
                consecutive_errors += 1
                log.exception(
                    "Frame %d failed (%d consecutive): %s",
                    idx,
                    consecutive_errors,
                    exc,
                )
                # Soft-fail: keep last published state when possible so the log continues.
                state = last_result.state if last_result is not None else OpState.UNKNOWN
                cand = (
                    last_result.extras.get("candidate_state", state.value)
                    if last_result is not None
                    else state.value
                )
                result = FrameResult(
                    frame_idx=int(getattr(pipeline, "_frame_idx", idx)),
                    state=state,
                    helicopter=last_result.helicopter if last_result else None,
                    helipad=last_result.helipad if last_result else None,
                    detection_ran=False,
                    notes=f"frame_error:{type(exc).__name__}",
                    extras={
                        "candidate_state": cand,
                        "heli_track_score": "",
                        "helipad_track_score": "",
                    },
                )
                if consecutive_errors >= max_consecutive_errors:
                    log.error(
                        "Aborting %s after %d consecutive frame errors",
                        label,
                        consecutive_errors,
                    )
                    break

            dt = time.perf_counter() - t0
            inst_fps = 1.0 / dt if dt > 1e-9 else 0.0

            if write_video and writer is not None:
                try:
                    writer.write(annotate(frame, result, fps=inst_fps))
                except Exception:
                    log.exception("annotate/write failed at frame %d", idx)

            heli = result.helicopter
            helipad = result.helipad
            row = {
                "video": label,
                "frame": result.frame_idx,
                "timestamp_s": f"{result.frame_idx / max(fps_in, 1e-6):.3f}",
                "state": result.state.value,
                "candidate_state": result.extras.get("candidate_state", ""),
                "detection_ran": int(result.detection_ran),
                "heli_score": "" if heli is None else f"{heli.score:.4f}",
                "heli_bbox": "" if heli is None else ",".join(f"{v:.1f}" for v in heli.xyxy),
                "helipad_score": "" if helipad is None else f"{helipad.score:.4f}",
                "helipad_bbox": ""
                if helipad is None
                else ",".join(f"{v:.1f}" for v in helipad.xyxy),
                "heli_track_score": result.extras.get("heli_track_score", ""),
                "helipad_track_score": result.extras.get("helipad_track_score", ""),
                "notes": result.notes,
                "fps": f"{inst_fps:.2f}",
            }
            writer_csv.writerow(row)
            if idx % 30 == 0:
                csv_file.flush()
                log.info(
                    "  frame %d/%s state=%s cand=%s det=%s heli_mf=%s",
                    idx,
                    total or "?",
                    result.state.value,
                    result.extras.get("candidate_state"),
                    result.detection_ran,
                    result.extras.get("heli_track_score"),
                )
            idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if csv_file is not None:
            csv_file.flush()
            csv_file.close()

    elapsed = time.perf_counter() - t_wall0
    log.info(
        "Done %s: %d frames in %.1fs (%.1f FPS avg) → csv=%s%s",
        label,
        idx,
        elapsed,
        idx / elapsed if elapsed > 0 else 0.0,
        csv_path.name,
        f" video={out_video.name}" if write_video else "",
    )
    return csv_path


def run_health(config_path: Path, device_req: Optional[str] = None) -> int:
    """Cold-start readiness: config schema, MixFormer weights, ORT providers, torch device.

    Does not download the HF detection model (that is a warm/full init). Exit 0 if
    batch CLI can start; exit 1 if a required local asset or runtime is missing.
    """
    ok = True
    cfg = load_config(config_path)
    log.info("health: config OK (%s)", config_path)

    paths = cfg.get("paths", {})
    onnx = ROOT / paths.get("mixformer_onnx", "weights/mixformer_v2_sim.onnx")
    if onnx.is_file():
        log.info("health: mixformer onnx OK (%s, %d bytes)", onnx, onnx.stat().st_size)
    else:
        log.error("health: mixformer onnx MISSING (%s)", onnx)
        ok = False

    try:
        import onnxruntime as ort

        providers = list(ort.get_available_providers())
        log.info("health: onnxruntime %s providers=%s", ort.__version__, providers)
        if not providers:
            log.error("health: no ORT execution providers")
            ok = False
    except Exception as exc:
        log.error("health: onnxruntime import failed: %s", exc)
        ok = False
        providers = []

    device = resolve_device(device_req or cfg.get("device", "auto"))
    log.info("health: resolved device=%s", device)
    try:
        import torch

        log.info(
            "health: torch %s cuda_available=%s",
            torch.__version__,
            torch.cuda.is_available(),
        )
        if device == "cuda" and not torch.cuda.is_available():
            log.error("health: device=cuda but torch.cuda.is_available() is False")
            ok = False
        if device == "cuda" and providers and "CUDAExecutionProvider" not in providers:
            log.warning(
                "health: torch CUDA ok but ORT lacks CUDAExecutionProvider — MixFormer may run on CPU"
            )
    except Exception as exc:
        log.error("health: torch check failed: %s", exc)
        ok = False

    input_dir = ROOT / paths.get("input_dir", "data/videos/Helipad_Data")
    if input_dir.is_dir():
        n = len(list_videos(input_dir))
        log.info("health: default input_dir OK (%s, %d videos)", input_dir, n)
    else:
        log.warning("health: default input_dir missing (%s) — pass --source explicitly", input_dir)

    if ok:
        log.info("health: READY")
        return 0
    log.error("health: NOT READY")
    return 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Helipad state pipeline (EfficientSAM3 + MixFormerV2-S)")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs/default.yaml"))
    parser.add_argument("--source", type=str, default=None, help="Video file/dir, webcam index, or URL")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--no-write", action="store_true", help="CSV only, skip annotated video")
    parser.add_argument(
        "--health",
        action="store_true",
        help="Validate config, MixFormer weights, and ORT/torch; exit 0/1 (no inference)",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    setup_logging(args.verbose)
    if args.health:
        raise SystemExit(run_health(Path(args.config), args.device))

    cfg = load_config(Path(args.config))
    device = resolve_device(args.device or cfg.get("device", "auto"))
    paths = cfg.get("paths", {})
    out_cfg = cfg.get("output", {})

    input_dir = ROOT / paths.get("input_dir", "data/videos/Helipad_Data")
    output_dir = Path(args.output_dir) if args.output_dir else ROOT / paths.get("output_dir", "outputs")
    sources = resolve_sources(args.source, input_dir)

    log.info("device=%s  sources=%d  output=%s", device, len(sources), output_dir)
    pipeline = build_pipeline(cfg, device)

    failures = 0
    for source, label in sources:
        try:
            process_video(
                pipeline,
                source,
                label,
                output_dir,
                write_video=not args.no_write,
                codec=str(out_cfg.get("codec", "mp4v")),
                annotated_suffix=str(out_cfg.get("annotated_suffix", "_annotated.mp4")),
                csv_name=str(out_cfg.get("csv_name", "detection_log.csv")),
                max_frames=args.max_frames,
            )
        except Exception:
            failures += 1
            log.exception("Failed source %s — continuing batch", label)

    if failures:
        log.error("Completed with %d/%d source failures", failures, len(sources))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
