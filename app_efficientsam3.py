#!/usr/bin/env python3
"""Gradio UI for EfficientSAM3 (SAM3-LiteText) text-prompt segmentation."""

from __future__ import annotations

import argparse
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import gradio as gr
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModel, AutoProcessor

# EfficientSAM3 LiteText — HF Transformers checkpoints (MobileCLIP text + SAM3 vision).
MODEL_OPTIONS = {
    "s0": "vil-uob/sam3-litetext-s0",
    "s1": "vil-uob/sam3-litetext-s1",
    "l": "vil-uob/sam3-litetext-l",
}

_PALETTE = [
    (230, 57, 70),
    (29, 185, 84),
    (66, 133, 244),
    (255, 183, 3),
    (171, 71, 188),
    (0, 188, 212),
    (255, 112, 67),
    (124, 179, 66),
]


class EfficientSam3App:
    def __init__(self, default_model: str = "s0", device: str = "auto") -> None:
        self.default_model = default_model if default_model in MODEL_OPTIONS else "s0"
        self.device = self._resolve_device(device)
        self._cache: Dict[str, Tuple[Any, Any]] = {}
        # Resizing to 1008x1008 on CPU costs ~130ms because torch fans it across
        # every core; on the GPU it is ~3ms. Cleared if the processor rejects it.
        self._proc_device = str(self.device) if self.device.type == "cuda" else None

    @staticmethod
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

    def _load(self, model_key: str) -> Tuple[Any, Any]:
        key = model_key if model_key in MODEL_OPTIONS else self.default_model
        if key in self._cache:
            return self._cache[key]
        model_id = MODEL_OPTIONS[key]
        processor = AutoProcessor.from_pretrained(model_id)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        try:
            model = AutoModel.from_pretrained(model_id, dtype=dtype)
        except TypeError:
            model = AutoModel.from_pretrained(model_id, torch_dtype=dtype)
        model.to(self.device)
        model.eval()
        self._cache[key] = (processor, model)
        return processor, model

    @staticmethod
    def _split_prompts(prompt: str) -> List[str]:
        text = (prompt or "").strip()
        if not text:
            return []
        parts = [p.strip(" .,").strip() for p in text.replace(",", ".").split(".")]
        return [p for p in parts if p]

    def _move_to_model(self, batch: Dict[str, Any], model: Any) -> Dict[str, Any]:
        dtype = next(model.parameters()).dtype
        out: Dict[str, Any] = {}
        for key, value in batch.items():
            if hasattr(value, "to"):
                value = value.to(self.device)
                if torch.is_floating_point(value):
                    value = value.to(dtype=dtype)
            out[key] = value
        return out

    def _preprocess_image(self, processor: Any, image: Image.Image) -> Dict[str, Any]:
        if self._proc_device is not None:
            try:
                return dict(
                    processor(images=image, return_tensors="pt", device=self._proc_device)
                )
            except TypeError:
                self._proc_device = None
        return dict(processor(images=image, return_tensors="pt"))

    @staticmethod
    def _instances_from_outputs(
        processor: Any,
        outputs: Any,
        prompt: str,
        threshold: float,
        mask_threshold: float,
        target_sizes: Any,
    ) -> List[Dict[str, Any]]:
        results = processor.post_process_instance_segmentation(
            outputs,
            threshold=float(threshold),
            mask_threshold=float(mask_threshold),
            target_sizes=target_sizes,
        )[0]
        masks = results.get("masks", [])
        scores = results.get("scores", [])
        boxes = results.get("boxes", results.get("bounding_boxes", []))
        out: List[Dict[str, Any]] = []
        for i, (mask, score) in enumerate(zip(masks, scores)):
            box = boxes[i] if i < len(boxes) else None
            if box is not None and hasattr(box, "tolist"):
                box = box.tolist()
            out.append(
                {
                    "label": prompt,
                    "score": float(score) if not hasattr(score, "item") else float(score.item()),
                    "mask": mask,
                    "box": box,
                }
            )
        return out

    @staticmethod
    def _overlay(
        image: Image.Image,
        instances: Sequence[Dict[str, Any]],
    ) -> Image.Image:
        base = image.convert("RGB")
        overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
        draw_box = ImageDraw.Draw(base)
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", 16)
        except OSError:
            font = ImageFont.load_default()

        for i, inst in enumerate(instances):
            color = _PALETTE[i % len(_PALETTE)]
            mask = inst["mask"]
            if mask is None:
                continue
            if hasattr(mask, "cpu"):
                mask = mask.cpu().numpy()
            mask = np.asarray(mask).astype(bool)
            if mask.ndim == 3:
                mask = mask.squeeze()
            rgba = np.zeros((*mask.shape, 4), dtype=np.uint8)
            rgba[mask] = (*color, 110)
            overlay = Image.alpha_composite(overlay, Image.fromarray(rgba, mode="RGBA"))

            box = inst.get("box")
            if box is not None:
                x1, y1, x2, y2 = [float(v) for v in box]
                draw_box.rectangle([x1, y1, x2, y2], outline=color, width=3)
            tag = f"{inst['label']} {float(inst['score']):.2f}"
            x = int(box[0]) if box is not None else 8
            y = int(max(0, (box[1] if box is not None else 24) - 22))
            tw = draw_box.textlength(tag, font=font) if hasattr(draw_box, "textlength") else 8 * len(tag)
            draw_box.rectangle([x, y, x + tw + 8, y + 18], fill=color)
            draw_box.text((x + 4, y + 1), tag, fill=(255, 255, 255), font=font)

        return Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")

    def _segment_phrases(
        self,
        processor: Any,
        model: Any,
        image: Image.Image,
        phrases: Sequence[str],
        threshold: float,
        mask_threshold: float,
    ) -> List[Dict[str, Any]]:
        """Encode the image once, then decode each text prompt against those features."""
        image_inputs = self._move_to_model(
            self._preprocess_image(processor, image),
            model,
        )
        pixel_values = image_inputs["pixel_values"]
        original_sizes = image_inputs.get("original_sizes")
        if original_sizes is None:
            original_sizes = torch.tensor([[image.height, image.width]])
        target_sizes = original_sizes.tolist() if hasattr(original_sizes, "tolist") else original_sizes

        vision_embeds = model.get_vision_features(pixel_values=pixel_values)

        instances: List[Dict[str, Any]] = []
        for phrase in phrases:
            text_inputs = self._move_to_model(
                dict(processor(text=phrase, return_tensors="pt")),
                model,
            )
            outputs = model(
                vision_embeds=vision_embeds,
                input_ids=text_inputs["input_ids"],
                attention_mask=text_inputs.get("attention_mask"),
            )
            instances.extend(
                self._instances_from_outputs(
                    processor,
                    outputs,
                    phrase,
                    threshold,
                    mask_threshold,
                    target_sizes,
                )
            )
        return instances

    def predict(
        self,
        image: Optional[Image.Image],
        prompt: str,
        threshold: float,
        mask_threshold: float,
        model_key: str,
    ) -> Tuple[Optional[Image.Image], str, str]:
        if image is None:
            return None, "Upload an image first.", ""
        phrases = self._split_prompts(prompt)
        if not phrases:
            return None, "Enter a text prompt (e.g. helicopter. yellow circle.).", ""

        processor, model = self._load(model_key)
        image = image.convert("RGB")

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        t0 = time.perf_counter()
        with torch.inference_mode():
            instances = self._segment_phrases(
                processor, model, image, phrases, threshold, mask_threshold
            )
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
        infer_s = time.perf_counter() - t0

        annotated = self._overlay(image, instances)

        peak_mib = 0.0
        if self.device.type == "cuda":
            peak_mib = torch.cuda.max_memory_allocated(self.device) / (1024**2)

        metrics = (
            f"**Model:** `{MODEL_OPTIONS.get(model_key, model_key)}`  \n"
            f"**Device:** `{self.device}`  \n"
            f"**Prompts:** `{', '.join(phrases)}`  \n"
            f"**Image encode:** `shared 1×, then {len(phrases)} prompt decode(s)`  \n"
            f"**Inference:** `{infer_s * 1000:.0f} ms`  \n"
            f"**VRAM peak:** `{peak_mib:.0f} MiB`  \n"
            f"**Masks:** `{len(instances)}`"
        )

        if not instances:
            table = "No masks above thresholds."
        else:
            rows = ["| # | Prompt | Score | Box (xyxy) |", "|---|---|---:|---|"]
            for i, inst in enumerate(instances):
                box = inst.get("box")
                if box is None:
                    box_s = "—"
                else:
                    x1, y1, x2, y2 = [int(v) for v in box]
                    box_s = f"`[{x1}, {y1}, {x2}, {y2}]`"
                rows.append(
                    f"| {i} | {inst['label']} | {float(inst['score']):.3f} | {box_s} |"
                )
            table = "\n".join(rows)

        return annotated, metrics, table


def build_ui(app: EfficientSam3App) -> gr.Blocks:
    example_image = "Screenshot From 2026-07-31 11-19-19.png"

    with gr.Blocks(title="EfficientSAM3") as demo:
        gr.Markdown(
            """
            # EfficientSAM3
            Text-prompt segmentation with **SAM3-LiteText** (EfficientSAM3 MobileCLIP text encoder).
            Separate multiple concepts with periods (e.g. `helipad. helicopter.`).
            Multiple phrases share **one image encode**, then each prompt is decoded on those features.
            """
        )
        with gr.Row():
            with gr.Column(scale=1):
                image_in = gr.Image(type="pil", label="Image")
                prompt = gr.Textbox(
                    label="Segmentation Prompt",
                    value="helipad. helicopter.",
                    placeholder="helipad. helicopter.",
                )
                run_btn = gr.Button("Run", variant="primary")
                with gr.Accordion("Advanced options", open=False):
                    model_key = gr.Dropdown(
                        choices=list(MODEL_OPTIONS.keys()),
                        value=app.default_model,
                        label="LiteText variant",
                        info="s0 fastest/smallest text encoder; l largest",
                    )
                    threshold = gr.Slider(
                        0.05, 0.95, value=0.50, step=0.01, label="Score Threshold"
                    )
                    mask_threshold = gr.Slider(
                        0.05, 0.95, value=0.50, step=0.01, label="Mask Threshold"
                    )
            with gr.Column(scale=1):
                image_out = gr.Image(type="pil", label="Result")
                metrics = gr.Markdown(label="Metrics")
                table = gr.Markdown(label="Masks")

        inputs = [image_in, prompt, threshold, mask_threshold, model_key]
        outputs = [image_out, metrics, table]
        run_btn.click(fn=app.predict, inputs=inputs, outputs=outputs)
        prompt.submit(fn=app.predict, inputs=inputs, outputs=outputs)

        gr.Examples(
            examples=[
                [example_image, "helipad. helicopter.", 0.50, 0.50, "s0"],
                [example_image, "helicopter", 0.40, 0.50, "s0"],
                [example_image, "helipad", 0.40, 0.50, "s0"],
            ],
            inputs=inputs,
            label="Try this example input!",
        )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="EfficientSAM3 Gradio frontend")
    parser.add_argument("--model", choices=list(MODEL_OPTIONS), default="s0")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7862)
    parser.add_argument("--share", action="store_true")
    parser.add_argument(
        "--preload",
        action="store_true",
        help="Load the selected model before serving",
    )
    args = parser.parse_args()

    app = EfficientSam3App(default_model=args.model, device=args.device)
    if args.preload:
        print(f"Preloading {MODEL_OPTIONS[args.model]} on {app.device} ...")
        app._load(args.model)
        print("Model ready.")

    demo = build_ui(app)
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
