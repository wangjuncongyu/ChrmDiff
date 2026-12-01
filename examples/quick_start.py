#!/usr/bin/env python3
"""Minimal end-to-end demo: load ChrmDiff, classify one patch, detect anomaly.

Run from anywhere:
    python examples/quick_start.py --device cuda
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

# Make the repository root importable when running this script directly.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from chrm_api import ChrmAPI  # noqa: E402
from utils import load_chromosome_image, preprocess_data  # noqa: E402

LABELS = [str(i) for i in range(1, 23)] + ["X", "Y"]


def class_name(label: int) -> str:
    """Map a public label in 1..24 to a chromosome name."""
    if 1 <= label <= 24:
        return f"chr{LABELS[label - 1]}" if label <= 22 else LABELS[label - 1]
    return str(label)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", help="Torch device, e.g. cpu or cuda")
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints/chrm_diff/final.pth"))
    parser.add_argument("--vae", default=str(ROOT / "checkpoints/chrm_vae/final.pth"))
    parser.add_argument("--text-encoder", default=str(ROOT / "checkpoints/biobert_v1.1"))
    parser.add_argument("--image", default=None, help="Optional path to one chromosome patch")
    parser.add_argument("--steps", type=int, default=3, help="Number of DDIM steps")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.image is not None:
        image_path = args.image
    else:
        candidates = sorted(
            glob.glob(str(ROOT / "demo_ims/normal patients/*/*_patches/*.PNG"))
        )
        if not candidates:
            raise SystemExit("No demo image found. Pass --image PATH.")
        image_path = candidates[0]
    print(f"Image: {image_path}")

    api = ChrmAPI(
        checkpoint_path=args.checkpoint,
        vae_checkpoint=args.vae,
        text_encoder_path=args.text_encoder,
        device=args.device,
        num_inference_steps=args.steps,
    )

    image, mask, file_label = load_chromosome_image(image_path)
    image, mask = preprocess_data(image, mask, (256, 256))

    pred, scores = api.classify(image, mask, metric="cosine")
    top = np.argsort(-scores[0])[:3] + 1
    print("Classification (reconstruction-based):")
    print(f"  predicted: {class_name(int(pred[0]))} (label {pred[0]})")
    print("  top-3: " + ", ".join(f"{class_name(int(c))}:{scores[0, c - 1]:.3f}" for c in top))

    confidence = api.detect_anomaly(image, mask, labels=file_label, return_diff_map=False)
    print("Anomaly detection (reconstruction-based):")
    print(f"  file label: {class_name(file_label)} (label {file_label})")
    print(f"  normality confidence: {confidence[0]:.4f}  (higher means more normal)")

    if args.device == "cuda":
        print(f"Peak GPU memory: {__import__('torch').cuda.max_memory_allocated() / 1024**2:.1f} MiB")


if __name__ == "__main__":
    main()
