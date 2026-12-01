#!/usr/bin/env python3
"""Zero-shot anomaly detection examples for ChrmDiff.

The model has only seen normal karyotypes during training. It can still flag
structurally abnormal chromosomes and localize the suspicious region.

Two inference routes are shown:
  1. Reconstruction-based (detect_anomaly): confidence plus SSIM heatmap.
  2. Prototype-based (detect_anomaly_by_prototype): distance to class centroids.

Run from anywhere:
    python examples/anomaly_detection.py --device cuda
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from chrm_api import ChrmAPI  # noqa: E402
from utils import load_chromosome_image, preprocess_data  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints/chrm_diff/final.pth"))
    parser.add_argument("--vae", default=str(ROOT / "checkpoints/chrm_vae/final.pth"))
    parser.add_argument("--text-encoder", default=str(ROOT / "checkpoints/biobert_v1.1"))
    parser.add_argument("--prototypes", default=str(ROOT / "checkpoints/chrm_diff/prototypes_renji.pt"))
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--image", default=None, help="One chromosome patch; auto-detected when omitted")
    parser.add_argument("--save-dir", default=str(ROOT / "examples/outputs"))
    return parser.parse_args()


def find_demo_images() -> tuple[str, str]:
    """Return (annotated abnormal patch, normal patch)."""
    abnormal = sorted(
        glob.glob(str(ROOT / "demo_ims/abnormal_image_with_annotation/*/*_patches/*.PNG"))
    )
    normal = sorted(glob.glob(str(ROOT / "demo_ims/normal patients/*/*_patches/*.PNG")))
    if not abnormal or not normal:
        raise SystemExit("Demo images missing; pass --image PATH.")
    return abnormal[0], normal[0]


def main() -> None:
    args = parse_args()

    abnormal_path, normal_path = find_demo_images()
    paths = [args.image] if args.image else [normal_path, abnormal_path]
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    api = ChrmAPI(
        checkpoint_path=args.checkpoint,
        vae_checkpoint=args.vae,
        text_encoder_path=args.text_encoder,
        device=args.device,
        num_inference_steps=args.steps,
        prototypes=args.prototypes,
    )

    images, masks, labels = [], [], []
    for path in paths:
        image, mask, label = load_chromosome_image(path)
        image, mask = preprocess_data(image, mask, (256, 256))
        images.append(image)
        masks.append(mask)
        labels.append(label)
    # Add an explicit channel axis: (N, H, W) -> (N, 1, H, W).
    # ensure_batched() would otherwise read a 3-D batch as (C, H, W).
    images_np = np.stack(images)[:, None]
    masks_np = np.stack(masks)[:, None]

    print("=== Reconstruction-based anomaly detection ===")
    confidences, heatmaps = api.detect_anomaly(images_np, masks_np, labels=labels)
    for path, conf in zip(paths, confidences):
        print(f"  {Path(path).name[:48]:50s} confidence={conf:.4f} (higher = more normal)")
    for path, heatmap in zip(paths, heatmaps):
        out = save_dir / f"heatmap_{Path(path).stem[:40]}.png"
        Image.fromarray(heatmap).save(out)
        print(f"  heatmap saved: {out}")

    print("\n=== Prototype-based anomaly detection ===")
    scores, preds, sims = api.detect_anomaly_by_prototype(images_np, masks_np)
    for path, score, pred in zip(paths, scores, preds):
        print(
            f"  {Path(path).name[:48]:50s} anomaly={score:.4f} "
            f"(higher = more anomalous) nearest_label={pred}"
        )

    print("\nNote: a low reconstruction confidence or a high prototype anomaly score")
    print("      indicates a structurally abnormal chromosome.")


if __name__ == "__main__":
    main()
