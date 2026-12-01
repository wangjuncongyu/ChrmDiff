#!/usr/bin/env python3
"""Chromosome classification examples for ChrmDiff.

Shows two inference routes:
  1. Reconstruction-based classification (classify): denoise once per class.
  2. Prototype-based classification (classify_by_prototype): no diffusion pass.

Also shows whole-karyotype refinement with Hungarian assignment.

Run from anywhere:
    python examples/classification.py --device cuda
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from chrm_api import ChrmAPI  # noqa: E402
from utils import load_chromosome_image, preprocess_data  # noqa: E402

LABELS = [str(i) for i in range(1, 23)] + ["X", "Y"]


def class_name(label: int) -> str:
    if 1 <= label <= 22:
        return f"chr{label}"
    if label == 23:
        return "X"
    if label == 24:
        return "Y"
    return str(label)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints/chrm_diff/final.pth"))
    parser.add_argument("--vae", default=str(ROOT / "checkpoints/chrm_vae/final.pth"))
    parser.add_argument("--text-encoder", default=str(ROOT / "checkpoints/biobert_v1.1"))
    parser.add_argument("--prototypes", default=str(ROOT / "checkpoints/chrm_diff/prototypes_renji.pt"))
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--metric", choices=["cosine", "mse", "ssim"], default="cosine")
    parser.add_argument("--num-images", type=int, default=5, help="Number of demo patches to classify")
    return parser.parse_args()


def load_batch(paths: list[str]) -> tuple[np.ndarray, np.ndarray, list[int], list[str]]:
    images, masks, labels = [], [], []
    for path in paths:
        image, mask, label = load_chromosome_image(path)
        image, mask = preprocess_data(image, mask, (256, 256))
        images.append(image)
        masks.append(mask)
        labels.append(label)
    # Add an explicit channel axis: (N, H, W) -> (N, 1, H, W).
    # ensure_batched() would otherwise read a 3-D batch as (C, H, W).
    return np.stack(images)[:, None], np.stack(masks)[:, None], labels, paths


def main() -> None:
    args = parse_args()

    paths = sorted(glob.glob(str(ROOT / "demo_ims/normal patients/*/*_patches/*.PNG")))[: args.num_images]
    if not paths:
        raise SystemExit("No demo patches found in demo_ims/normal patients.")
    images, masks, file_labels, paths = load_batch(paths)
    print(f"Loaded {len(paths)} patches.")

    api = ChrmAPI(
        checkpoint_path=args.checkpoint,
        vae_checkpoint=args.vae,
        text_encoder_path=args.text_encoder,
        device=args.device,
        num_inference_steps=args.steps,
        prototypes=args.prototypes,
    )

    print("\n[1] Reconstruction-based classification")
    predictions, scores = api.classify(images, masks, metric=args.metric)
    correct = sum(int(p) == g for p, g in zip(predictions, file_labels))
    for p, g, path in zip(predictions, file_labels, paths):
        print(f"  {Path(path).name[:40]:42s} gt={class_name(g):6s} pred={class_name(int(p)):6s}")
    print(f"  agreement with filename labels: {correct}/{len(paths)}")

    print("\n[2] Prototype-based classification (no diffusion pass)")
    preds_proto, scores_proto = api.classify_by_prototype(images, masks)
    for p, g in zip(preds_proto, file_labels):
        print(f"  gt={class_name(g):6s} pred={class_name(int(p)):6s}")

    print("\n[3] Whole-karyotype refinement (Hungarian assignment)")
    cell_dirs = sorted(glob.glob(str(ROOT / "demo_ims/normal patients/*/*_patches")))
    if cell_dirs:
        karyo_paths = sorted(glob.glob(str(Path(cell_dirs[0]) / "*.PNG")))
        k_images, k_masks, _, _ = load_batch(karyo_paths)
        _, _ = api.classify(k_images, k_masks, metric=args.metric, is_whole_karyotype=True)
        result = api.last_karyotype_result or {}
        print(f"  karyotype string: {result.get('karyotype', 'n/a')}")
        print(f"  chromosomes in cell: {len(karyo_paths)}")


if __name__ == "__main__":
    main()
