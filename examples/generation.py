#!/usr/bin/env python3
"""Conditional generation examples for ChrmDiff.

Generate chromosome images from foreground masks and class conditions, either
from a mask alone or conditioned on an input image (img2img). Also shows how
to create a counterfactual pair under two different class labels.

Run from anywhere:
    python examples/generation.py --device cuda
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
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--image", default=None)
    parser.add_argument("--save-dir", default=str(ROOT / "examples/outputs"))
    return parser.parse_args()


def save_gray(array: np.ndarray, path: Path) -> None:
    """Save a uint8 (B, H, W, 1) generation result as PNG files."""
    for i, sample in enumerate(array):
        image = sample[..., 0] if sample.ndim == 3 else sample
        Image.fromarray(image.astype(np.uint8)).save(path.parent / f"{path.stem}_{i}{path.suffix}")


def main() -> None:
    args = parse_args()

    if args.image:
        image_path = args.image
    else:
        candidates = sorted(glob.glob(str(ROOT / "demo_ims/normal patients/*/*_patches/*.PNG")))
        if not candidates:
            raise SystemExit("No demo image found; pass --image PATH.")
        image_path = candidates[0]

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"Source image: {image_path}")

    api = ChrmAPI(
        checkpoint_path=args.checkpoint,
        vae_checkpoint=args.vae,
        text_encoder_path=args.text_encoder,
        device=args.device,
        num_inference_steps=args.steps,
    )

    image, mask, label = load_chromosome_image(image_path)
    image, mask = preprocess_data(image, mask, (256, 256))

    # [1] Mask-conditioned generation under the file's class label.
    generated = api.synthesize_from_mask(mask, label, texts="normal")
    out = save_dir / "generated_from_mask.png"
    save_gray(generated, out)
    print(f"Mask-conditioned generation saved: {out.parent / 'generated_from_mask_0.png'}")

    # [2] Image-conditioned generation (img2img).
    generated_img = api.synthesize_from_image(image, mask, label, texts="normal")
    out = save_dir / "generated_from_image.png"
    save_gray(generated_img, out)
    print(f"Image-conditioned generation saved: {out.parent / 'generated_from_image_0.png'}")

    # [3] Counterfactual pair: reconstruct the same shape under two labels.
    other_label = 3 if label != 3 else 4
    pair = api.synthesize_from_mask(
        # (2, H, W) -> (2, 1, H, W) so ensure_batched() keeps the batch axis.
        np.stack([mask, mask])[:, None],
        np.array([label, other_label]),
        texts=["normal", "normal"],
    )
    out = save_dir / "counterfactual.png"
    save_gray(pair, out)
    print(
        f"Counterfactual pair saved: label {label} and label {other_label} "
        f"-> {out.parent / 'counterfactual_0.png'}, {out.parent / 'counterfactual_1.png'}"
    )


if __name__ == "__main__":
    main()
