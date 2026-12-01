# ChrmDiff: A Diffusion Model for Chromosome Synthesis, Classification, and Zero-Shot Anomaly Detection

ChrmDiff is a unified generative framework for intelligent chromosome karyotyping. A single diffusion model, conditioned on morphological masks, class labels and text prompts, supports three tasks within one pipeline:

- **Generation**: synthesize morphology-plausible chromosome images from foreground masks and class conditions.
- **Classification**: identify one of 24 chromosome classes (chr1 to chr22, X, and Y) by comparing an input with its reconstructions under all class conditions, or by nearest prototype matching.
- **Zero-shot anomaly detection**: flag structurally abnormal chromosomes without having seen abnormal samples during training, using reconstruction similarity or prototype distance, together with SSIM-based difference heatmaps.

The pretrained model was trained exclusively on normal karyotypes from multiple centers. This design enables zero-shot detection of structural abnormalities such as translocations, inversions, deletions, and duplications.

---

## Quick start: prepare weights and demo data

The pretrained weights and demo images are **not** stored in this Git repository because of their size. Download the two archives from the [ChrmDiff Hugging Face repository](https://huggingface.co/junwangcongyu/ChrmDiff) and unpack them at the repository root before running any example.

| Archive | Content | Direct download |
|---------|---------|-----------------|
| `checkpoints.zip` | Pretrained ChrmDiff weights, frozen VAE, BioBERT text encoder, and four class-prototype files | [Download](https://huggingface.co/junwangcongyu/ChrmDiff/resolve/main/checkpoints.zip) |
| `demo_ims.zip` | Demo chromosome patches, including normal, abnormal, and annotated cases | [Download](https://huggingface.co/junwangcongyu/ChrmDiff/resolve/main/demo_ims.zip) |

After cloning this repository, run:

```bash
# Download the archives (or use the links above in a browser)
wget https://huggingface.co/junwangcongyu/ChrmDiff/resolve/main/checkpoints.zip
wget https://huggingface.co/junwangcongyu/ChrmDiff/resolve/main/demo_ims.zip

# Unpack at the repository root: this recreates checkpoints/ and demo_ims/
unzip checkpoints.zip
unzip demo_ims.zip

# Install dependencies and verify the setup
pip install -r requirements.txt
python examples/quick_start.py --device cuda
```

On Windows, extract both archives with File Explorer and run the commands in a terminal. Use `--device cpu` if no GPU is available. If your download tool does not follow redirects, add `?download=true` to each URL.

---

## 1. Repository structure

Items marked `[download]` come from the two archives in the Quick start section; everything else is in this repository.

```
ChrmDiff/
├── checkpoints/                         [download] from checkpoints.zip
│   ├── chrm_diff/
│   │   ├── final.pth                    # pretrained ChrmDiff weights
│   │   ├── prototypes_autokary2022.pt   # class prototypes (per center)
│   │   ├── prototypes_chromnet.pt
│   │   ├── prototypes_fudan.pt
│   │   └── prototypes_renji.pt
│   ├── chrm_vae/
│   │   └── final.pth                    # frozen VAE weights
│   └── biobert_v1.1/                    # frozen text encoder (HF format)
├── models/
│   ├── chrm_diff.py                     # ChrmDiff, ChrmDiffuser, embedders
│   └── chrm_vae.py                      # frozen VAE
├── examples/
│   ├── quick_start.py                   # minimal load-and-run demo
│   ├── classification.py                # classification examples
│   ├── anomaly_detection.py             # anomaly detection examples
│   └── generation.py                    # conditional generation examples
├── demo_ims/                            [download] from demo_ims.zip
│   ├── normal patients/                 # normal karyotype patches
│   ├── abnormal patients/               # abnormal karyotype patches (ISCN in folder name)
│   └── abnormal_image_with_annotation/  # annotated abnormal chromosomes (LabelMe JSON)
├── chrm_api.py                          # high-level inference API (ChrmAPI)
├── chrm_dataset.py                      # training dataset
├── utils.py                             # image loading, masking, preprocessing
├── train.py                             # training script
├── train.sh                             # training launcher for Linux / Ubuntu
├── train.bat                            # training launcher for Windows
└── README.md
```

---

## 2. Installation

The code was developed and tested with Python 3.10 and PyTorch 2.x. Install the dependencies with:

```bash
pip install -r requirements.txt
```

Key dependencies: `torch`, `torchvision`, `diffusers`, `transformers`, `opencv-python`, `Pillow`, `numpy`, `scipy`, `scikit-image`.

Complete the [Quick start](#quick-start-prepare-weights-and-demo-data) step first to place `checkpoints/` and `demo_ims/` at the repository root. Keep their relative paths unchanged, or pass absolute paths to `ChrmAPI` (see Section 5).

---

## 3. Data format

### 3.1 Image files

ChrmDiff operates on individual chromosome patches. Each patch is a grayscale image in which the chromosome is the foreground. Two conventions are used throughout the codebase:

1. **Class label from filename.** The leading integer in the basename is the class index. For example, `01L.PNG` and `13_2022-00014_1_2_...PNG` are parsed as class `1` and class `13`. This is implemented by `utils.extract_label_from_filename` and is used by both training and inference.
2. **Foreground mask from thresholding.** The mask is generated automatically by `utils.generate_foreground_mask`, so no mask files are required for standard patches.

### 3.2 Class index convention

Public class labels are 1-based:

| Label | Chromosome | Label | Chromosome |
|-------|------------|-------|------------|
| 1     | chr1       | 13    | chr13      |
| 2     | chr2       | 14    | chr14      |
| ...   | ...        | ...   | ...        |
| 22    | chr22      | 23    | X          |
|       |            | 24    | Y          |

Internally the model uses 0-based indices (0 to 23) with row 0 reserved, so always pass labels in the range 1 to 24 to the public API.

### 3.3 Directory layout

`ChrmDataset` scans every `*.PNG` file recursively under each `--img-roots` directory (case sensitive), and caches the file list in `file_cache.pkl`. The demo data illustrates the expected layout:

```
demo_ims/
├── normal patients/
│   └── <patient_id>/<cell>_patches/*.PNG
├── abnormal patients/
│   └── <patient_id>@<ISCN>/<cell>_patches/*.PNG
└── abnormal_image_with_annotation/
    └── <patient_id>/<cell>_patches/<label><side>@<ISCN>.{PNG,json}
```

The folder name of an abnormal patient follows `<patient_id>@<ISCN nomenclature>`, for example `14W1864@t(10;11)(q11.2;p13)`. The annotated subset pairs each PNG with a LabelMe JSON file for visualization of the aberration.

### 3.4 Tensor shapes for inference

All images are single-channel. `utils.ensure_batched` adds the batch and channel axes automatically, so the public API accepts any of these forms:

| Input | Shape | Treated as |
|-------|-------|------------|
| Single patch | `(H, W)` | one image, `(1, 1, H, W)` |
| Batch of patches | `(N, H, W)` | N images, `(N, 1, H, W)` |
| Explicit batch | `(N, 1, H, W)` | unchanged |

The same convention applies to masks. Both the `(N, H, W)` result of `np.stack([...])` and the explicit `(N, 1, H, W)` form are accepted; the bundled examples use the explicit form so the channel axis is always unambiguous. Labels may be a scalar, a 1-D array, or a list.

---

## 4. Training

### 4.1 Quick start

On Linux or Ubuntu:

```bash
chmod +x train.sh
./train.sh
```

On Windows, double-click `train.bat` or run it from a command prompt.

Both launchers run `train.py` with the same set of hyperparameters used in the paper. Before training, open the launcher and **change the data root paths to your own dataset** (the lines marked with `change to your data root path`).

### 4.2 Configuring data and interpreter

The Linux launcher reads two optional environment variables:

```bash
# Point to your own dataset root (default: /mnt/w/chrm_ddim)
CHRM_DATA_ROOT=/data/chrm_ddim ./train.sh

# Use a specific Python interpreter
CHRM_PYTHON=/opt/conda/envs/chrm/bin/python ./train.sh

# Override all five image roots when the layout differs
CHRM_IMAGE_ROOTS="/data/a /data/b /data/c /data/d /data/e" ./train.sh
```

On Windows, set `CHRM_PYTHON` before running the batch file:

```bat
set CHRM_PYTHON=C:\ProgramData\Anaconda3\envs\your_env\python.exe
train.bat
```

### 4.3 Main arguments

| Argument | Default in launcher | Meaning |
|----------|--------------------|---------|
| `--img-roots` | five multicenter directories | Image directories to train on; may be repeated |
| `--checkpoint` | `checkpoints/chrm_diff/6.pth` | Checkpoint to resume from |
| `--output-dir` | `checkpoints/chrm_diff` | Where checkpoints and prototypes are saved |
| `--preview-mask-dir` | `test_diff_masks` | Masks used to generate preview grids |
| `--epochs` | `500` | Number of training epochs |
| `--subset-size` | `36000` | Number of images sampled per epoch |
| `--batch-size` | `36` | Training batch size |
| `--num-counterfactual-labels` | `12` | Number of counterfactual class labels |
| `--ema-alpha` | `0.0` | EMA factor for class prototypes (0 disables EMA) |
| `--num-workers` | `8` | DataLoader worker count |

Run `python train.py --help` for the full list. Training saves `final.pth` and, when EMA is enabled, a `<checkpoint>.ema.pt` sidecar containing class prototypes.

---

## 5. Inference with `ChrmAPI`

`ChrmAPI` is the single entry point for all inference tasks. Load the pretrained model as follows:

```python
from chrm_api import ChrmAPI

api = ChrmAPI(
    checkpoint_path="checkpoints/chrm_diff/final.pth",
    vae_checkpoint="checkpoints/chrm_vae/final.pth",
    text_encoder_path="checkpoints/biobert_v1.1",
    device="cuda",              # use "cpu" if no GPU is available
    num_inference_steps=3,      # DDIM steps; 3 is used in the paper
)
```

To enable prototype-based classification and detection, bind a prototype file at construction time or afterwards:

```python
api = ChrmAPI(
    ...,
    prototypes="checkpoints/chrm_diff/prototypes_renji.pt",
)
# or
api.set_prototypes("checkpoints/chrm_diff/prototypes_renji.pt")
```

Four prototype files, one per center, are included in `checkpoints.zip` from the Quick start section. Use the one matching your data distribution, or average several of them for a more generic prototype set.

### 5.1 Chromosome classification

Two methods are available:

- `classify(...)`: reconstruction-based classification. Each image is denoised once per candidate class and compared with the input. Metrics: `cosine` (default), `mse`, or `ssim`. Set `is_whole_karyotype=True` to refine a complete karyotype with Hungarian assignment under copy-number constraints.
- `classify_by_prototype(...)`: nearest-prototype classification in the frozen VAE embedding space. It requires no diffusion pass and is much faster.

```python
import glob
from utils import load_chromosome_image, preprocess_data

path = glob.glob("demo_ims/normal patients/*/*_patches/*.PNG")[0]
image, mask, _ = load_chromosome_image(path)
image, mask = preprocess_data(image, mask, (256, 256))

# Reconstruction-based
pred, scores = api.classify(image, mask, metric="cosine")
print("predicted label:", pred[0])

# Prototype-based (requires bound prototypes)
pred, scores = api.classify_by_prototype(image, mask)
print("predicted label:", pred[0])
```

### 5.2 Zero-shot anomaly detection

Two methods are available:

- `detect_anomaly(...)`: reconstruction-based. Returns a normality confidence per image (higher means more normal) and an SSIM difference heatmap that localizes the suspicious region. Requires the conditioning class label.
- `detect_anomaly_by_prototype(...)`: prototype-distance based. Returns an anomaly score per image (higher means more anomalous), the nearest class label, and the full cosine similarity matrix. No diffusion pass is required.

```python
from utils import load_chromosome_image, preprocess_data

path = "demo_ims/abnormal_image_with_annotation/14W1864/14W1864.099_patches/10R@t(10;11)(q11.2;p13).PNG"
image, mask, label = load_chromosome_image(path)
image, mask = preprocess_data(image, mask, (256, 256))

# Reconstruction-based: label 10 comes from the filename
confidence, heatmap = api.detect_anomaly(image, mask, labels=label)
print("normality confidence:", confidence[0])

# Prototype-based: higher score means more anomalous
scores, preds, sims = api.detect_anomaly_by_prototype(image, mask)
print("anomaly score:", scores[0], "nearest class:", preds[0])
```

For patient-level screening, aggregate per-chromosome confidences with the threshold and decision rule described in the paper.

### 5.3 Conditional generation

```python
from utils import load_chromosome_image, preprocess_data

path = "demo_ims/normal patients/2022-00014/F22_4_cell_291_patches/10_2022-00014_1_2_F22_4_cell_291_10_768_309_797_399.PNG"
image, mask, label = load_chromosome_image(path)
image, mask = preprocess_data(image, mask, (256, 256))

generated = api.synthesize_from_mask(mask, label, texts="normal")
# generated is a uint8 array of shape (1, 256, 256, 1)
```

Use `synthesize_from_image(image, mask, label)` for image-conditioned generation, or `synthesize_from_file(path)` to load and preprocess automatically.

---

## 6. Examples

Runnable scripts are provided in `examples/`:

```bash
python examples/quick_start.py
python examples/classification.py
python examples/anomaly_detection.py
python examples/generation.py
```

Each script accepts `--device` and checkpoint path arguments; run any script with `--help` to see its options. By default they read the demo data in `demo_ims/` and write heatmaps and generated images to `examples/outputs/`. To use your own images, pass `--image PATH` (a single chromosome patch). Patch filenames must begin with the class label, as described in Section 3.1.

---

## 7. Citation

If you use this code, please cite the ChrmDiff paper. BibTeX entry will be added upon publication.

---

## 8. License

This repository is released for academic research use only. The pretrained models are trained on clinical chromosome data and are not intended for standalone clinical diagnosis.
