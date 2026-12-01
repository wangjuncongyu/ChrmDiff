#!/usr/bin/env bash
# ============================================================
# ChrmDiff training launcher for Linux / Ubuntu
# ------------------------------------------------------------
# Usage:
#   chmod +x train.sh
#   ./train.sh
#
# Optional environment variables:
#   CHRM_PYTHON     Python interpreter (default: python3)
#   CHRM_DATA_ROOT  Root of the dataset tree (default: /mnt/w/chrm_ddim)
#                   Set this to the real mount point on your machine, e.g.
#                     CHRM_DATA_ROOT=/data/chrm_ddim ./train.sh
#   CHRM_IMAGE_ROOTS  Optional space-separated override of all 5 image roots.
# ============================================================

set -u

cd "$(dirname "$0")" || exit 1

PYTHON="${CHRM_PYTHON:-python3}"
DATA_ROOT="${CHRM_DATA_ROOT:-/mnt/w/chrm_ddim}"  # change to your data root path

IMG_ROOTS=(
  "${DATA_ROOT}/multicenters/renji/normal_train_set"
)
# Allow a full override if the dataset layout differs from the Windows machine.
if [[ -n "${CHRM_IMAGE_ROOTS:-}" ]]; then
  read -r -a IMG_ROOTS <<< "${CHRM_IMAGE_ROOTS}"
fi

PREVIEW_MASK_DIR="${DATA_ROOT}/test_diff_masks"  # change to your data root path

echo "============================================================"
echo " ChrmDiff training (Linux)"
echo " Data root: ${DATA_ROOT}"
for p in "${IMG_ROOTS[@]}"; do echo "   ${p}"; done
echo " Preview masks: ${PREVIEW_MASK_DIR}"
echo " Interpreter:   ${PYTHON}"
echo "============================================================"
echo

"${PYTHON}" train.py \
  --img-roots "${IMG_ROOTS[@]}" \
  --checkpoint "checkpoints/chrm_diff/final.pth" \
  --output-dir "checkpoints/chrm_diff" \
  --preview-mask-dir "${PREVIEW_MASK_DIR}" \
  --epochs 500 \
  --subset-size 36000 \
  --batch-size 36 \
  --num-counterfactual-labels 12 \
  --ema-alpha 0.0 \
  --num-workers 8

EXIT_CODE=$?
echo
echo "Training process exited with code ${EXIT_CODE}."
exit "${EXIT_CODE}"
