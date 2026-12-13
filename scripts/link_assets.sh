#!/usr/bin/env bash
# Link the shared datasets, checkpoint and MedSAM code of this server into the project (no copies).
# Git ignores datasets/, checkpoints/ and third_party/. On another machine, point these links at your copies.
set -euo pipefail
cd "$(dirname "$0")/.."
SRC=${1:-/home/uday/VPTTA/LatentCompression}

mkdir -p datasets checkpoints third_party
for d in Polyp Fundus-DoFE SCGM; do
  ln -sfn "$(readlink -f "$SRC/datasets/$d")" "datasets/$d"
done
ln -sfn "$(readlink -f "$SRC/checkpoints/medsam_vit_b.pth")" checkpoints/medsam_vit_b.pth
ln -sfn "$(readlink -f "$SRC/third_party/MedSAM")" third_party/MedSAM
ls -l datasets checkpoints third_party
