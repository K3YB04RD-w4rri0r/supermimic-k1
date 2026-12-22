#!/usr/bin/env bash
# Download the K1 walking and running clips (LAFAN1, CC BY-NC-ND: do not commit or share).
set -euo pipefail
cd "$(dirname "$0")/.."

REV=2118a88d04ce1e3b61a1e5461406cd42832b9a95
curl -fL --create-dirs -o data/k1/raw/motions.parquet \
  "https://huggingface.co/datasets/whirlwind-ams/lafan_locomotion_k1/resolve/$REV/data/motions.parquet"
