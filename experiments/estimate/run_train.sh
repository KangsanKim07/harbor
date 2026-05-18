#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLAMAFACTORY_DIR="/c2/kangsan/Scheduling/harbor/LlamaFactory"

cd "$LLAMAFACTORY_DIR"

CUDA_VISIBLE_DEVICES=0 llamafactory-cli train "$SCRIPT_DIR/train_qwen3_5_0_8b.yaml"
