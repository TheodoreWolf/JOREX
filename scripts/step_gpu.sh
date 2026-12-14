#!/usr/bin/env bash
# Run from the repository root with the CUDA-enabled Python environment active.
set -euo pipefail
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
srun --partition="${JOREX_PARTITION:-gpu}" --nodes=1 --gpus=1 \
    --cpus-per-task="${JOREX_CPUS_PER_TASK:-4}" --mem="${JOREX_MEM:-12G}" \
    --time="${JOREX_TIME:-00:10:00}" --job-name=jorex-step \
    python -m jorex.timestep --require-gpu "$@"
