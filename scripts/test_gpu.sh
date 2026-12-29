#!/usr/bin/env bash
# Run from the repository root with a CUDA-enabled environment activated.
# Pass pytest options after the script name. srun forwards the caller's PATH.
# Set JOREX_GPUS=2 to include distributed tests on a single node.
set -euo pipefail
export JAX_PLATFORMS=cuda,cpu
export JOREX_REQUIRE_GPUS="${JOREX_GPUS:-1}"
export XLA_FLAGS="${XLA_FLAGS:---xla_gpu_autotune_level=0}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
srun --partition="${JOREX_PARTITION:-gpu}" --nodes=1 --ntasks=1 --gpus="${JOREX_GPUS:-1}" \
    --cpus-per-task="${JOREX_CPUS_PER_TASK:-8}" --mem="${JOREX_MEM:-16G}" \
    --time="${JOREX_TIME:-01:00:00}" --job-name=jorex-test \
    python -m pytest tests -s -q --require-gpu "$@"
