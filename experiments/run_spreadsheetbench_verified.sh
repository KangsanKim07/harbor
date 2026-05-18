#!/usr/bin/env bash
set -euo pipefail
export HARBOR_SHARED_NETWORK=1

N_CONCURRENT="15"
OUTPUTS="outputs/zeroshot/spreadsheetbench_verified"
MAX_TASKS="200"
N_ATTEMPTS="5"

MODEL="openai/gpt-5-mini"
AGENT="terminus-2"

exec python "experiments/run_zeroshot.py" \
    --benchmark spreadsheetbench-verified \
    --model "$MODEL" \
    --agent "$AGENT" \
    --outputs "$OUTPUTS" \
    --n-concurrent "$N_CONCURRENT" \
    --agent-timeout-sec 3600 \
    --verifier-timeout-sec 3600 \
    --env-build-timeout-multiplier 10 \
    --max-tasks "$MAX_TASKS" \
    "$@" \
    -- -k "$N_ATTEMPTS"
