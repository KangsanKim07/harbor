#!/usr/bin/env bash
set -euo pipefail
export HARBOR_SHARED_NETWORK=1

export VLM_API_KEY="${OPENAI_API_KEY}"
export VLM_API_BASE_URL="https://api.openai.com/v1"
export VLM_MODEL="gpt-5.4-mini"

N_CONCURRENT="30"
OUTPUTS="outputs/zeroshot/webgen_bench"
MAX_TASKS="101"
N_ATTEMPTS="5"

MODEL="openai/gpt-5-mini"
AGENT="terminus-2"

exec python "experiments/run_zeroshot.py" \
    --benchmark webgen-bench \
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
