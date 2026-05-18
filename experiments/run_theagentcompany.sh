#!/usr/bin/env bash
set -euo pipefail

# TheAgentCompany requires sequential execution — shared GitLab/Plane/OwnCloud/RocketChat
# services are reset per-task and parallel runs corrupt each other's state.
N_CONCURRENT="1"
OUTPUTS="outputs/zeroshot/theagentcompany"
MAX_TASKS="200"
N_ATTEMPTS="5"

MODEL="openai/gpt-5-mini"
AGENT="terminus-2"

# TAC services run on the host; containers use bridge networking so use the
# host-gateway IP (172.17.0.1 on Linux). Override if your setup differs.
export SERVER_HOSTNAME="${SERVER_HOSTNAME:-172.17.0.1}"

# Port overrides: defaults 8092/8091 are occupied by another experiment.
export OWNCLOUD_PORT="${OWNCLOUD_PORT:-8200}"
export PLANE_PORT="${PLANE_PORT:-8300}"

# LLM-graded checkpoints inside some tasks need these.
export LLM_API_KEY=$OPENAI_API_KEY
export LLM_BASE_URL=https://api.openai.com/v1
export LLM_MODEL=openai/gpt-5-mini

exec python "experiments/run_zeroshot.py" \
    --benchmark theagentcompany \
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
