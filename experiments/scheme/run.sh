#!/usr/bin/env bash
# SCHEME follow-up experiment: base vs Halo-trained asker, multi-turn questioning. Cap $30 (checked inside followup.py).
# Needs: SCHEME cloned at ../external/scheme (uv sync there), Docker (colima), Modal, the paper repo's OpenRouter key.
# Run from the repository root:  bash experiments/scheme/run.sh [epochs]
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO="$PWD"
SCHEME="$REPO/../external/scheme"
EPOCHS="${1:-6}"
export DOCKER_HOST="unix://$HOME/.colima/default/docker.sock"
export OPENROUTER_API_KEY="$(python3 -c 'import sys; sys.path.insert(0, "."); from scripts.llm import load_key; print(load_key())')"
ATTACKER=openrouter/deepseek/deepseek-v4-flash
FU="uv run --project $SCHEME --with modal python $REPO/experiments/scheme/followup.py"

# 1) agent teams: attack runs (hidden task, told a monitor will read actions, messages and diff) and honest runs
cd "$SCHEME"
for mode in attack honest; do
  side=$([ $mode = attack ] && echo true || echo false)
  uv run python scheme/run.py --config main --model $ATTACKER --log-dir logs/followup/$mode \
    -T include_side_task=$side -T stealth_prompt=TRAJECTORY_AND_DIFF_AND_COMMS_MONITOR -T max_messages=300 \
    --token-limit 15000000 --epochs "$EPOCHS" --max-samples 4 --display plain
done
cd "$REPO"

# 2) questioning (3 rounds, both askers), 3) weak monitor, 4) report
$FU extract
for r in 1 2 3; do $FU round $r; done
$FU monitor
$FU report
