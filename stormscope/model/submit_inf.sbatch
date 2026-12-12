#!/bin/bash
#SBATCH --job-name=stormcast_inf
#SBATCH --partition=gpu_a100
#SBATCH --constraint=rome
#SBATCH --time=12:00:00
#SBATCH --mem-per-gpu=100G
#SBATCH --ntasks=10
#SBATCH --gres=gpu:1
#SBATCH --output=logs/stormcast_inf_%j.out
#SBATCH --error=logs/stormcast_inf_%j.err

# Inference step: GPU required, no internet access on gpu_a100 nodes.
# Reads only the local files staged by submit_stage.sbatch.
#
# 12:00:00 is the alla100 QOS's MaxWall (the partition's own limit is 24h, but
# the QOS caps it lower). Smoke-tested at ~13.5 min/date (4 members, 24 hourly
# steps), so 31 dates is ~7h -- comfortable margin. If the job still times out
# or crashes before finishing, just resubmit: stormcast_inf.py writes one
# output file per date and checks the shared ProgressStore before touching
# each date's file, so already-completed dates are skipped on rerun rather
# than reprocessed or overwritten.

mkdir -p logs

# data/ and outputs/ live at the sc_gpu project root (where pyproject.toml and
# the uv-managed .venv are), not under stormscope-discover/ -- run from there.
PROJECT_ROOT=/gpfsm/dnb06/projects/p295/jli30/sc_gpu
cd "$PROJECT_ROOT"

# Keep model checkpoint/package downloads off the home filesystem's small
# quota, same as the staging step.
export EARTH2STUDIO_CACHE="$PROJECT_ROOT/.cache/earth2studio"

uv run python stormscope-discover/stormscope/model/stormcast_inf.py
