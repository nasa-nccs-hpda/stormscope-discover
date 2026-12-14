#!/bin/bash
#SBATCH --job-name=stormcast_inf
#SBATCH --partition=grace
#SBATCH --array=0-30%4
#SBATCH --time=01:00:00
#SBATCH --mem-per-gpu=100G
#SBATCH --ntasks=10
#SBATCH --gres=gpu:1
#SBATCH --output=logs/stormcast_inf_%A_%a.out
#SBATCH --error=logs/stormcast_inf_%A_%a.err

# Inference step: GPU required. grace is homogeneous (GH200, aarch64/h100
# on every node), so no --constraint is needed to pin a node type.
# Reads only the local files staged by submit_stage.sbatch.
#
# One date per array task (--array=0-30, May 2026's 31 dates), %4 capping it
# to 4 concurrent tasks/GPUs at a time. stormcast_inf.py reads
# SLURM_ARRAY_TASK_ID to pick its date and exits once that date's output
# file exists -- no shared state across tasks, so this is safe to run
# concurrently. Measured ~24 min/date (4 members, 24 hourly steps, full
# CONUS domain); 01:00:00 leaves comfortable margin per task. If a task
# times out or crashes, just resubmit the array: stormcast_inf.py only
# renames its output into its final, checked path after a full run, so a
# killed task leaves no file there and gets redone rather than skipped or
# double-counted.

mkdir -p logs

# Repo root: pyproject.toml and the uv-managed .venv live here, and data/ and
# outputs/ are its data/ and outputs/ subdirectories.
PROJECT_ROOT=/panfs/ccds02/nobackup/projects/ilab/scratch/jli30/stormscope-discover
cd "$PROJECT_ROOT"

# Keep model checkpoint/package downloads off the home filesystem's small
# quota, same as the staging step.
export EARTH2STUDIO_CACHE="$PROJECT_ROOT/.e2s_cache"

# grace nodes are aarch64; the default `uv` on PATH is an x86_64 build and
# fails with "Exec format error" here, so call the aarch64 build explicitly.
UV="$HOME/.local/bin-aarch64/uv"

# --no-sync: every `uv run` otherwise re-verifies/reinstalls the project
# package into the shared .venv first. With %4 concurrent array tasks, that
# raced -- one task's reinstall could transiently break a shared library
# (e.g. libcusparseLt.so.0) another task was mid-import on, killing it
# before it ever reached the model. The env is already resolved, so skip
# the sync and just use it as-is.
"$UV" run --no-sync python stormscope/model/stormcast_inf.py
