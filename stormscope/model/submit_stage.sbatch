#!/bin/bash
#SBATCH --job-name=stage_scast
#SBATCH --partition=grace-cpuonly
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --output=logs/stage_scast_%j.out
#SBATCH --error=logs/stage_scast_%j.err

# Staging step: needs outbound internet access (AWS S3) to fetch HRRR/GFS_FX.
# grace-cpuonly (aarch64, cpuonly) provides that; grace's GPU nodes are used
# for inference only (see submit_inf.sbatch).

mkdir -p logs

# Repo root: pyproject.toml and the uv-managed .venv live here, and data/ and
# outputs/ are its data/ and outputs/ subdirectories.
PROJECT_ROOT=/panfs/ccds02/nobackup/projects/ilab/scratch/jli30/stormscope-discover
cd "$PROJECT_ROOT"

# earth2studio's default cache dir (~/.cache/earth2studio) lives on the home
# filesystem, whose quota is far too small for a month of HRRR/GFS staging.
# Redirect it to the project filesystem instead.
export EARTH2STUDIO_CACHE="$PROJECT_ROOT/.e2s_cache"

# grace/grace-cpuonly nodes are aarch64; the default `uv` on PATH is an
# x86_64 build and fails with "Exec format error" here, so call the
# aarch64 build explicitly.
UV="$HOME/.local/bin-aarch64/uv"

# --no-sync: skip uv's implicit env re-verify/reinstall step and just use
# the already-resolved .venv as-is. Not racy here (single task), but kept
# consistent with submit_inf.sbatch, where concurrent array tasks hitting
# that sync step against the same .venv did race and crash each other.
"$UV" run --no-sync python stormscope/model/stage_scast.py
