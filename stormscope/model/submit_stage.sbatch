#!/bin/bash
#SBATCH --job-name=stage_scast
#SBATCH --partition=datamove
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --output=logs/stage_scast_%j.out
#SBATCH --error=logs/stage_scast_%j.err

# Staging step: needs outbound internet access (AWS S3) to fetch HRRR/GFS_FX.
# datamove nodes provide that; gpu_a100 nodes do not.

mkdir -p logs

# data/ and outputs/ live at the sc_gpu project root (where pyproject.toml and
# the uv-managed .venv are), not under stormscope-discover/ -- run from there.
PROJECT_ROOT=/gpfsm/dnb06/projects/p295/jli30/sc_gpu
cd "$PROJECT_ROOT"

# earth2studio's default cache dir (~/.cache/earth2studio) lives on the home
# filesystem, whose quota is far too small for a month of HRRR/GFS staging.
# Redirect it to the project filesystem instead.
export EARTH2STUDIO_CACHE="$PROJECT_ROOT/.cache/earth2studio"

uv run python stormscope-discover/stormscope/model/stage_scast.py
