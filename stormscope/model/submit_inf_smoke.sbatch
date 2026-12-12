#!/bin/bash
#SBATCH --job-name=stormcast_inf_smoke
#SBATCH --partition=gpu_a100
#SBATCH --constraint=rome
#SBATCH --time=00:30:00
#SBATCH --mem-per-gpu=100G
#SBATCH --ntasks=10
#SBATCH --gres=gpu:1
#SBATCH --output=logs/stormcast_inf_smoke_%j.out
#SBATCH --error=logs/stormcast_inf_smoke_%j.err

# Smoke test: one date only, to validate the pipeline on the GPU node
# (no internet) before committing to the full month.

mkdir -p logs
PROJECT_ROOT=/gpfsm/dnb06/projects/p295/jli30/sc_gpu
cd "$PROJECT_ROOT"
export EARTH2STUDIO_CACHE="$PROJECT_ROOT/.cache/earth2studio"

uv run python stormscope-discover/stormscope/model/stormcast_inf_smoke.py
