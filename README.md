---
title: StormCastCONUS Staging + Inference Pipeline
purpose: Slurm pipeline for staging HRRR/GFS-FX conditioning data and running earth2studio's StormCastCONUS ensemble forecast model
---

# stormscope-discover

Dedicated staging + inference pipeline for [earth2studio](https://github.com/NVIDIA/earth2studio)'s
`StormCastCONUS` model on a Slurm HPC cluster (aarch64 `grace`/`grace-cpuonly` partitions).
Given a date range, it stages local HRRR initial-condition and GFS-FX conditioning files from AWS,
then runs a 4-member, 24-step ensemble forecast per date, writing NetCDF output.

## Objectives

- Stage HRRR (initial condition) and GFS-FX (conditioning) inputs for StormCastCONUS, locally and
  reproducibly, from AWS S3
- Run StormCastCONUS inference per date as an independent Slurm array task, so each run only holds
  a GPU for well under an hour instead of for a whole month-long batch
- Keep the repo scoped to this pipeline only (`stormscope/model/stage_scast.py`,
  `stormscope/model/stormcast_inf.py`, and their two `.sbatch` launchers); unrelated scripts live
  untracked under `backup/`

## Containers

### TBD

## Quickstart

### Environment

- Python deps are managed with `uv` and a pinned `pyproject.toml`/`uv.lock`. Grace nodes are
  aarch64, so use the aarch64 `uv` build (e.g. `$HOME/.local/bin-aarch64/uv`), not the default
  x86_64 one on `PATH`.
- Set `EARTH2STUDIO_CACHE` to a path on project storage (not `$HOME`, whose quota is too small for
  a month of HRRR/GFS/model-checkpoint downloads), e.g. `$PROJECT_ROOT/.e2s_cache`.

### Staging

Fetches and caches HRRR + GFS-FX data for every date in the range defined in
`stormscope/model/stage_scast.py`, writing one `data/hrrr_<timestamp>.nc` and one
`data/stormcast_conditioning_validtime_<timestamp>.nc` per date.

```bash
sbatch stormscope/model/submit_stage.sbatch
```

Runs on `grace-cpuonly` (needs outbound internet access to AWS S3; no GPU required).

### Inference

Runs one date's StormCastCONUS ensemble forecast per Slurm array task, reading that date's staged
files from `data/` and writing `outputs/stormcastconus_<timestamp>.nc`.

```bash
sbatch stormscope/model/submit_inf.sbatch
```

Runs on `grace` (GPU required). `--array=0-N%4` maps array index to a date in
`stormcast_inf.py`'s date range via `SLURM_ARRAY_TASK_ID`, capped at 4 concurrent GPUs. Each task
skips its date if the output file already exists, so a partially-failed array can simply be
resubmitted without redoing completed dates or double-counting a killed one (output is written to
a `.tmp` file and atomically renamed into place only on success).

## Dataset Generation and Training

StormCastCONUS is used as a pretrained model (`StormCastCONUS.load_default_package()`); this repo
does not train it. "Dataset generation" here means staging the HRRR/GFS-FX inputs described above.

- HRRR variables staged are derived from the loaded checkpoint itself
  (`model.input_coords()["variable"]`), not a hardcoded list, so staged files always match what
  `load_model()` actually expects (including normalizing the legacy `"mslp"` alias to `"msl"`).
- HRRR's own lat/lon (computed from its y/x projection) differ from the canonical `"hrrr"` grid
  registry by floating-point noise (~1e-14); StormCastCONUS's geometry validation requires an exact
  match, so `stage_scast.py` overwrites HRRR's lat/lon with `resolve_grid("hrrr")`'s values before
  saving.
- GFS-FX conditioning is staged on lead times 0-24h per date (25 values) to cover a full 24-step
  rollout, then reindexed from init-time + lead-time to valid time to match what StormCastCONUS's
  forcing expects.

## Full Data Pipeline Command

```bash
sbatch stormscope/model/submit_stage.sbatch   # stage HRRR + GFS-FX for the configured date range
sbatch stormscope/model/submit_inf.sbatch     # run StormCastCONUS inference, array job (one date/task)
```

Inference depends on staging having completed for the same date range first (both scripts' date
ranges are set independently near the top of each file and must be kept in sync). Output variables
written are `u10m`, `v10m`, `t2m`, `msl`, `refc`.

## Contributors

### TBD
