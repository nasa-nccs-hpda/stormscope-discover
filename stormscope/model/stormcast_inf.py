import os
import numpy as np
import pandas as pd

from earth2studio.data import DataArrayFile, RegriddedSource
from earth2studio.grids import BilinearRegridder
from earth2studio.io import NetCDF4Backend
from earth2studio.models.px import StormCastCONUS
from earth2studio.run import Pipeline, work_items

os.makedirs("outputs", exist_ok=True)

dates = np.arange("2026-05-01", "2026-06-01", dtype="datetime64[D]").astype(
    "datetime64[ns]"
)

nsteps = 24
nensemble = 4
batch_size = 2
out_vars = ["u10m", "v10m", "t2m", "msl", "refc"]

# -----------------------------
# 0. One date per job: pick this job's date from the Slurm array index (see
#    submit_inf.sbatch's --array), so each run claims a GPU for well under
#    an hour instead of the whole month. Falls back to index 0 for ad hoc
#    single-date runs outside an array.
# -----------------------------
task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
if task_id >= len(dates):
    raise IndexError(
        f"SLURM_ARRAY_TASK_ID={task_id} has no matching date (only {len(dates)} dates)"
    )
date = dates[task_id]
ts_str = pd.to_datetime(date).strftime("%Y%m%d_%H%M%S")

# A date is done only once its output file has been fully written and
# renamed into place below -- a job killed mid-run leaves at most a .tmp
# file, which this check ignores, so a rerun redoes that date cleanly
# instead of mistaking a partial file for a finished one.
out_nc = f"outputs/stormcastconus_{ts_str}.nc"
if os.path.exists(out_nc):
    print(f"Skipping {ts_str}: {out_nc} already exists")
    raise SystemExit(0)

# -----------------------------
# 1. Load StormCastCONUS model
# -----------------------------
package = StormCastCONUS.load_default_package()
model = StormCastCONUS.load_model(package)

print("StormCastCONUS input variables:")
print(model.input_coords()["variable"])
print("StormCastCONUS forcing (conditioning) variables:")
print(model.forcing_coords()["variable"])

# GFS conditioning is staged on its native 0.25deg lat/lon grid; StormCastCONUS's
# forcing_coords() expects it on the model's own x/y grid (same regridder
# StormCastCONUS.default_sources() uses for live GFS_FX conditioning).
regridder = BilinearRegridder("latlon-0.25deg", model.grid)

# -----------------------------
# 2. Run this date's ensemble forecast from its staged local files
# -----------------------------
hrrr_file = f"data/hrrr_{ts_str}.nc"
gfs_file = f"data/stormcast_conditioning_validtime_{ts_str}.nc"

items = work_items(
    [date],
    final_lead_time=np.timedelta64(nsteps, "h"),
    members=nensemble,
    member_batch=batch_size,
)

hrrr_source = DataArrayFile(hrrr_file)
gfs_source = RegriddedSource(DataArrayFile(gfs_file), regridder)

tmp_nc = out_nc + ".tmp"
io = NetCDF4Backend(tmp_nc, backend_kwargs={"mode": "w", "diskless": False})

pipeline = Pipeline.from_model(
    model,
    source=hrrr_source,
    forcing=(gfs_source,),
    output={"forecast": io},
    output_variables={"forecast": out_vars},
    device="auto",
)
pipeline.run(items)

# Only now, with the file fully written, does it become visible to the
# done-check above.
os.replace(tmp_nc, out_nc)

print(f"Finished StormCastCONUS forecast for {ts_str} -> {out_nc}")
