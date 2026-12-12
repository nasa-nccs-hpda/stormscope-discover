import os
import numpy as np
import pandas as pd

from earth2studio.data import DataArrayFile, RegriddedSource
from earth2studio.grids import BilinearRegridder
from earth2studio.io import NetCDF4Backend
from earth2studio.models.px import StormCast
from earth2studio.run import Pipeline, ProgressStore, work_items

os.makedirs("outputs", exist_ok=True)

dates = np.arange("2025-05-01", "2025-06-01", dtype="datetime64[D]").astype(
    "datetime64[ns]"
)

nsteps = 24
nensemble = 4
batch_size = 2
out_vars = ["u10m", "v10m", "t2m", "mslp", "refc"]

# -----------------------------
# 1. Load StormCast model (once; conditioning is no longer bound here)
# -----------------------------
package = StormCast.load_default_package()
model = StormCast.load_model(package)

print("StormCast input variables:")
print(model.input_coords()["variable"])
print("StormCast forcing (conditioning) variables:")
print(model.forcing_coords()["variable"])

# GFS conditioning is staged on its native 0.25deg lat/lon grid; StormCast's
# forcing_coords() expects it on the model's own x/y grid (same regridder
# StormCast.default_sources() uses for live GFS_FX conditioning).
regridder = BilinearRegridder("latlon-0.25deg", model.grid)

# -----------------------------
# 2. Shared progress tracking across the whole month
# -----------------------------
# Pipeline.run() closes both its output backend and its progress store on
# every call, unconditionally (earth2studio/run/pipeline.py: outputs.close()
# and _close_progress() in run()'s finally block) -- it's built for one run()
# call per output lifecycle, not many run() calls sharing one open backend.
# ProgressStore tolerates being reopened across calls (its records live on
# disk and are re-read lazily), so it's still safe to share across dates.
progress = ProgressStore(
    "outputs/.progress_may2025",
    tags={"model": "StormCast", "month": "2025-05"},
)

# -----------------------------
# 3. Run each day's ensemble forecast from its staged local files, each into
#    its own output file (one NetCDF4Backend per date, matching the shared
#    output's per-run-call lifecycle above and the per-day-file convention
#    already used for staged inputs).
# -----------------------------
for date in dates:
    ts_str = pd.to_datetime(date).strftime("%Y%m%d_%H%M%S")
    hrrr_file = f"data/hrrr_{ts_str}.nc"
    gfs_file = f"data/stormcast_conditioning_validtime_{ts_str}.nc"

    items = work_items(
        [date],
        final_lead_time=np.timedelta64(nsteps, "h"),
        members=nensemble,
        member_batch=batch_size,
    )

    if all(progress.is_done(item) for item in items):
        print(f"Skipping {ts_str}: already recorded as done")
        continue

    hrrr_source = DataArrayFile(hrrr_file)
    gfs_source = RegriddedSource(DataArrayFile(gfs_file), regridder)

    out_nc = f"outputs/stormcast_{ts_str}.nc"
    io = NetCDF4Backend(out_nc, backend_kwargs={"mode": "w", "diskless": False})

    pipeline = Pipeline.from_model(
        model,
        source=hrrr_source,
        forcing=(gfs_source,),
        output={"forecast": io},
        output_variables={"forecast": out_vars},
        progress=progress,
        device="auto",
    )
    pipeline.run(items)

    print(f"Finished StormCast forecast for {ts_str} -> {out_nc}")

print("Saved StormCast NetCDF output files under outputs/stormcast_<timestamp>.nc")
