import os
import numpy as np
import pandas as pd

from earth2studio.data import DataArrayFile, RegriddedSource
from earth2studio.grids import BilinearRegridder
from earth2studio.io import NetCDF4Backend
from earth2studio.models.px import StormCast
from earth2studio.run import Pipeline, ProgressStore, work_items

os.makedirs("outputs", exist_ok=True)

# Smoke test: only the first date, to verify the pipeline end-to-end before
# committing GPU time to the full month.
dates = np.array(["2025-05-01"], dtype="datetime64[D]").astype("datetime64[ns]")

nsteps = 24
nensemble = 4
batch_size = 2
out_vars = ["u10m", "v10m", "t2m", "mslp", "refc"]

package = StormCast.load_default_package()
model = StormCast.load_model(package)

print("StormCast input variables:")
print(model.input_coords()["variable"])
print("StormCast forcing (conditioning) variables:")
print(model.forcing_coords()["variable"])

regridder = BilinearRegridder("latlon-0.25deg", model.grid)

out_nc = "outputs/stormcast_smoke.nc"
io = NetCDF4Backend(out_nc, backend_kwargs={"mode": "w", "diskless": False})
progress = ProgressStore(
    "outputs/.progress_smoke",
    tags={"model": "StormCast", "month": "smoke"},
)

for date in dates:
    ts_str = pd.to_datetime(date).strftime("%Y%m%d_%H%M%S")
    hrrr_file = f"data/hrrr_{ts_str}.nc"
    gfs_file = f"data/stormcast_conditioning_validtime_{ts_str}.nc"

    hrrr_source = DataArrayFile(hrrr_file)
    gfs_source = RegriddedSource(DataArrayFile(gfs_file), regridder)

    items = work_items(
        [date],
        final_lead_time=np.timedelta64(nsteps, "h"),
        members=nensemble,
        member_batch=batch_size,
    )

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

    print(f"Finished StormCast smoke-test forecast for {ts_str}")

print(f"Saved StormCast smoke-test NetCDF output to: {out_nc}")
