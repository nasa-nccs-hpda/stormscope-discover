import os
import numpy as np
import pandas as pd

from earth2studio.data import HRRR, GFS_FX
from earth2studio.grids import resolve_grid
from earth2studio.models.px import StormCastCONUS

os.makedirs("data", exist_ok=True)

dates = np.arange("2025-05-01", "2025-06-01", dtype="datetime64[D]").astype(
    "datetime64[ns]"
)

# --------------------------------------------------
# 1. Get StormCastCONUS-required HRRR input variables
# --------------------------------------------------
# Derived from the real checkpoint (not the module's VARIABLES constant) so
# staged files always match whatever load_model() actually expects -- this is
# also what normalizes the legacy "mslp" alias to "msl".

package = StormCastCONUS.load_default_package()
model = StormCastCONUS.load_model(package)

hrrr_variables = np.array(model.input_coords()["variable"])

print("StormCastCONUS HRRR input variables:")
print(hrrr_variables)

# GFS conditioning variables StormCastCONUS expects.
gfs_variables = np.array(model.conditioning_variables)

# StormCastCONUS's forcing is consumed at each step's own valid time; stage
# lead 0-24h (25 values) so a 24-step rollout's conditioning is fully covered.
lead_time = np.arange(0, 25, dtype="timedelta64[h]")

hrrr = HRRR(source="aws", cache=True, verbose=True)
gfs = GFS_FX(source="aws", cache=True, verbose=True)

# HRRR()'s own lat/lon are reprojected from y/x and differ from the
# canonical "hrrr" grid registry by ~1e-14 -- an exact match is required at
# inference time (StormCastCONUS validates against the registry's lat/lon),
# so overwrite with the registry's values. Pure metadata fix; same y/x grid,
# same data.
canonical_coords = resolve_grid("hrrr").coords()

for time in dates:
    time = np.array([time])
    ts_str = pd.to_datetime(time[0]).strftime("%Y%m%d_%H%M%S")

    hrrr_file = f"data/hrrr_{ts_str}.nc"
    gfs_file = f"data/stormcast_conditioning_validtime_{ts_str}.nc"

    # --------------------------------------------------
    # 2. Stage HRRR initial condition
    # --------------------------------------------------
    da_hrrr = hrrr(time, hrrr_variables)
    da_hrrr = da_hrrr.assign_coords(
        lat=(("y", "x"), np.asarray(canonical_coords["lat"])),
        lon=(("y", "x"), np.asarray(canonical_coords["lon"])),
    )
    da_hrrr.name = "fields"
    da_hrrr.astype("float32").to_netcdf(hrrr_file)

    print(f"Saved local HRRR file: {hrrr_file}")

    # --------------------------------------------------
    # 3. Stage GFS_FX conditioning
    # --------------------------------------------------
    da_gfs = gfs(time, lead_time, gfs_variables)

    # Convert init_time + lead_time -> valid time
    base_time = da_gfs.coords["time"].values[0]
    valid_times = base_time + da_gfs.coords["lead_time"].values

    da_gfs = da_gfs.isel(time=0)
    da_gfs = da_gfs.assign_coords(time=("lead_time", valid_times))
    da_gfs = da_gfs.swap_dims({"lead_time": "time"})
    da_gfs = da_gfs.drop_vars("lead_time")

    da_gfs.name = "fields"
    da_gfs.astype("float32").to_netcdf(gfs_file)

    print(f"Saved local GFS conditioning file: {gfs_file}")
