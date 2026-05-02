import pandas as pd
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator
import os
import colormaps as cmaps
import matplotlib.ticker as mticker


def to_float_array(s):
    if pd.isna(s) or s == "":
        return np.array([])
    return np.array([float(x) for x in s.split(",")])

def to_time_array(s):
    if pd.isna(s) or s == "":
        return np.array([])
    return np.array(pd.to_datetime(s.split(",")))

def load_storm_file(path):
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    if "max_footprint_time" in df.columns:
        df["max_footprint_time"] = (
            df["max_footprint_time"]
            .astype(str)
            .str.strip()
        )
        
        df["max_footprint_time"] = (
        df["max_footprint_time"]
        .astype(str)
        .str.strip()
        .replace({"": np.nan, "nan": np.nan})
    )
    
        df["max_footprint_time"] = pd.to_datetime(
            df["max_footprint_time"], errors="coerce"
        )

    else:
        df["max_footprint_time"] = pd.NaT

    df["track_lats"]  = df["track_lats"].apply(to_float_array)
    df["track_lons"]  = df["track_lons"].apply(to_float_array)
    df["track_times"] = df["track_times"].apply(to_time_array)

    return df



storms_all = []
for yr in range(1998, 2024):
    file_path = f"99.9/{yr}/event_level_intensity.csv"
    if os.path.exists(file_path):
        df_y = load_storm_file(file_path)
        df_y["YEAR"] = yr
        storms_all.append(df_y)

df_year = pd.concat(storms_all, ignore_index=True)

df_storms = df_year[df_year["category"] == "100km"].copy()
df_storms["npts"] = df_storms["track_lats"].apply(len)
df_storms = df_storms[df_storms["npts"] > 0]

df_storms["init_lat"] = df_storms["track_lats"].apply(lambda x: x[0])
df_storms["init_lon"] = df_storms["track_lons"].apply(lambda x: x[0])



def load_lps_tracks(path):
    df = pd.read_csv(path, header=None)
    df = df.iloc[1:].reset_index(drop=True)

    tid = -1
    ids = []
    for v in df.iloc[:,0]:
        if isinstance(v, str) and v.strip().lower() == "start":
            tid += 1
            ids.append(None)
        else:
            ids.append(tid)

    df["track"] = ids
    df = df[df["track"].notna()].copy()
    df["track"] = df["track"].astype(int)

    df["lon"] = pd.to_numeric(df.iloc[:,3], errors="coerce")
    df["lat"] = pd.to_numeric(df.iloc[:,4], errors="coerce")

    df["year"]  = pd.to_numeric(df.iloc[:,11], errors="coerce").astype("Int64")
    df["month"] = pd.to_numeric(df.iloc[:,12], errors="coerce").astype("Int64")
    df["day"]   = pd.to_numeric(df.iloc[:,13], errors="coerce").astype("Int64")
    df["hour"]  = pd.to_numeric(df.iloc[:,14], errors="coerce").astype("Int64")

    df["date"] = pd.to_datetime(df[["year","month","day","hour"]])
    df = df[df["lon"].notna() & df["lat"].notna()]

    rows = []
    for track, g in df.groupby("track"):
        g = g.sort_values("date")
        for la, lo, t in zip(g["lat"], g["lon"], g["date"]):
            rows.append({"track_id": track, "lat": la, "lon": lo, "date": t})

    return pd.DataFrame(rows)

df_lps_pts = load_lps_tracks("LPS_tracks_original.csv")


# LAT_MIN, LAT_MAX = 10, 30
# LON_MIN, LON_MAX = 70, 90

# df_lps_pts = df_lps_pts[
#     (df_lps_pts["lat"] >= LAT_MIN) &
#     (df_lps_pts["lat"] <= LAT_MAX) &
#     (df_lps_pts["lon"] >= LON_MIN) &
#     (df_lps_pts["lon"] <= LON_MAX)
# ].copy()


ds_strf = xr.open_dataset("strf_850.nc")
strf = ds_strf["strf850"]
strf_times = pd.to_datetime(strf.time.values)

def get_strf_field(t):
    idx = np.argmin(np.abs(strf_times - t))
    return strf.isel(time=idx)



radius_deg = 15
npts = 121

x_rel = np.linspace(-radius_deg, radius_deg, npts)
y_rel = np.linspace(-radius_deg, radius_deg, npts)
X_rel, Y_rel = np.meshgrid(x_rel, y_rel)
circle_mask = X_rel**2 + Y_rel**2 <= radius_deg**2

psi_list = []
storm_marker_x = []
storm_marker_y = []


for tid, g in df_lps_pts.groupby("track_id"):
    for _, row in g.iterrows():

        clat, clon, t = row["lat"], row["lon"], row["date"]
        fld = get_strf_field(t)

        lat = fld.lat.values
        lon = fld.lon.values
        psi = fld.values

        if lat[0] > lat[-1]:
            lat = lat[::-1]
            psi = psi[::-1, :]

        interp = RegularGridInterpolator(
            (lat, lon), psi,
            bounds_error=False,
            fill_value=np.nan
        )

        lat_tgt = (clat + Y_rel).ravel()
        lon_tgt = (clon + X_rel).ravel()
        psi_rel = interp(np.column_stack([lat_tgt, lon_tgt])).reshape(npts, npts)
        psi_rel[~circle_mask] = np.nan
        psi_list.append(psi_rel)



from scipy.interpolate import interp1d

time_tol = pd.Timedelta(hours=3)

storm_marker_x = []
storm_marker_y = []


storm_fp = []

for _, s in df_storms.iterrows():

    t_fp = s["max_footprint_time"]
    if pd.isna(t_fp):
        continue

    track_times = s["track_times"]
    track_lats  = s["track_lats"]
    track_lons  = s["track_lons"]

    if len(track_times) < 2:
        continue

    # convert times to seconds for interpolation
    # convert times to seconds for interpolation
    tsec = (track_times - track_times[0]) / np.timedelta64(1, "s")
    t_fp_sec = (t_fp - track_times[0]) / np.timedelta64(1, "s")


    # footprint time must lie within track time range
    if t_fp_sec < tsec.min() or t_fp_sec > tsec.max():
        continue

    # interpolate storm position at max footprint time
    lat_i = interp1d(tsec, track_lats, bounds_error=False)(t_fp_sec)
    lon_i = interp1d(tsec, track_lons, bounds_error=False)(t_fp_sec)

    storm_fp.append({
        "time": t_fp,
        "lat":  lat_i,
        "lon":  lon_i
    })

storm_fp = pd.DataFrame(storm_fp)

# --- loop over every LPS point ---
for _, lps in df_lps_pts.iterrows():

    t_lps = lps["date"]
    clat  = lps["lat"]
    clon  = lps["lon"]

    # storms whose max footprint time is within ±3 hours
    mask = np.abs(storm_fp["time"] - t_lps) <= time_tol
    matched = storm_fp[mask]

    for _, st in matched.iterrows():

        dx = st["lon"] - clon
        dy = st["lat"] - clat

        if np.hypot(dx, dy) <= radius_deg:
            storm_marker_x.append(dx)
            storm_marker_y.append(dy)



psi_comp = np.nanmean(np.stack(psi_list), axis=0)
psi_comp[~circle_mask] = np.nan

dpsi_dy = np.gradient(psi_comp, y_rel, axis=0)
dpsi_dx = np.gradient(psi_comp, x_rel, axis=1)

u_field = -dpsi_dy
v_field =  dpsi_dx
speed = np.sqrt(u_field**2 + v_field**2)



bin_res = 1
bins = np.arange(-radius_deg, radius_deg + bin_res, bin_res)

sx = np.array(storm_marker_x)
sy = np.array(storm_marker_y)

density, xedges, yedges = np.histogram2d(sx, sy, bins=[bins, bins])
density = density.T

xc = 0.5 * (xedges[:-1] + xedges[1:])
yc = 0.5 * (yedges[:-1] + yedges[1:])
Xc, Yc = np.meshgrid(xc, yc)

density[(Xc**2 + Yc**2) > radius_deg**2] = np.nan



total_pts = len(sx)

q1 = np.sum((sx > 0) & (sy > 0))
q2 = np.sum((sx < 0) & (sy > 0))
q3 = np.sum((sx < 0) & (sy < 0))
q4 = np.sum((sx > 0) & (sy < 0))

pct1, pct2, pct3, pct4 = [100*q/total_pts for q in (q1, q2, q3, q4)]

sx = np.array(storm_marker_x)
sy = np.array(storm_marker_y)

total_pts = len(sx)

q1 = np.sum((sx > 0) & (sy > 0))   # NE
q2 = np.sum((sx < 0) & (sy > 0))   # NW
q3 = np.sum((sx < 0) & (sy < 0))   # SW
q4 = np.sum((sx > 0) & (sy < 0))   # SE

pct1, pct2, pct3, pct4 = [100*q/total_pts for q in (q1,q2,q3,q4)]




import colormaps as cmaps
fig, ax = plt.subplots(figsize=(5,5))


density_masked = density.copy()
density_masked[density_masked < 3] = np.nan



vmax = np.nanmax(np.abs(psi_comp))
vmin = -vmax
levels = np.linspace(-1.5e7, 1.5e7, 10)

cf = ax.contourf(
    X_rel, Y_rel, psi_comp,
    levels=levels,
    cmap=cmaps.WhiteYellowOrangeRed,
    extend="both",
    zorder=0
)

levels = np.arange(2, 22, 1)

dens_cf = ax.contourf(
    Xc, Yc, density_masked,
    levels=levels,
    cmap="tab20b_r",
    extend="both",
    zorder=2
)


θ = np.linspace(0, 2*np.pi, 360)
ax.plot(radius_deg*np.cos(θ), radius_deg*np.sin(θ), "k", lw=1.2)

ax.axvline(0, ls="--", color="k", lw=1)
ax.axhline(0, ls="--", color="k", lw=1)

ax.set_aspect("equal")


def degree_formatter(x, pos):
    return f"{x:.0f}°"

ax.xaxis.set_major_formatter(mticker.FuncFormatter(degree_formatter))
ax.yaxis.set_major_formatter(mticker.FuncFormatter(degree_formatter))

ax.tick_params(axis="both", labelsize=12, width=1.5)
for lbl in ax.get_xticklabels() + ax.get_yticklabels():
    lbl.set_fontweight("bold")


# Storm density colorbar (bottom)
cbar_dens = fig.colorbar(
    dens_cf,
    ax=ax,
    orientation="horizontal",
    pad=0.10,
)
cbar_dens.set_label("count", fontsize=8, fontweight="bold")
cbar_dens.ax.tick_params(labelsize=11, width=1.5)
for t in cbar_dens.ax.get_xticklabels():
    t.set_fontweight("bold")

# Streamfunction colorbar (right, shifted more right)
cbar_psi = fig.colorbar(
    cf,
    ax=ax,
    orientation="vertical",
    pad=0.06
)
cbar_psi.set_label("Streamfunction (m² s⁻¹)", fontsize=8, fontweight="bold")
cbar_psi.ax.tick_params(labelsize=11, width=1.5)
for t in cbar_psi.ax.get_yticklabels():
    t.set_fontweight("bold")


ax.text( 9,  13.2, f"{pct1:.1f}%", fontweight="bold", fontsize=10)
ax.text(-14.5,  13.2, f"{pct2:.1f}%", fontweight="bold", fontsize=10)
ax.text(-14.5, -13.8, f"{pct3:.1f}%", fontweight="bold", fontsize=10)
ax.text( 9, -13.8, f"{pct4:.1f}%", fontweight="bold", fontsize=10)

ax.text( 11.8,  11.5, "NE", fontsize=10, fontweight="bold", color="brown")
ax.text(-14.6,  11.5, "NW", fontsize=10, fontweight="bold", color="brown")
ax.text(-14.6, -12.0, "SW", fontsize=10, fontweight="bold", color="brown")
ax.text( 11.0, -12.0, "SE", fontsize=10, fontweight="bold", color="brown")


ax.streamplot(
    x_rel, y_rel,
    u_field, v_field,
    density=1,        # slightly denser
    color="black",
    linewidth=0.5,      # thicker for visibility
    arrowsize=1
)

plt.subplots_adjust(bottom=0.20, right=0.85)
fig.savefig("300km_99.9.pdf", dpi=600, bbox_inches="tight")
plt.show()



# ============================================================
# QUADRANT STATISTICS WITHIN 5°
# ============================================================

r_inner = 5.0
mask_5deg = np.hypot(sx, sy) <= r_inner

sx5 = sx[mask_5deg]
sy5 = sy[mask_5deg]

total_5 = len(sx5)

print("Storm markers within 5°:", total_5)

if total_5 > 0:
    q1_5 = np.sum((sx5 > 0) & (sy5 > 0))   # NE
    q2_5 = np.sum((sx5 < 0) & (sy5 > 0))   # NW
    q3_5 = np.sum((sx5 < 0) & (sy5 < 0))   # SW
    q4_5 = np.sum((sx5 > 0) & (sy5 < 0))   # SE

    pct1_5, pct2_5, pct3_5, pct4_5 = [
        100*q/total_5 for q in (q1_5, q2_5, q3_5, q4_5)
    ]
else:
    pct1_5 = pct2_5 = pct3_5 = pct4_5 = np.nan

print("Quadrant percentages within 5°:")
print(f"NE: {pct1_5:.1f}%")
print(f"NW: {pct2_5:.1f}%")
print(f"SW: {pct3_5:.1f}%")
print(f"SE: {pct4_5:.1f}%")



#
# ============================================================
category wise stats within monsson core zone domain
# ============================================================

categories = ["100km", "150km", "250km", "300km"]

time_tol = pd.Timedelta(hours=3)

# ============================================================
# LOOP OVER EACH CATEGORY
# ============================================================

for cat in categories:

    print("\n==============================")
    print(f"Processing category: {cat}")
    print("==============================")

    # --------------------------------------------------------
    # FILTER STORMS
    # --------------------------------------------------------
    df_storms_cat = df_year[df_year["category"] == cat].copy()

    df_storms_cat["npts"] = df_storms_cat["track_lats"].apply(len)
    df_storms_cat = df_storms_cat[df_storms_cat["npts"] > 0]

    df_storms_cat["init_lat"] = df_storms_cat["track_lats"].apply(lambda x: x[0])
    df_storms_cat["init_lon"] = df_storms_cat["track_lons"].apply(lambda x: x[0])

    # region filter (same as your original)
    df_storms_region = df_storms_cat[
        (df_storms_cat["init_lat"] >= 19) & (df_storms_cat["init_lat"] <= 26) &
        (df_storms_cat["init_lon"] >= 76) & (df_storms_cat["init_lon"] <= 86)
    ]

    total_storms = len(df_storms_region)
    print(f"Total {cat} storms (initial position) in region:", total_storms)

    # --------------------------------------------------------
    # PRECOMPUTE STORM FOOTPRINT POSITIONS (UNCHANGED)
    # --------------------------------------------------------
    storm_fp = []

    for _, s in df_storms_region.iterrows():

        t_fp = s["max_footprint_time"]
        if pd.isna(t_fp):
            continue

        track_times = s["track_times"]
        track_lats  = s["track_lats"]
        track_lons  = s["track_lons"]

        if len(track_times) < 2:
            continue

        tsec = (track_times - track_times[0]) / np.timedelta64(1, "s")
        t_fp_sec = (t_fp - track_times[0]) / np.timedelta64(1, "s")

        if t_fp_sec < tsec.min() or t_fp_sec > tsec.max():
            continue

        lat_i = interp1d(tsec, track_lats, bounds_error=False)(t_fp_sec)
        lon_i = interp1d(tsec, track_lons, bounds_error=False)(t_fp_sec)

        storm_fp.append({
            "time": t_fp,
            "lat":  lat_i,
            "lon":  lon_i
        })

    storm_fp = pd.DataFrame(storm_fp)

    # --------------------------------------------------------
    # MATCH WITH LPS (UNCHANGED LOGIC)
    # --------------------------------------------------------
    sx = []
    sy = []

    for _, lps in df_lps_pts.iterrows():

        t_lps = lps["date"]
        clat  = lps["lat"]
        clon  = lps["lon"]

        mask = np.abs(storm_fp["time"] - t_lps) <= time_tol
        matched = storm_fp[mask]

        for _, st in matched.iterrows():

            dx = st["lon"] - clon
            dy = st["lat"] - clat

            if np.hypot(dx, dy) <= radius_deg:
                sx.append(dx)
                sy.append(dy)

    total_pts = len(sx)

    print(f"Total number of storm–LPS matched points ({cat}):", total_pts)

    # OPTIONAL: approximate percentage (same logic, no change)
    if total_storms > 0:
        perc = 100 * total_pts / total_storms
        print(f"Approx % (match count / storms) ({cat}): {perc:.2f}")
