import xarray as xr
import pandas as pd
import numpy as np
from collections import defaultdict
precip_ds = xr.open_dataset("cmorph_cropped.nc")   # hourly precipitation
cape_ds   = xr.open_dataset("cape_cropped.nc")     # daily CAPE (J/kg)
cape_ds = cape_ds.rename({"lat": "latitude", "lon": "longitude"})
precip_ds = precip_ds.sel(latitude=slice(26, 19), longitude=slice(76, 86))
cape_ds   = cape_ds.sel(latitude=slice(26, 19), longitude=slice(76, 86))
precip = precip_ds["cmorph"]  # (time, lat, lon)
cape   = cape_ds["tcwv"]      # (time, lat, lon)
precip = precip.sel(time=precip['time'].dt.month.isin([4, 5, 6, 7, 8, 9]))
cape   = cape.sel(time=cape['time'].dt.month.isin([4, 5, 6, 7, 8, 9]))
precip_time = pd.to_datetime(precip['time'].values)
cape_time   = pd.to_datetime(cape['time'].values)
precip_day = pd.Series(precip_time).dt.floor("D")
cape_day   = pd.Series(cape_time).dt.floor("D")
day_to_indices = defaultdict(list)
for i, d in enumerate(precip_day):
    day_to_indices[d].append(i)

valid_precip_days = sorted([d for d, idxs in day_to_indices.items() if len(idxs) == 24])
valid_precip_days = [d for d in valid_precip_days if d in cape_day.values]
valid_hour_indices = []
for d in valid_precip_days:
    valid_hour_indices.extend(day_to_indices[d])

precip_clean = precip.isel(time=valid_hour_indices)
cape_mask = cape_day.isin(valid_precip_days).values
cape_clean = cape[cape_mask]
precip_np = precip_clean.values
cape_np   = cape_clean.values
precip_reshaped = precip_np.reshape((len(valid_precip_days), 24, *precip_np.shape[1:]))
cape_bins = np.arange(0, 80, 1)  # 1 J/kg bins (adjust as needed)
percentiles = [99, 99.5, 99.9]

extreme_events = {
    "date": [],
    "cape_bin_start": [],
    "cape_bin_end": [],
    "type": [],
    "percentile": [],
    "precip_value": []
}

n_days, _, lat, lon = precip_reshaped.shape

hourly_vals_by_bin = {f"{b}_{b+1}": [] for b in range(0, 80)}
daily_vals_by_bin  = {f"{b}_{b+1}": [] for b in range(0, 80)}

for i in range(n_days):
    daily_cape = cape_np[i]
    daily_precip = precip_reshaped[i]
    top3_daily_precip = np.sort(daily_precip, axis=0)[-3:, :, :]
    daily_sum = np.nansum(daily_precip, axis=0)

    for bin_start, bin_end in zip(cape_bins[:-1], cape_bins[1:]):
        mask = (daily_cape >= bin_start) & (daily_cape < bin_end)
        if not np.any(mask):
            continue

        mask_3d = np.broadcast_to(mask, top3_daily_precip.shape)
        top3_vals = top3_daily_precip[mask_3d]
        top3_vals = top3_vals[top3_vals > 0.1]
        if top3_vals.size > 0:
            hourly_vals_by_bin[f"{int(bin_start)}_{int(bin_end)}"].extend(top3_vals)

        daily_vals = daily_sum[mask]
        daily_vals = daily_vals[daily_vals > 0.1]
        if daily_vals.size > 0:
            daily_vals_by_bin[f"{int(bin_start)}_{int(bin_end)}"].extend(daily_vals)
hourly_thresholds = {}
daily_thresholds  = {}

for bin_label, vals in hourly_vals_by_bin.items():
    if len(vals) > 0:
        hourly_thresholds[bin_label] = {
            p: np.percentile(vals, p) for p in percentiles
        }

for bin_label, vals in daily_vals_by_bin.items():
    if len(vals) > 0:
        daily_thresholds[bin_label] = {
            p: np.percentile(vals, p) for p in percentiles
        }

for i, day in enumerate(valid_precip_days):
    daily_cape   = cape_np[i]           # (lat, lon)
    daily_precip = precip_reshaped[i]   # (24, lat, lon)

    top3_hourly = np.sort(daily_precip, axis=0)[-3:, :, :]
 
    sum_daily = np.nansum(daily_precip, axis=0)

    for bin_start, bin_end in zip(cape_bins[:-1], cape_bins[1:]):
        bin_label = f"{int(bin_start)}_{int(bin_end)}"
        mask = (daily_cape >= bin_start) & (daily_cape < bin_end)
        if not np.any(mask):
            continue

        if bin_label in hourly_thresholds:
            for p in percentiles:
                thresh = hourly_thresholds[bin_label][p]
                values = top3_hourly                     # (3, lat, lon)
                mask_3d = np.broadcast_to(mask, values.shape)
                extreme_mask = mask_3d & (values >= thresh)
                extreme_vals = values[extreme_mask]
                for val in extreme_vals.flatten():
                    extreme_events["date"].append(day.strftime("%Y-%m-%d"))
                    extreme_events["cape_bin_start"].append(bin_start)
                    extreme_events["cape_bin_end"].append(bin_end)
                    extreme_events["type"].append("top3_hourly")
                    extreme_events["percentile"].append(p)
                    extreme_events["precip_value"].append(val)

        if bin_label in daily_thresholds:
            for p in percentiles:
                thresh = daily_thresholds[bin_label][p]
                extreme_mask = mask & (sum_daily >= thresh)
                extreme_vals = sum_daily[extreme_mask]
                for val in extreme_vals.flatten():
                    extreme_events["date"].append(day.strftime("%Y-%m-%d"))
                    extreme_events["cape_bin_start"].append(bin_start)
                    extreme_events["cape_bin_end"].append(bin_end)
                    extreme_events["type"].append("daily_sum")
                    extreme_events["percentile"].append(p)
                    extreme_events["precip_value"].append(val)

df_extreme = pd.DataFrame(extreme_events)
df_extreme.sort_values(by=["date", "type", "percentile"], inplace=True)
df_extreme.to_csv("miso_tcwq/ci_tcwv.csv", index=False)

import xarray as xr
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

t2m_ds = xr.open_dataset("daily_mean_t2m.nc")
precip_ds = xr.open_dataset("cmorph_cropped.nc")

t2m_ds = t2m_ds.sel(time=t2m_ds['time'].dt.month.isin([4, 5, 6, 7, 8, 9]))
precip_ds = precip_ds.sel(time=precip_ds['time'].dt.month.isin([4, 5, 6, 7, 8, 9]))

# === Select NEI Region ===
# precip_ds = precip_ds.sel(latitude=slice(32, 23), longitude=slice(68.06, 75.79))
# t2m_ds = t2m_ds.sel(latitude=slice(32, 23), longitude=slice(68.06, 75.79))
# precip_ds = precip_ds.sel(latitude=slice(29.47, 22.04), longitude=slice(88.50, 97.45))
# t2m_ds = t2m_ds.sel(latitude=slice(29.47, 22.04), longitude=slice(88.50, 97.45))

precip_ds = precip_ds.sel(latitude=slice(26, 19), longitude=slice(76, 86))
t2m_ds = t2m_ds.sel(latitude=slice(26, 19), longitude=slice(76, 86))

precip = precip_ds["cmorph"]        # (time, lat, lon) — hourly
t2m = t2m_ds["daily_mean_t2m"]      # (time, lat, lon) — daily

precip_time = pd.to_datetime(precip['time'].values)
t2m_time = pd.to_datetime(t2m['time'].values)
precip_day = pd.Series(precip_time).dt.floor("D")

day_to_indices = defaultdict(list)
for i, d in enumerate(precip_day):
    day_to_indices[d].append(i)
valid_precip_days = sorted([d for d, idxs in day_to_indices.items() if len(idxs) == 24])
valid_precip_days = [d for d in valid_precip_days if d in t2m_time]
valid_hour_indices = []
for d in valid_precip_days:
    valid_hour_indices.extend(day_to_indices[d])
precip_clean = precip.isel(time=valid_hour_indices)
t2m_clean = t2m.sel(time=valid_precip_days)
assert precip_clean.sizes['time'] == len(valid_precip_days) * 24
assert t2m_clean.sizes['time'] == len(valid_precip_days)
precip_np = precip_clean.values
t2m_np = t2m_clean.values
precip_reshaped = precip_np.reshape((len(valid_precip_days), 24, *precip_np.shape[1:]))
temp_bins = np.arange(0, 55, 1)  # 1°C bins
bin_labels = [f"{temp_bins[i]}_{temp_bins[i+1]}" for i in range(len(temp_bins) - 1)]
bin_hourly_all = {b: [] for b in bin_labels}
bin_daily_sum  = {b: [] for b in bin_labels}
n_days, n_hours, lat, lon = precip_reshaped.shape

for i in range(n_days):
    daily_temp = t2m_np[i]                     # shape (lat, lon)
    daily_precip = precip_reshaped[i]          # shape (24, lat, lon)
    top3_daily_precip = np.sort(daily_precip, axis=0)[-3:, :, :]

    sum_daily = np.sum(daily_precip, axis=0)   # daily total precipitation

    for bin_start, bin_end in zip(temp_bins[:-1], temp_bins[1:]):
        bin_label = f"{bin_start}_{bin_end}"
        mask = (daily_temp >= bin_start) & (daily_temp < bin_end)
        mask_3d = np.broadcast_to(mask, top3_daily_precip.shape)
        hourly_vals = top3_daily_precip[mask_3d & (top3_daily_precip > 0.1)]
        bin_hourly_all[bin_label].extend(hourly_vals.flatten())
        daily_vals = sum_daily[mask & (sum_daily > 0.1)]
        bin_daily_sum[bin_label].extend(daily_vals.flatten())
percentiles = [99, 99.5, 99.9]
results = {
    'bin': [],
    'temp_bin_start': [],
    'temp_bin_end': [],
    'type': [],
    'percentile': [],
    'value': [],
    'std': []
}
for bin_label in bin_labels:
    bin_start, bin_end = map(int, bin_label.split("_"))

    hourly_vals = np.array(bin_hourly_all[bin_label])
    daily_vals  = np.array(bin_daily_sum[bin_label])

    for p in percentiles:
        if len(hourly_vals) > 0:
            results['bin'].append(bin_label)
            results['temp_bin_start'].append(bin_start)
            results['temp_bin_end'].append(bin_end)
            results['type'].append("hourly_top3")
            results['percentile'].append(p)
            results['value'].append(np.percentile(hourly_vals, p))
            results['std'].append(np.std(hourly_vals))

        if len(daily_vals) > 0:
            results['bin'].append(bin_label)
            results['temp_bin_start'].append(bin_start)
            results['temp_bin_end'].append(bin_end)
            results['type'].append("daily_sum")
            results['percentile'].append(p)
            results['value'].append(np.percentile(daily_vals, p))
            results['std'].append(np.std(daily_vals))
df_results = pd.DataFrame(results)
df_results.sort_values(by=['temp_bin_start', 'type', 'percentile'], inplace=True)
df_results["bin_center"] = (df_results["temp_bin_start"] + df_results["temp_bin_end"]) / 2
types = ["daily_sum", "hourly_top3"]
colors = {99: 'black', 99.5: 'red', 99.9: 'green'}

for t in types:
    fig, ax = plt.subplots(figsize=(10, 6))

    for p in percentiles:
        df_subset = df_results[(df_results["type"] == t) & (df_results["percentile"] == p)]

        ax.errorbar(
            df_subset["bin_center"],
            df_subset["value"],
            yerr=df_subset["std"],
            label=f"{p}th",
            color=colors[p],
            fmt='o-',
            capsize=4,
            linewidth=2,
            markersize=6
        )

    ax.set_title(f"{t.replace('_', ' ').title()} Precipitation vs. Daily Mean Temperature", fontsize=20, fontweight='bold')
    ax.set_xlabel("Temperature (°C)", fontsize=20, fontweight='bold')
    ax.set_ylabel("Precipitation (mm)", fontsize=20, fontweight='bold')
    
    ax.tick_params(axis='both', which='major', labelsize=16, width=2)
    ax.spines['top'].set_visible(True)
    ax.spines['right'].set_visible(True)
    ax.spines['left'].set_linewidth(2)
    ax.spines['bottom'].set_linewidth(2)

    ax.grid(False)
    ax.legend(title="Percentile", fontsize=14, title_fontsize=16)

    plt.tight_layout()
    plt.show()


extreme_events = {
    "date": [],
    "temp_bin_start": [],
    "temp_bin_end": [],
    "type": [],
    "percentile": [],
    "precip_value": []
}

for i, day in enumerate(valid_precip_days):
    daily_temp = t2m_np[i]
    daily_precip = precip_reshaped[i]
    top3_precip = np.sort(daily_precip, axis=0)[-3:, :, :]
    sum_daily = np.sum(daily_precip, axis=0)

    for bin_start, bin_end in zip(temp_bins[:-1], temp_bins[1:]):
        mask = (daily_temp >= bin_start) & (daily_temp < bin_end)
        if not mask.any():
            continue

        for ttype in ["hourly_top3", "daily_sum"]:
            df_subset = df_results[
                (df_results["temp_bin_start"] == bin_start) &
                (df_results["temp_bin_end"] == bin_end) &
                (df_results["type"] == ttype)
            ]

            for _, row in df_subset.iterrows():
                perc = row["percentile"]
                threshold = row["value"]

                if ttype == "hourly_top3":
                    values = top3_precip
                    mask_3d = np.broadcast_to(mask, values.shape)
                    extreme_vals = values[mask_3d & (values >= threshold)]

                else:  # daily_sum
                    values = sum_daily
                    extreme_vals = values[mask & (values >= threshold)]

                for val in extreme_vals.flatten():
                    extreme_events["date"].append(day.strftime("%Y-%m-%d"))
                    extreme_events["temp_bin_start"].append(bin_start)
                    extreme_events["temp_bin_end"].append(bin_end)
                    extreme_events["type"].append(ttype)
                    extreme_events["percentile"].append(perc)
                    extreme_events["precip_value"].append(val)

df_extreme = pd.DataFrame(extreme_events)
df_extreme.to_csv("miso_tcwq/temp_ci.csv", index=False)
import xarray as xr
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

precip_ds = xr.open_dataset("cmorph_cropped.nc")     # hourly precipitation
cape_ds   = xr.open_dataset("cape_cropped.nc")       # daily CAPE (J/kg)
t2m_ds    = xr.open_dataset("daily_mean_t2m.nc")     # daily mean temperature (°C)

cape_ds = cape_ds.rename({"lat": "latitude", "lon": "longitude"})
# t2m_ds  = t2m_ds.rename({"lat": "latitude", "lon": "longitude"})

precip_ds = precip_ds.sel(latitude=slice(26, 19), longitude=slice(76, 86))
cape_ds = cape_ds.sel(latitude=slice(26, 19), longitude=slice(76, 86))
t2m_ds = t2m_ds.sel(latitude=slice(26, 19), longitude=slice(76, 86))

precip = precip_ds["cmorph"]           # (time, lat, lon)
cape   = cape_ds["tcwv"]               # (time, lat, lon)
t2m    = t2m_ds["daily_mean_t2m"]      # (time, lat, lon)

precip = precip.sel(time=precip['time'].dt.month.isin([ 6, 7, 8, 9]))
cape   = cape.sel(time=cape['time'].dt.month.isin([ 6, 7, 8, 9]))
t2m    = t2m.sel(time=t2m['time'].dt.month.isin([6, 7, 8, 9]))

precip_time = pd.to_datetime(precip['time'].values)
cape_time   = pd.to_datetime(cape['time'].values)
t2m_time    = pd.to_datetime(t2m['time'].values)

precip_day = pd.Series(precip_time).dt.floor("D")
cape_day   = pd.Series(cape_time).dt.floor("D")
t2m_day    = pd.Series(t2m_time).dt.floor("D")

bin_hourly_joint = defaultdict(list)

n_days, _, lat, lon = precip_reshaped.shape
for i in range(n_days):
    daily_cape   = cape_np[i]          # (lat, lon)
    daily_temp   = t2m_np[i]           # (lat, lon)
    daily_precip = precip_reshaped[i]  # (24, lat, lon)

    top3_vals = np.sort(daily_precip, axis=0)[-3:, :, :]  # shape (3, lat, lon)
    top3_mean = np.nanmean(top3_vals, axis=0)             # or you can keep all top3 flattened

    for c_start, c_end in zip(cape_bins[:-1], cape_bins[1:]):
        for t_start, t_end in zip(temp_bins[:-1], temp_bins[1:]):
            bin_label = f"C{int(c_start)}_{int(c_end)}__T{int(t_start)}_{int(t_end)}"
            mask = ((daily_cape >= c_start) & (daily_cape < c_end) &
                    (daily_temp >= t_start) & (daily_temp < t_end))

            if np.any(mask):
                vals = top3_vals[:,mask]
                vals = vals[vals > 0.1]
                if vals.size > 0:
                    bin_hourly_joint[bin_label].extend(vals.flatten())


hourly_results = {
    'cape_start': [], 'cape_end': [],
    'temp_start': [], 'temp_end': [],
    'percentile': [], 'value': [], 'std': []
}

for bin_label, vals in bin_hourly_joint.items():
    parts = bin_label.replace("C", "").replace("T", "").split("__")
    cape_range = [float(x) for x in parts[0].split("_") if x]
    temp_range = [float(x) for x in parts[1].split("_") if x]
    c1, c2 = cape_range
    t1, t2 = temp_range

    vals = np.array(vals)
    for p in percentiles:
        if len(vals) > 0:
            hourly_results['cape_start'].append(c1)
            hourly_results['cape_end'].append(c2)
            hourly_results['temp_start'].append(t1)
            hourly_results['temp_end'].append(t2)
            hourly_results['percentile'].append(p)
            hourly_results['value'].append(np.percentile(vals, p))
            hourly_results['std'].append(np.std(vals))

df_hourly = pd.DataFrame(hourly_results)
df_hourly["cape_center"] = (df_hourly["cape_start"] + df_hourly["cape_end"]) / 2
df_hourly["temp_center"] = (df_hourly["temp_start"] + df_hourly["temp_end"]) / 2
import xarray as xr
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

precip_ds = xr.open_dataset("cmorph_cropped.nc")     # hourly precipitation
cape_ds   = xr.open_dataset("cape_cropped.nc")       # daily CAPE (J/kg)
t2m_ds    = xr.open_dataset("daily_mean_t2m.nc")     # daily mean temperature (°C)

cape_ds = cape_ds.rename({"lat": "latitude", "lon": "longitude"})
# t2m_ds  = t2m_ds.rename({"lat": "latitude", "lon": "longitude"})

precip_ds = precip_ds.sel(latitude=slice(26, 19), longitude=slice(76, 86))
cape_ds = cape_ds.sel(latitude=slice(26, 19), longitude=slice(76, 86))
t2m_ds = t2m_ds.sel(latitude=slice(26, 19), longitude=slice(76, 86))

precip = precip_ds["cmorph"]           # (time, lat, lon)
cape   = cape_ds["tcwv"]               # (time, lat, lon)
t2m    = t2m_ds["daily_mean_t2m"]      # (time, lat, lon)

precip = precip.sel(time=precip['time'].dt.month.isin([ 6, 7, 8, 9]))
cape   = cape.sel(time=cape['time'].dt.month.isin([ 6, 7, 8, 9]))
t2m    = t2m.sel(time=t2m['time'].dt.month.isin([6, 7, 8, 9]))

precip_time = pd.to_datetime(precip['time'].values)
cape_time   = pd.to_datetime(cape['time'].values)
t2m_time    = pd.to_datetime(t2m['time'].values)

precip_day = pd.Series(precip_time).dt.floor("D")
cape_day   = pd.Series(cape_time).dt.floor("D")
t2m_day    = pd.Series(t2m_time).dt.floor("D")

bin_hourly_joint = defaultdict(list)

n_days, _, lat, lon = precip_reshaped.shape
for i in range(n_days):
    daily_cape   = cape_np[i]          # (lat, lon)
    daily_temp   = t2m_np[i]           # (lat, lon)
    daily_precip = precip_reshaped[i]  # (24, lat, lon)

    top3_vals = np.sort(daily_precip, axis=0)[-3:, :, :]  # shape (3, lat, lon)
    top3_mean = np.nanmean(top3_vals, axis=0)             # or you can keep all top3 flattened

    for c_start, c_end in zip(cape_bins[:-1], cape_bins[1:]):
        for t_start, t_end in zip(temp_bins[:-1], temp_bins[1:]):
            bin_label = f"C{int(c_start)}_{int(c_end)}__T{int(t_start)}_{int(t_end)}"
            mask = ((daily_cape >= c_start) & (daily_cape < c_end) &
                    (daily_temp >= t_start) & (daily_temp < t_end))

            if np.any(mask):
                vals = top3_vals[:,mask]
                vals = vals[vals > 0.1]
                if vals.size > 0:
                    bin_hourly_joint[bin_label].extend(vals.flatten())


hourly_results = {
    'cape_start': [], 'cape_end': [],
    'temp_start': [], 'temp_end': [],
    'percentile': [], 'value': [], 'std': []
}

for bin_label, vals in bin_hourly_joint.items():
    parts = bin_label.replace("C", "").replace("T", "").split("__")
    cape_range = [float(x) for x in parts[0].split("_") if x]
    temp_range = [float(x) for x in parts[1].split("_") if x]
    c1, c2 = cape_range
    t1, t2 = temp_range

    vals = np.array(vals)
    for p in percentiles:
        if len(vals) > 0:
            hourly_results['cape_start'].append(c1)
            hourly_results['cape_end'].append(c2)
            hourly_results['temp_start'].append(t1)
            hourly_results['temp_end'].append(t2)
            hourly_results['percentile'].append(p)
            hourly_results['value'].append(np.percentile(vals, p))
            hourly_results['std'].append(np.std(vals))

df_hourly = pd.DataFrame(hourly_results)
df_hourly["cape_center"] = (df_hourly["cape_start"] + df_hourly["cape_end"]) / 2
df_hourly["temp_center"] = (df_hourly["temp_start"] + df_hourly["temp_end"]) / 2


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import LinearSegmentedColormap

print("🔹 Loading data...")

df_extreme = pd.read_csv("extreme_hourly_precip_dates_by_cape_temp_bins_ci.csv")
df_miso = pd.read_csv("miso_phase_dates_corrected.csv")
phase_map = {
    1: 4, 2: 3, 3: 2, 4: 1,
    5: 8, 6: 7, 7: 6, 8: 5
}

df_miso["phase"] = df_miso["phase"].map(phase_map)

df_extreme["date"] = pd.to_datetime(df_extreme["date"])
df_miso["date"] = pd.to_datetime(df_miso["date"])  
print(f"✅ Extreme events loaded: {df_extreme.shape[0]} rows")
print(f"✅ MISO data loaded: {df_miso.shape[0]} rows")

df_extreme_filtered = df_extreme[
    (df_extreme["type"].str.contains("hourly", case=False, na=False)) &
    (df_extreme["percentile"] == 99.9)
].copy()


df_merged = pd.merge(df_extreme_filtered, df_miso, on="date", how="inner")


print("📊 Aggregating data...")

group_columns = ["phase", "cape_start", "temp_start"]
df_counts = (
    df_merged
    .groupby(group_columns)
    .size()
    .reset_index(name="event_count")
)



threshold = 4
df_counts = df_counts[df_counts["event_count"] >= threshold].copy()


colors = [
    (1.0, 1.0, 1.0),   # white
    (0.6, 0.9, 1.0),   # light blue
    (0.0, 0.4, 1.0),   # medium blue
    (0.0, 0.8, 0.0),   # green
    (1.0, 1.0, 0.0),   # yellow
    (1.0, 0.6, 0.0),   # orange
    (1.0, 0.0, 0.0),   # red
    (0.6, 0.0, 0.0)    # dark red
]

prcp_3 = LinearSegmentedColormap.from_list("radar_smooth", colors, N=256)



fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection="3d")

phase_spacing = 4.0   # spacing between phases
phase_offset = 2

x = df_counts["phase"].astype(float) * phase_spacing + phase_offset
y = df_counts["temp_start"].astype(float)
z = df_counts["cape_start"].astype(float)
c = df_counts["event_count"].astype(float)

# Fixed colorbar limits (50–300)
sc = ax.scatter(
    x, y, z,
    c=c,
    cmap=prcp_3,
    s=80 + (c - c.min()) * 0.25,
    alpha=0.9,
    edgecolors='k',
    linewidth=0.2,
    vmin=4,
    vmax=20
)


ax.set_xlabel("MISO Phase", fontsize=18, fontweight="bold", labelpad=10)
ax.set_ylabel("Temp Bin (°C)", fontsize=18, fontweight="bold", labelpad=10)
ax.set_zlabel("TCWV (kg/m²)", fontsize=18, fontweight="bold", labelpad=10)

ax.set_ylim(10, 35)
ax.set_zlim(40, 80)

phases = sorted(df_counts["phase"].unique())
ax.set_xticks([p * phase_spacing + phase_offset for p in phases])
ax.set_xticklabels(phases, fontsize=16, fontweight="bold")

for axis in ['x', 'y', 'z']:
    ax.tick_params(axis=axis, labelsize=14, width=2, direction='inout', length=6)
    for label in getattr(ax, f'get_{axis}ticklabels')():
        label.set_fontweight('bold')

# Expand x-limits slightly for breathing room
ax.set_xlim(x.min() - 2, x.max() + 2)


cbar_ax = fig.add_axes([.85, 0.25, 0.02, 0.5])
cbar = fig.colorbar(sc, cax=cbar_ax, orientation="vertical")
cbar.set_label("Counts", fontsize=18, fontweight="bold", labelpad=10)
cbar.ax.tick_params(labelsize=14, width=2, labelcolor="black")
for label in cbar.ax.get_yticklabels():
    label.set_fontweight("bold")

plt.subplots_adjust(left=0.07, right=0.9, top=0.95, bottom=0.1)

ax.view_init(elev=8, azim=65)
plt.savefig("3D_extreme_precipitation_view_ci_99.9.png", dpi=800, bbox_inches="tight")
plt.savefig("3D_extreme_precipitation_view_ci_99.9.pdf", dpi=800, bbox_inches="tight")

plt.show()


