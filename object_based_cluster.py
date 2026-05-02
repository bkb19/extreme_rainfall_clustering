#!/usr/bin/env python3
"""
Spatiotemporal Tracking of Extreme Rainfall Systems Using 3D Connectivity

This script identifies and tracks extreme rainfall systems from gridded
precipitation datasets using a fully three-dimensional connected-component
framework (latitude, longitude, and time).

Each detected system represents a coherent spatiotemporal object. The
algorithm computes structural properties (size, intensity) as well as
Lagrangian characteristics (trajectory, direction, speed).

Outputs:
    - Event-level diagnostics
    - Frequency by category and year
    - Intensity summaries
    - Category-wise yearly extreme (p99) intensity

Author: Bijit Kumar Banerjee
Year: 2026
"""

# ---------------------------------------------------------------------
# IMPORTS
# ---------------------------------------------------------------------
import os
import time
import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import label, generate_binary_structure
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

# ---------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------
BINARY_FILE = "extreme_event_mask_1980_2023.nc"
INTENSITY_FILE = "merge_cei_hoursum.nc"

OUTPUT_DIR = "processed_combined_hourly_fast"
os.makedirs(OUTPUT_DIR, exist_ok=True)

YEARS = list(range(1998, 2024))

# Full 3D connectivity (26-neighbour)
CONNECTIVITY_STRUCTURE = generate_binary_structure(3, 2)

CATEGORIES = [
    "isolated", "50km", "100km", "150km",
    "200km", "250km", "300km"
]

# ---------------------------------------------------------------------
# EVENT CLASSIFICATION
# ---------------------------------------------------------------------
def classify_event(footprint_size):
    """
    Classify events based on maximum spatial footprint (in grid cells).
    """
    if footprint_size == 1:
        return "isolated"
    elif 26 <= footprint_size <= 36:
        return "50km"
    elif 105 <= footprint_size <= 141:
        return "100km"
    elif 234 <= footprint_size <= 317:
        return "150km"
    elif 418 <= footprint_size <= 564:
        return "200km"
    elif 652 <= footprint_size <= 882:
        return "250km"
    elif 939 <= footprint_size <= 1271:
        return "300km"
    return None


# ---------------------------------------------------------------------
# GEODESIC UTILITIES
# ---------------------------------------------------------------------
def haversine(lat1, lon1, lat2, lon2):
    """
    Compute great-circle distance (km) between two geographic points.
    """
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = np.sin(dlat / 2.0) ** 2 + \
        np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2

    return 2 * R * np.arcsin(np.sqrt(a))


def bearing(lat1, lon1, lat2, lon2):
    """
    Compute bearing (degrees) from point 1 to point 2.
    """
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])

    dlon = lon2 - lon1

    x = np.sin(dlon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - \
        np.sin(lat1) * np.cos(lat2) * np.cos(dlon)

    return float((np.degrees(np.arctan2(x, y)) + 360) % 360)


# ---------------------------------------------------------------------
# PROCESS SINGLE YEAR
# ---------------------------------------------------------------------
def process_year(year):
    print(f"[INFO] Processing year {year}")

    binary = xr.open_dataset(BINARY_FILE)["cmorph"].sel(
        time=slice(f"{year}-06-01", f"{year}-09-30")
    ).load()

    rain = xr.open_dataset(INTENSITY_FILE)["cmorph"].sel(
        time=slice(f"{year}-06-01", f"{year}-09-30")
    ).load()

    binary_np = binary.values.astype(np.uint8)
    rain_np = rain.values

    labeled, num_features = label(binary_np, structure=CONNECTIVITY_STRUCTURE)

    event_records = []
    category_pixels = {cat: [] for cat in CATEGORIES}

    for event_id in range(1, num_features + 1):

        mask = (labeled == event_id)

        sizes = mask.reshape(mask.shape[0], -1).sum(axis=1)
        if sizes.max() == 0:
            continue

        footprint = int(sizes.max())
        category = classify_event(footprint)
        if category is None:
            continue

        # Collect rainfall pixels
        pixels = rain_np[mask]
        if pixels.size > 0:
            category_pixels[category].extend(pixels.flatten())

        # Time indices
        t_start = int(np.argmax(sizes > 0))
        t_peak = int(np.argmax(sizes))

        time_start = pd.to_datetime(binary.time.values[t_start])
        time_peak = pd.to_datetime(binary.time.values[t_peak])

        # -------------------------------------------------------------
        # Centroid at peak
        # -------------------------------------------------------------
        ys, xs = np.where(mask[t_peak])
        center_lat = float(binary.lat.values[ys].mean()) if ys.size else np.nan
        center_lon = float(binary.lon.values[xs].mean()) if xs.size else np.nan

        # -------------------------------------------------------------
        # Full trajectory (centroid tracking)
        # -------------------------------------------------------------
        track_lats, track_lons, track_times = [], [], []

        for t in range(mask.shape[0]):
            if not mask[t].any():
                continue

            ys_t, xs_t = np.where(mask[t])

            track_lats.append(float(binary.lat.values[ys_t].mean()))
            track_lons.append(float(binary.lon.values[xs_t].mean()))
            track_times.append(pd.to_datetime(binary.time.values[t]))

        track_lats = np.array(track_lats)
        track_lons = np.array(track_lons)

        # Origin
        origin_lat = track_lats[0] if len(track_lats) else np.nan
        origin_lon = track_lons[0] if len(track_lons) else np.nan

        # Distances
        straight_dist = haversine(origin_lat, origin_lon, center_lat, center_lon) \
            if np.isfinite(origin_lat) else np.nan

        track_dist = 0.0
        for i in range(1, len(track_lats)):
            track_dist += haversine(
                track_lats[i - 1], track_lons[i - 1],
                track_lats[i], track_lons[i]
            )

        # Direction
        direction = bearing(origin_lat, origin_lon, center_lat, center_lon) \
            if np.isfinite(origin_lat) else np.nan

        # Speed
        if len(track_times) > 1:
            lifetime = (track_times[-1] - track_times[0]) / pd.Timedelta(hours=1)
            speed = track_dist / lifetime if lifetime > 0 else np.nan
        else:
            speed = np.nan

        # -------------------------------------------------------------
        # Intensity metrics
        # -------------------------------------------------------------
        hourly_max, hourly_mean = [], []

        for t in range(mask.shape[0]):
            if not mask[t].any():
                continue

            vals = rain_np[t][mask[t]]
            if vals.size == 0:
                continue

            hourly_max.append(np.nanmax(vals))
            hourly_mean.append(np.nanmean(vals))

        if not hourly_max:
            continue

        # -------------------------------------------------------------
        # Save record
        # -------------------------------------------------------------
        event_records.append({
            "year": year,
            "date": time_start,
            "max_footprint_time": time_peak,
            "event_id": event_id,
            "category": category,
            "max_2D_footprint_pixels": footprint,

            "system_mean_intensity_mmph": float(np.nanmean(hourly_mean)),
            "system_p95_intensity_mmph": float(np.nanpercentile(hourly_max, 95)),
            "system_max_intensity_mmph": float(np.nanmax(hourly_max)),

            "center_lat": center_lat,
            "center_lon": center_lon,
            "origin_lat": origin_lat,
            "origin_lon": origin_lon,

            "direction_deg": direction,
            "straight_line_distance_km": straight_dist,
            "track_distance_km": track_dist,
            "avg_speed_kmph": speed,

            "track_lats": ",".join(map(str, track_lats)),
            "track_lons": ",".join(map(str, track_lons)),
            "track_times": ",".join([t.isoformat() for t in track_times]),
        })

    return event_records, category_pixels


# ---------------------------------------------------------------------
# MAIN DRIVER
# ---------------------------------------------------------------------
def main():
    ncores = min(26, multiprocessing.cpu_count())
    print(f"[INFO] Using {ncores} cores")

    all_events = []
    all_pixels = {cat: {y: [] for y in YEARS} for cat in CATEGORIES}

    with ProcessPoolExecutor(max_workers=ncores) as executor:
        for (events, pixels), year in zip(executor.map(process_year, YEARS), YEARS):
            all_events.extend(events)
            for cat in CATEGORIES:
                all_pixels[cat][year].extend(pixels[cat])

    df = pd.DataFrame(all_events)
    df.to_csv(os.path.join(OUTPUT_DIR, "event_level_intensity.csv"), index=False)

    if df.empty:
        print("[WARNING] No events detected.")
        return

    # Frequency
    freq = df.groupby(["year", "category"]).size().unstack(fill_value=0)
    freq.to_csv(os.path.join(OUTPUT_DIR, "frequency_per_category.csv"))

    # Mean intensity
    mean_int = df.groupby(["year", "category"])["system_mean_intensity_mmph"] \
                 .mean().unstack()
    mean_int.to_csv(os.path.join(OUTPUT_DIR, "intensity_mean.csv"))

    # Max intensity
    max_int = df.groupby(["year", "category"])["system_max_intensity_mmph"] \
                .mean().unstack()
    max_int.to_csv(os.path.join(OUTPUT_DIR, "intensity_max.csv"))

    # P99 intensity
    records = []
    for y in YEARS:
        row = {"year": y}
        for cat in CATEGORIES:
            vals = np.array(all_pixels[cat][y])
            row[cat] = np.nanpercentile(vals, 99) if vals.size else np.nan
        records.append(row)

    pd.DataFrame(records).to_csv(
        os.path.join(OUTPUT_DIR, "yearly_category_p99_intensity.csv"),
        index=False
    )

    print("[DONE] Processing complete.")


# ---------------------------------------------------------------------
if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"Total runtime: {time.time() - t0:.2f} seconds")
