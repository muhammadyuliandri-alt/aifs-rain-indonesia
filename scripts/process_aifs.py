import os
import json
import glob
from datetime import datetime, timedelta, timezone
import numpy as np
import xarray as xr
import rasterio
from rasterio.transform import from_bounds
from ecmwf.opendata import Client

# ---------------------------------------------------------
# KONFIGURASI
# ---------------------------------------------------------
OUTPUT_DIR = "docs/data"
GRIB_FILE = "aifs_tp.grib2"

# Batas wilayah Indonesia (Lat: 6°N s/d 11°S, Lon: 95°E s/d 141°E)
LAT_NORTH, LAT_SOUTH = 6.0, -11.0
LON_WEST, LON_EAST = 95.0, 141.0

# Rentang forecast: 0 s/d 120 jam (5 hari, kelipatan 6 jam).
# Bisa dinaikkan hingga 360 untuk 15 hari penuh.
MAX_STEP = 360
STEPS = list(range(0, MAX_STEP + 1, 6))

WIB = timezone(timedelta(hours=7))


def save_geotiff(data, lons, lats, filepath):
    """Simpan array 2D sebagai GeoTIFF EPSG:4326 (baris pertama = Utara)."""
    if lats[0] < lats[-1]:
        data = np.flipud(data)

    data = data.astype("float32")
    height, width = data.shape

    transform = from_bounds(
        float(lons.min()),
        float(lats.min()),
        float(lons.max()),
        float(lats.max()),
        width,
        height,
    )

    with rasterio.open(
        filepath,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
        compress="deflate",
        nodata=-9999.0,
    ) as dst:
        dst.write(data, 1)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Hapus file .tif lama agar repository tidak membengkak
    for old_file in glob.glob(os.path.join(OUTPUT_DIR, "*.tif")):
        os.remove(old_file)

    print("1. Mengunduh data ECMWF AIFS (aifs-single, param=tp)...")
    client = Client(source="azure", model="aifs-single")
    client.retrieve(
        type="fc",
        step=STEPS,
        param="tp",
        target=GRIB_FILE,
    )

    print("2. Membaca dan memotong wilayah Indonesia...")
    ds = xr.open_dataset(GRIB_FILE, engine="cfgrib")
    tp = ds["tp"]

    # Normalisasi longitude jika formatnya 0..360
    if tp.longitude.max() > 180:
        tp = tp.assign_coords(longitude=(((tp.longitude + 180) % 360) - 180)).sortby("longitude")

    # Slicing wilayah Indonesia
    if tp.latitude[0] > tp.latitude[-1]:
        tp = tp.sel(latitude=slice(LAT_NORTH, LAT_SOUTH), longitude=slice(LON_WEST, LON_EAST))
    else:
        tp = tp.sel(latitude=slice(LAT_SOUTH, LAT_NORTH), longitude=slice(LON_WEST, LON_EAST))

    # Waktu inisialisasi model (UTC & WIB)
    run_time_np = tp.time.values
    run_dt_utc = datetime.fromtimestamp(
        np.datetime64(run_time_np, "s").astype(int), tz=timezone.utc
    )
    run_dt_wib = run_dt_utc.astimezone(WIB)

    lons = tp.longitude.values
    lats = tp.latitude.values
    steps_hr = (tp.step.values / np.timedelta64(1, "h")).astype(int)
    tp_by_step = {int(s): tp.isel(step=i).values for i, s in enumerate(steps_hr)}

    metadata = {
        "model": "ECMWF AIFS (aifs-single)",
        "run_utc": run_dt_utc.strftime("%Y-%m-%d %H:%M UTC"),
        "run_wib": run_dt_wib.strftime("%d %b %Y %H:%M WIB"),
        "rain_6h": [],
        "rain_24h": [],
    }

    print("3. Menyimpan GeoTIFF curah hujan 6 jaman...")
    for s in sorted(tp_by_step.keys()):
        if s == 0 or (s - 6) not in tp_by_step:
            continue
        rain_6h = np.clip(tp_by_step[s] - tp_by_step[s - 6], 0, None)
        start_wib = (run_dt_utc + timedelta(hours=s - 6)).astimezone(WIB)
        end_wib = (run_dt_utc + timedelta(hours=s)).astimezone(WIB)
        filename = f"6h_{s:03d}.tif"

        save_geotiff(rain_6h, lons, lats, os.path.join(OUTPUT_DIR, filename))
        metadata["rain_6h"].append({
            "step": s,
            "file": f"data/{filename}",
            "label": f"{start_wib.strftime('%d %b %H:%M')} - {end_wib.strftime('%H:%M WIB')} (+{s}j)",
        })

    print("4. Menyimpan GeoTIFF curah hujan harian (24 jaman)...")
    for s in sorted(tp_by_step.keys()):
        if s < 24 or s % 24 != 0 or (s - 24) not in tp_by_step:
            continue
        rain_24h = np.clip(tp_by_step[s] - tp_by_step[s - 24], 0, None)
        start_wib = (run_dt_utc + timedelta(hours=s - 24)).astimezone(WIB)
        end_wib = (run_dt_utc + timedelta(hours=s)).astimezone(WIB)
        filename = f"24h_{s:03d}.tif"

        save_geotiff(rain_24h, lons, lats, os.path.join(OUTPUT_DIR, filename))
        metadata["rain_24h"].append({
            "step": s,
            "file": f"data/{filename}",
            "label": f"Hari ke-{s // 24}: {start_wib.strftime('%d %b %H:%M')} - {end_wib.strftime('%d %b %H:%M WIB')}",
        })

    with open(os.path.join(OUTPUT_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    # Bersihkan file GRIB2 & index sementara
    if os.path.exists(GRIB_FILE):
        os.remove(GRIB_FILE)
    for idx_file in glob.glob("*.idx"):
        os.remove(idx_file)

    print("Selesai! Semua GeoTIFF & metadata.json tersimpan di docs/data/")


if __name__ == "__main__":
    main()
