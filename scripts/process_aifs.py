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
META_PATH = os.path.join(OUTPUT_DIR, "metadata.json")
GRIB_FILE = "aifs_tp.grib2"
CHECK_FILE = "aifs_check.grib2"

# Batas wilayah Indonesia (Lat: 6°N s/d 11°S, Lon: 95°E s/d 141°E)
LAT_NORTH, LAT_SOUTH = 6.0, -11.0
LON_WEST, LON_EAST = 95.0, 141.0

# Rentang forecast maksimal ECMWF AIFS (360 jam = 15 hari)
MAX_STEP = 360
STEPS = list(range(0, MAX_STEP + 1, 6))


def save_geotiff(data, lons, lats, filepath):
    """Simpan array 2D sebagai GeoTIFF EPSG:4326."""
    if lats[0] < lats[-1]:
        data = np.flipud(data)

    data = np.clip(data, 0, None).astype("float32")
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


def get_existing_meta():
    if not os.path.exists(META_PATH):
        return None, 0
    try:
        with open(META_PATH, "r") as f:
            meta = json.load(f)
            run_utc = meta.get("run_utc")
            max_step = 0
            if meta.get("rain_6h"):
                max_step = max(item["step"] for item in meta["rain_6h"])
            return run_utc, max_step
    except Exception:
        return None, 0


def cleanup_temp():
    for f in [GRIB_FILE, CHECK_FILE]:
        if os.path.exists(f):
            os.remove(f)
    for idx_file in glob.glob("*.idx"):
        os.remove(idx_file)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    client = Client(source="azure", model="aifs-single")

    # 1. Cek run terbaru dulu (hanya download step 0)
    print("1. Mengecek waktu run model terbaru di Azure...")
    client.retrieve(
        type="fc",
        step=[0],
        param="tp",
        target=CHECK_FILE,
    )
    ds_check = xr.open_dataset(CHECK_FILE, engine="cfgrib")
    run_dt_utc = datetime.fromtimestamp(
        np.datetime64(ds_check["tp"].time.values, "s").astype(int), tz=timezone.utc
    )
    ds_check.close()
    latest_run_utc = run_dt_utc.strftime("%Y-%m-%d %H:%M UTC")

    existing_run_utc, existing_steps = get_existing_meta()
    if existing_run_utc == latest_run_utc and existing_steps >= MAX_STEP:
        print(f"SKIP: Data run {latest_run_utc} sudah lengkap sampai +{existing_steps}h.")
        cleanup_temp()
        return

    print(f"Run baru/belum lengkap: {latest_run_utc} (sebelumnya: {existing_run_utc}, +{existing_steps}h)")

    # 2. Download seluruh step
    print("2. Mengunduh seluruh data ECMWF AIFS (aifs-single, param=tp)...")
    client.retrieve(
        type="fc",
        step=STEPS,
        param="tp",
        target=GRIB_FILE,
    )

    for old_file in glob.glob(os.path.join(OUTPUT_DIR, "*.tif")):
        os.remove(old_file)

    print("3. Membaca dan memotong wilayah Indonesia...")
    ds = xr.open_dataset(GRIB_FILE, engine="cfgrib")
    tp = ds["tp"]

    if tp.longitude.max() > 180:
        tp = tp.assign_coords(longitude=(((tp.longitude + 180) % 360) - 180)).sortby("longitude")

    if tp.latitude[0] > tp.latitude[-1]:
        tp = tp.sel(latitude=slice(LAT_NORTH, LAT_SOUTH), longitude=slice(LON_WEST, LON_EAST))
    else:
        tp = tp.sel(latitude=slice(LAT_SOUTH, LAT_NORTH), longitude=slice(LON_WEST, LON_EAST))

    lons = tp.longitude.values
    lats = tp.latitude.values
    steps_hr = (tp.step.values / np.timedelta64(1, "h")).astype(int)
    tp_by_step = {int(s): tp.isel(step=i).values for i, s in enumerate(steps_hr)}

    metadata = {
        "model": "ECMWF AIFS (aifs-single)",
        "run_utc": latest_run_utc,
        "rain_6h": [],
        "rain_24h": [],
    }

    print("4. Menyimpan GeoTIFF curah hujan 6 jaman (UTC)...")
    for s in sorted(tp_by_step.keys()):
        if s == 0 or (s - 6) not in tp_by_step:
            continue
        rain_6h = np.clip(tp_by_step[s] - tp_by_step[s - 6], 0, None)
        start_utc = run_dt_utc + timedelta(hours=s - 6)
        end_utc = run_dt_utc + timedelta(hours=s)
        filename = f"6h_{s:03d}.tif"

        save_geotiff(rain_6h, lons, lats, os.path.join(OUTPUT_DIR, filename))
        metadata["rain_6h"].append({
            "step": s,
            "file": f"data/{filename}",
            "label": f"{start_utc.strftime('%d %b %H:%M')} - {end_utc.strftime('%H:%M UTC')} (+{s}h)",
        })

    print("5. Menyimpan GeoTIFF curah hujan harian 00 UTC - 00 UTC...")
    day_idx = 1
    for s in sorted(tp_by_step.keys()):
        end_utc = run_dt_utc + timedelta(hours=s)
        # Hanya ambil batas yang tepat di 00:00 UTC dan punya pasangan 24 jam sebelumnya
        if end_utc.hour != 0 or (s - 24) not in tp_by_step:
            continue
        rain_24h = np.clip(tp_by_step[s] - tp_by_step[s - 24], 0, None)
        start_utc = run_dt_utc + timedelta(hours=s - 24)
        filename = f"24h_{s:03d}.tif"

        save_geotiff(rain_24h, lons, lats, os.path.join(OUTPUT_DIR, filename))
        metadata["rain_24h"].append({
            "step": s,
            "file": f"data/{filename}",
            "label": f"Day {day_idx}: {start_utc.strftime('%d %b %H:%M')} - {end_utc.strftime('%d %b %H:%M UTC')}",
        })
        day_idx += 1

    with open(META_PATH, "w") as f:
        json.dump(metadata, f, indent=2)

    cleanup_temp()
    print(f"Selesai! Run {latest_run_utc} tersimpan di {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
