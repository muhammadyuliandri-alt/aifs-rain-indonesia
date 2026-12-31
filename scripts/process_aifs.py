import os
import json
import glob
from datetime import datetime, timedelta, timezone
import numpy as np
import xarray as xr
import rasterio
from rasterio.transform import from_bounds
from scipy.ndimage import zoom
from PIL import Image
from ecmwf.opendata import Client

# ---------------------------------------------------------
# KONFIGURASI
# ---------------------------------------------------------
OUTPUT_DIR = "docs/data"
META_PATH = os.path.join(OUTPUT_DIR, "metadata.json")
GRIB_FILE = "aifs_tp.grib2"
CHECK_FILE = "aifs_check.grib2"

# Cakupan luas (30° LU – 23° LS, 77° BT – 159° BT)
LAT_NORTH, LAT_SOUTH = 30.0, -23.0
LON_WEST, LON_EAST = 77.0, 159.0

# Rentang forecast maksimal ECMWF AIFS (360 jam = 15 hari)
MAX_STEP = 360
STEPS = list(range(0, MAX_STEP + 1, 6))

# Faktor kehalusan gambar PNG (4x lebih halus seperti kontur)
UPSCALE_FACTOR = 4

WIB = timezone(timedelta(hours=7))

# Skala 6 jaman (AIFS ENS Control)
BOUNDS_6H = [0.5, 2, 4, 10, 25, 50, 100, 250]
COLORS_6H = ["#00ffff", "#0080ff", "#0000ff", "#c800ff", "#ff00ff", "#ff8000", "#ff0000"]

# Skala harian (00 UTC - 00 UTC)
BOUNDS_24H = [0.5, 1, 5, 10, 15, 20, 40, 50, 65, 80, 100, 150]
COLORS_24H = [
    "#e6e6e6", "#bcf5bc", "#7ef27e", "#55ea00",
    "#aef000", "#f5f000", "#e8c600", "#ea9c00",
    "#f07300", "#f04a00", "#f01d1d", "#ee20c0"
]


def hex_to_rgb(hex_color):
    h = hex_color.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def save_geotiff(data, lons, lats, filepath):
    """Simpan array 2D resolusi asli 0.25° sebagai GeoTIFF EPSG:4326 untuk hover mm."""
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


def save_smooth_png(data, lats, filepath, bounds, hex_colors):
    """Pre-render PNG transparan yang sudah dihaluskan (bilinear 4x) agar browser 0% beban CPU."""
    if lats[0] < lats[-1]:
        data = np.flipud(data)

    # Interpolasi bilinear 4x (order=1 cepat & bebas overshoot negatif)
    smooth = zoom(np.clip(data.astype("float32"), 0, None), UPSCALE_FACTOR, order=1)
    h, w = smooth.shape

    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgb_colors = [hex_to_rgb(c) for c in hex_colors]

    for i, threshold in enumerate(bounds):
        if i >= len(rgb_colors):
            break
        mask = smooth >= threshold
        rgba[mask, 0] = rgb_colors[i][0]
        rgba[mask, 1] = rgb_colors[i][1]
        rgba[mask, 2] = rgb_colors[i][2]
        rgba[mask, 3] = 255

    img = Image.fromarray(rgba, mode="RGBA")
    img.save(filepath, format="PNG", optimize=True)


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
        print(f"SKIP: Data run {latest_run_utc} sudah lengkap sampai +{existing_steps}j.")
        cleanup_temp()
        return

    print(f"Run baru/belum lengkap: {latest_run_utc} (sebelumnya: {existing_run_utc}, +{existing_steps}j)")

    print("2. Mengunduh seluruh data ECMWF AIFS (aifs-single, param=tp)...")
    client.retrieve(
        type="fc",
        step=STEPS,
        param="tp",
        target=GRIB_FILE,
    )

    # Hapus file .tif dan .png lama
    for old_file in glob.glob(os.path.join(OUTPUT_DIR, "*.tif")) + glob.glob(os.path.join(OUTPUT_DIR, "*.png")):
        os.remove(old_file)

    print("3. Membaca dan memotong wilayah...")
    ds = xr.open_dataset(GRIB_FILE, engine="cfgrib")
    tp = ds["tp"]

    if tp.longitude.max() > 180:
        tp = tp.assign_coords(longitude=(((tp.longitude + 180) % 360) - 180)).sortby("longitude")

    if tp.latitude[0] > tp.latitude[-1]:
        tp = tp.sel(latitude=slice(LAT_NORTH, LAT_SOUTH), longitude=slice(LON_WEST, LON_EAST))
    else:
        tp = tp.sel(latitude=slice(LAT_SOUTH, LAT_NORTH), longitude=slice(LON_WEST, LON_EAST))

    run_dt_wib = run_dt_utc.astimezone(WIB)
    lons = tp.longitude.values
    lats = tp.latitude.values
    steps_hr = (tp.step.values / np.timedelta64(1, "h")).astype(int)
    tp_by_step = {int(s): tp.isel(step=i).values for i, s in enumerate(steps_hr)}

    bounds_leaflet = [
        [float(lats.min()), float(lons.min())],
        [float(lats.max()), float(lons.max())],
    ]

    metadata = {
        "model": "ECMWF AIFS (aifs-single)",
        "run_utc": latest_run_utc,
        "run_wib": run_dt_wib.strftime("%d %b %Y %H:%M WIB"),
        "v": int(datetime.now(timezone.utc).timestamp()),
        "bounds": bounds_leaflet,
        "rain_6h": [],
        "rain_24h": [],
    }

    print("4. Menyimpan PNG & GeoTIFF curah hujan 6 jaman...")
    for s in sorted(tp_by_step.keys()):
        if s == 0 or (s - 6) not in tp_by_step:
            continue
        rain_6h = np.clip(tp_by_step[s] - tp_by_step[s - 6], 0, None)
        start_wib = (run_dt_utc + timedelta(hours=s - 6)).astimezone(WIB)
        end_wib = (run_dt_utc + timedelta(hours=s)).astimezone(WIB)
        tif_name = f"6h_{s:03d}.tif"
        png_name = f"6h_{s:03d}.png"

        save_geotiff(rain_6h, lons, lats, os.path.join(OUTPUT_DIR, tif_name))
        save_smooth_png(rain_6h, lats, os.path.join(OUTPUT_DIR, png_name), BOUNDS_6H, COLORS_6H)

        metadata["rain_6h"].append({
            "step": s,
            "file": f"data/{tif_name}",
            "img": f"data/{png_name}",
            "label": f"{start_wib.strftime('%d %b %H:%M')} - {end_wib.strftime('%H:%M WIB')} (+{s}j)",
        })

    print("5. Menyimpan PNG & GeoTIFF curah hujan harian (00–00 UTC)...")
    for s in sorted(tp_by_step.keys()):
        if s < 24 or s % 24 != 0 or (s - 24) not in tp_by_step:
            continue
        rain_24h = np.clip(tp_by_step[s] - tp_by_step[s - 24], 0, None)
        start_wib = (run_dt_utc + timedelta(hours=s - 24)).astimezone(WIB)
        end_wib = (run_dt_utc + timedelta(hours=s)).astimezone(WIB)
        tif_name = f"24h_{s:03d}.tif"
        png_name = f"24h_{s:03d}.png"

        save_geotiff(rain_24h, lons, lats, os.path.join(OUTPUT_DIR, tif_name))
        save_smooth_png(rain_24h, lats, os.path.join(OUTPUT_DIR, png_name), BOUNDS_24H, COLORS_24H)

        metadata["rain_24h"].append({
            "step": s,
            "file": f"data/{tif_name}",
            "img": f"data/{png_name}",
            "label": f"Hari ke-{s // 24}: {start_wib.strftime('%d %b %H:%M')} - {end_wib.strftime('%d %b %H:%M WIB')}",
        })

    with open(META_PATH, "w") as f:
        json.dump(metadata, f, indent=2)

    cleanup_temp()
    print(f"Selesai! Run {latest_run_utc} tersimpan di {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
