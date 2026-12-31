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

# Cakupan luas (30° LU – 23° LS, 77° BT – 159° BT)
LAT_NORTH, LAT_SOUTH = 30.0, -23.0
LON_WEST, LON_EAST = 77.0, 159.0

# Daftar 3 model yang diproses (tanpa MSLP, hanya tp)
MODELS = {
    "aifs_single": {
        "label": "AIFS Single (0.25°)",
        "source": "azure",
        "model": "aifs-single",
        "type": "fc",
        "max_step": 360,
        "upscale": 4,   # 0.25° -> 0.0625° (halus)
    },
    "aifs_ens_cf": {
        "label": "AIFS ENS Control / cf (0.25°)",
        "source": "azure",
        "model": "aifs-ens",
        "type": "cf",
        "max_step": 360,
        "upscale": 4,   # 0.25° -> 0.0625° (halus)
    },
    "ifs_hres": {
        "label": "IFS HRES (0.1°)",
        "source": "azure",
        "model": "ifs",
        "type": "fc",
        "max_step": 240, # IFS HRES Open Data sampai 240 jam (10 hari)
        "upscale": 2,   # 0.1° -> 0.05° (sudah sangat rapat)
    },
}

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
    """Simpan array 2D resolusi asli sebagai GeoTIFF EPSG:4326 untuk hover mm."""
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


def save_smooth_png(data, lats, filepath, bounds, hex_colors, upscale=4):
    """Pre-render PNG transparan yang sudah dihaluskan agar browser 0% beban CPU."""
    if lats[0] < lats[-1]:
        data = np.flipud(data)

    smooth = zoom(np.clip(data.astype("float32"), 0, None), upscale, order=1)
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


def load_existing_meta():
    if os.path.exists(META_PATH):
        try:
            with open(META_PATH, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {"models": {}}


def cleanup_temp(files):
    for f in files:
        if os.path.exists(f):
            os.remove(f)
    for idx_file in glob.glob("*.idx"):
        os.remove(idx_file)


def process_model(key, cfg, existing_models):
    grib_file = f"{key}_tp.grib2"
    check_file = f"{key}_check.grib2"
    model_dir = os.path.join(OUTPUT_DIR, key)
    os.makedirs(model_dir, exist_ok=True)

    client = Client(source=cfg["source"], model=cfg["model"])
    steps = list(range(0, cfg["max_step"] + 1, 6))

    print(f"\n=== [{cfg['label']}] Mengecek run terbaru... ===")
    client.retrieve(type=cfg["type"], step=[0], param="tp", target=check_file)
    ds_check = xr.open_dataset(check_file, engine="cfgrib")
    run_dt_utc = datetime.fromtimestamp(
        np.datetime64(ds_check["tp"].time.values, "s").astype(int), tz=timezone.utc
    )
    ds_check.close()
    latest_run_utc = run_dt_utc.strftime("%Y-%m-%d %H:%M UTC")

    old_info = existing_models.get(key)
    if old_info and old_info.get("run_utc") == latest_run_utc and old_info.get("rain_6h"):
        max_old = max(item["step"] for item in old_info["rain_6h"])
        if max_old >= cfg["max_step"]:
            print(f"SKIP [{cfg['label']}]: Run {latest_run_utc} sudah lengkap (+{max_old}j).")
            cleanup_temp([check_file])
            return old_info

    print(f"Mengunduh [{cfg['label']}] {latest_run_utc} (0–{cfg['max_step']}j)...")
    client.retrieve(type=cfg["type"], step=steps, param="tp", target=grib_file)

    for old_file in glob.glob(os.path.join(model_dir, "*.tif")) + glob.glob(os.path.join(model_dir, "*.png")):
        os.remove(old_file)

    ds = xr.open_dataset(grib_file, engine="cfgrib")
    tp = ds["tp"]

    if tp.longitude.max() > 180:
        tp = tp.assign_coords(longitude=(((tp.longitude + 180) % 360) - 180)).sortby("longitude")

    if tp.latitude[0] > tp.latitude[-1]:
        tp = tp.sel(latitude=slice(LAT_NORTH, LAT_SOUTH), longitude=slice(LON_WEST, LON_EAST))
    else:
        tp = tp.sel(latitude=slice(LAT_SOUTH, LAT_NORTH), longitude=slice(LON_WEST, LON_EAST))

    # IFS Open Data memakai satuan meter (m), AIFS memakai kg/m^2 (mm).
    # Jika modelnya IFS atau satuannya 'm', kalikan 1000 agar menjadi mm.
    unit = str(tp.attrs.get("units", "")).lower()
    scale = 1000.0 if (cfg["model"] == "ifs" or unit == "m") else 1.0
    if scale != 1.0:
        print(f"Konversi satuan [{cfg['label']}]: '{unit}' -> mm (x{scale})")

    lons = tp.longitude.values
    lats = tp.latitude.values
    steps_hr = (tp.step.values / np.timedelta64(1, "h")).astype(int)
    tp_by_step = {int(s): tp.isel(step=i).values * scale for i, s in enumerate(steps_hr)}

    bounds_leaflet = [
        [float(lats.min()), float(lons.min())],
        [float(lats.max()), float(lons.max())],
    ]

    model_meta = {
        "label": cfg["label"],
        "run_utc": latest_run_utc,
        "bounds": bounds_leaflet,
        "rain_6h": [],
        "rain_24h": [],
    }

    # 1. Curah hujan 6 jaman (format label UTC)
    for s in sorted(tp_by_step.keys()):
        if s == 0 or (s - 6) not in tp_by_step:
            continue
        rain_6h = np.clip(tp_by_step[s] - tp_by_step[s - 6], 0, None)
        start_utc = run_dt_utc + timedelta(hours=s - 6)
        end_utc = run_dt_utc + timedelta(hours=s)
        tif_name = f"6h_{s:03d}.tif"
        png_name = f"6h_{s:03d}.png"

        save_geotiff(rain_6h, lons, lats, os.path.join(model_dir, tif_name))
        save_smooth_png(rain_6h, lats, os.path.join(model_dir, png_name), BOUNDS_6H, COLORS_6H, cfg["upscale"])

        model_meta["rain_6h"].append({
            "step": s,
            "file": f"data/{key}/{tif_name}",
            "img": f"data/{key}/{png_name}",
            "label": f"{start_utc.strftime('%d %b %H:%M')} - {end_utc.strftime('%H:%M UTC')} (+{s}j)",
        })

    # 2. Curah hujan harian SELALU dari 00 UTC sampai 00 UTC berikutnya
    sorted_steps = sorted(tp_by_step.keys())
    for s in sorted_steps:
        end_utc = run_dt_utc + timedelta(hours=s)
        # Hanya ambil titik waktu yang tepat jatuh di jam 00:00 UTC
        if end_utc.hour != 0 or (s - 24) not in tp_by_step:
            continue
        rain_24h = np.clip(tp_by_step[s] - tp_by_step[s - 24], 0, None)
        start_utc = run_dt_utc + timedelta(hours=s - 24)
        tif_name = f"24h_{s:03d}.tif"
        png_name = f"24h_{s:03d}.png"

        save_geotiff(rain_24h, lons, lats, os.path.join(model_dir, tif_name))
        save_smooth_png(rain_24h, lats, os.path.join(model_dir, png_name), BOUNDS_24H, COLORS_24H, cfg["upscale"])

        model_meta["rain_24h"].append({
            "step": s,
            "file": f"data/{key}/{tif_name}",
            "img": f"data/{key}/{png_name}",
            "label": f"{start_utc.strftime('%d %b 00:00')} - {end_utc.strftime('%d %b 00:00 UTC')}",
        })

    ds.close()
    cleanup_temp([grib_file, check_file])
    print(f"Selesai [{cfg['label']}]!")
    return model_meta


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    existing = load_existing_meta()
    existing_models = existing.get("models", {})

    new_meta = {
        "v": int(datetime.now(timezone.utc).timestamp()),
        "models": {},
    }

    for key, cfg in MODELS.items():
        try:
            new_meta["models"][key] = process_model(key, cfg, existing_models)
        except Exception as e:
            print(f"ERROR [{cfg['label']}]: {e}")
            if key in existing_models:
                new_meta["models"][key] = existing_models[key]

    with open(META_PATH, "w") as f:
        json.dump(new_meta, f, indent=2)

    print(f"\nSemua model selesai diproses -> {META_PATH}")


if __name__ == "__main__":
    main()
