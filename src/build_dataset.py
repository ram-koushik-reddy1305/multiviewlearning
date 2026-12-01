import os

os.environ["TQDM_DISABLE"] = "1"

import argparse
import json
import re
import shutil
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

import earthaccess
import numpy as np
import rioxarray as rxr
import xarray as xr

OUT_DIR = Path("/home/multiview/emit_methane_mvl")
PATCH_DIR = OUT_DIR / "patches"
STAGE_ROOT = Path("/tmp/emit_stage")
MANIFEST_PATH = OUT_DIR / "manifest.json"
SKIPPED_PATH = OUT_DIR / "skipped_scenes.json"

PATCH_SIZE = 96
MIN_HOME_FREE_GB = 2.5
RGB_NIR_NM = np.array([650.0, 560.0, 470.0, 850.0])
SWIR_NM = np.linspace(2100.0, 2450.0, 24)
ALL_TARGET_NM = np.concatenate([RGB_NIR_NM, SWIR_NM])  # 4 + 24 = 28 channels


def _worker_init():
    earthaccess.login(strategy="environment")


def get_bbox(granule):
    geom = granule["umm"]["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]
    if "GPolygons" in geom:
        pts = geom["GPolygons"][0]["Boundary"]["Points"]
        return (
            min(p["Longitude"] for p in pts),
            min(p["Latitude"] for p in pts),
            max(p["Longitude"] for p in pts),
            max(p["Latitude"] for p in pts),
        )
    br = geom["BoundingRectangles"][0]
    return (
        br["WestBoundingCoordinate"],
        br["SouthBoundingCoordinate"],
        br["EastBoundingCoordinate"],
        br["NorthBoundingCoordinate"],
    )


def get_time_window(granule, pad_minutes=2):
    te = granule["umm"]["TemporalExtent"]
    if "RangeDateTime" in te:
        tr = te["RangeDateTime"]
        t0 = datetime.fromisoformat(tr["BeginningDateTime"].replace("Z", "+00:00"))
        t1 = datetime.fromisoformat(tr["EndingDateTime"].replace("Z", "+00:00"))
    elif "SingleDateTime" in te:
        t0 = datetime.fromisoformat(te["SingleDateTime"].replace("Z", "+00:00"))
        t1 = t0
    else:
        m = re.search(r"_(\d{8}T\d{6})_", granule["meta"]["native-id"])
        t0 = datetime.strptime(m.group(1), "%Y%m%dT%H%M%S")
        t1 = t0
    return (
        (t0 - timedelta(minutes=pad_minutes)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        (t1 + timedelta(minutes=pad_minutes)).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )


def pick_matching_granule(granules, scene_ts):
    if not granules:
        return None
    for g in granules:
        if scene_ts in g["meta"].get("native-id", ""):
            return g
        if any(scene_ts in u for u in g.data_links()):
            return g
    return granules[0]


def filter_urls(granule, substrings):
    urls = []
    for url in granule.data_links():
        fname = url.split("/")[-1]
        if any(s in fname for s in substrings):
            urls.append(url)
    return urls


def safe_download(urls, dest_dir, threads=1):
    """Download with one automatic re-login retry for long multi-day runs."""
    try:
        files = earthaccess.download(urls, str(dest_dir), threads=threads)
        if files:
            return files
    except Exception:
        pass
    earthaccess.login(strategy="environment")
    return earthaccess.download(urls, str(dest_dir), threads=threads)


def build_qa_bitmask_sensor(mask_nc_path):
    """Pack L2A mask flags into uint8 sensor-grid bitmask without erasing radiance.
    Bits: 1=Cloud, 2=Cirrus, 4=Water, 8=Spacecraft, 16=Dilated Cloud.
    """
    try:
        root = xr.open_dataset(mask_nc_path, engine="h5netcdf")
        sbp = xr.open_dataset(mask_nc_path, engine="h5netcdf", group="sensor_band_parameters")
        raw_mask = root["mask"].values
        names = [str(b).lower() for b in sbp["mask_bands"].values]
        qa = np.zeros(raw_mask.shape[:2], dtype=np.uint8)
        for i, n in enumerate(names):
            if "dilated" in n:
                bit = 16
            elif "cloud" in n:
                bit = 1
            elif "cirrus" in n:
                bit = 2
            elif "water" in n:
                bit = 4
            elif "spacecraft" in n:
                bit = 8
            else:
                continue
            qa[raw_mask[:, :, i] == 1] |= bit
        root.close()
        sbp.close()
        return qa
    except Exception:
        return None


def ortho_rad_and_qa(rad_nc_path, target_nm, qa_sensor=None):
    """Orthorectify RGB+NIR (4 ch) + SWIR (24 ch) + optional QA bitmask via EMIT GLT."""
    root = xr.open_dataset(rad_nc_path, engine="h5netcdf")
    loc = xr.open_dataset(rad_nc_path, engine="h5netcdf", group="location")
    sbp = xr.open_dataset(rad_nc_path, engine="h5netcdf", group="sensor_band_parameters")

    wl = sbp["wavelengths"].values.astype(np.float64)
    band_idx = [int(np.argmin(np.abs(wl - t))) for t in target_nm]

    raw = root["radiance"].isel(bands=band_idx).values.astype(np.float32)
    raw[raw == -9999.0] = np.nan

    glt_x = np.nan_to_num(loc["glt_x"].values, nan=0).astype(np.int32)
    glt_y = np.nan_to_num(loc["glt_y"].values, nan=0).astype(np.int32)
    valid = (glt_x > 0) & (glt_y > 0) & (glt_y <= raw.shape[0]) & (glt_x <= raw.shape[1])

    h, w = glt_x.shape
    out = np.full((h, w, len(band_idx)), np.nan, dtype=np.float32)
    out[valid] = raw[glt_y[valid] - 1, glt_x[valid] - 1, :]

    qa_ortho = np.zeros((h, w), dtype=np.uint8)
    if qa_sensor is not None and qa_sensor.shape == raw.shape[:2]:
        qa_ortho[valid] = qa_sensor[glt_y[valid] - 1, glt_x[valid] - 1]

    gt = [float(v) for v in root.attrs["geotransform"]]
    lon = gt[0] + gt[1] * (np.arange(w) + 0.5)
    lat = gt[3] + gt[5] * (np.arange(h) + 0.5)

    da = xr.DataArray(
        np.transpose(out, (2, 0, 1)),
        dims=("band", "y", "x"),
        coords={"band": np.arange(len(band_idx)), "y": lat, "x": lon},
    )
    da = da.rio.set_spatial_dims(x_dim="x", y_dim="y").rio.write_crs("EPSG:4326")
    root.close()
    loc.close()
    sbp.close()
    return da, qa_ortho


def load_physics_stack(enh_files, anchor_da):
    chans = []
    for tag in ("_CH4ENH_", "_CH4ENHD1_", "_CH4ENHD2_"):
        matches = [str(p) for p in enh_files if tag in str(p)]
        if matches:
            da = rxr.open_rasterio(matches[0], masked=True).squeeze("band").rio.reproject_match(anchor_da)
            arr = np.nan_to_num(da.values.astype(np.float32), nan=0.0)
            arr[arr == -9999.0] = 0.0
            arr = np.clip(arr, -10000.0, 50000.0)
        else:
            arr = np.zeros(anchor_da.shape, dtype=np.float32)
        chans.append(arr)
    return np.stack(chans, axis=0)


def crop_patch(arr, cy, cx, size=PATCH_SIZE):
    half = size // 2
    squeeze = arr.ndim == 2
    if squeeze:
        arr = arr[None, ...]
    c, h, w = arr.shape
    out = np.zeros((c, size, size), dtype=arr.dtype)
    y0, y1 = max(0, cy - half), min(h, cy + half)
    x0, x1 = max(0, cx - half), min(w, cx + half)
    oy0, ox0 = y0 - (cy - half), x0 - (cx - half)
    out[:, oy0:oy0 + (y1 - y0), ox0:ox0 + (x1 - x0)] = arr[:, y0:y1, x0:x1]
    return out[0] if squeeze else out


def process_scene_group(task):
    scene_ts, union_bbox, t_win, plume_entries = task
    stage_dir = STAGE_ROOT / scene_ts
    stage_dir.mkdir(parents=True, exist_ok=True)
    saved_records = []

    try:
        rad_res = earthaccess.search_data(short_name="EMITL1BRAD", version="001", bounding_box=union_bbox, temporal=t_win, count=5)
        mask_res = earthaccess.search_data(short_name="EMITL2ARFL", version="001", bounding_box=union_bbox, temporal=t_win, count=5)
        enh_res = earthaccess.search_data(short_name="EMITL2BCH4ENH", version="003", bounding_box=union_bbox, temporal=t_win, count=5)
        if not enh_res:
            enh_res = earthaccess.search_data(short_name="EMITL2BCH4ENH", version="002", bounding_box=union_bbox, temporal=t_win, count=5)

        rad_g = pick_matching_granule(rad_res, scene_ts)
        mask_g = pick_matching_granule(mask_res, scene_ts)
        enh_g = pick_matching_granule(enh_res, scene_ts)

        if not (rad_g and mask_g and enh_g):
            return scene_ts, [], "missing_parent", True

        rad_urls = filter_urls(rad_g, ["_RAD_"])
        mask_urls = filter_urls(mask_g, ["_MASK_"])
        enh_urls = filter_urls(enh_g, ["_CH4ENH_", "_CH4ENHD1_", "_CH4ENHD2_"])
        plume_urls = [p["url"] for p in plume_entries]

        if not (rad_urls and mask_urls and enh_urls and plume_urls):
            return scene_ts, [], "missing_asset_urls", True

        rad_files = safe_download(rad_urls, stage_dir, threads=1)
        mask_files = safe_download(mask_urls, stage_dir, threads=1)
        enh_files = safe_download(enh_urls, stage_dir, threads=1)
        plume_files = safe_download(plume_urls, stage_dir, threads=2)

        if not (rad_files and mask_files and enh_files and plume_files):
            return scene_ts, [], "empty_download", False

        qa_sensor = build_qa_bitmask_sensor(str(mask_files[0]))
        rad_da, qa_ortho = ortho_rad_and_qa(str(rad_files[0]), ALL_TARGET_NM, qa_sensor=qa_sensor)
        anchor = rad_da.isel(band=0)

        view_physics = load_physics_stack(enh_files, anchor).astype(np.float16)
        rad_vals = rad_da.values
        valid_mask = (~np.isnan(rad_vals).any(axis=0)).astype(np.uint8)
        rad_clean = np.nan_to_num(rad_vals, nan=0.0).astype(np.float16)
        view_rgb = rad_clean[:4]
        view_swir = rad_clean[4:]

        plume_masks = []
        union_plume_mask = np.zeros(anchor.shape, dtype=np.uint8)
        file_by_name = {Path(f).name: str(f) for f in plume_files}

        for p in plume_entries:
            fname = p["url"].split("/")[-1]
            if fname not in file_by_name:
                continue
            try:
                p_da = rxr.open_rasterio(file_by_name[fname], masked=True).squeeze("band").rio.reproject_match(anchor)
                p_vals = np.nan_to_num(p_da.values.astype(np.float32), nan=0.0)
                pmask = ((p_vals > 0) & (p_vals < 1e6)).astype(np.uint8)
                if pmask.sum() > 0:
                    union_plume_mask |= pmask
                    plume_masks.append((p["id"], p["bbox"], pmask))
            except Exception:
                continue

        rng = np.random.default_rng(abs(hash(scene_ts)) % (2**32))
        # Prefer cloud-free, non-water land pixels for hard-negative background crops
        clean_land = (valid_mask == 1) & (union_plume_mask == 0) & ((qa_ortho & (1 | 4 | 8)) == 0)
        neg_ys, neg_xs = np.where(clean_land)
        if len(neg_ys) == 0:
            neg_ys, neg_xs = np.where((valid_mask == 1) & (union_plume_mask == 0))
        has_diffmf = any("_CH4ENHD1_" in str(f) for f in enh_files)

        for pid, pbbox, pmask in plume_masks:
            ys, xs = np.where(pmask > 0)
            cy, cx = int(np.mean(ys)), int(np.mean(xs))

            np.savez_compressed(
                PATCH_DIR / f"{pid}_pos.npz",
                view_rgb=crop_patch(view_rgb, cy, cx),
                view_swir=crop_patch(view_swir, cy, cx),
                view_physics=crop_patch(view_physics, cy, cx),
                valid_mask=crop_patch(valid_mask, cy, cx),
                qa_mask=crop_patch(qa_ortho, cy, cx),
                label=crop_patch(pmask, cy, cx),
            )

            neg_saved = False
            if len(neg_ys) > 0:
                for _ in range(30):
                    pick = int(rng.integers(0, len(neg_ys)))
                    ny, nx = int(neg_ys[pick]), int(neg_xs[pick])
                    if crop_patch(union_plume_mask, ny, nx).sum() == 0:
                        np.savez_compressed(
                            PATCH_DIR / f"{pid}_neg.npz",
                            view_rgb=crop_patch(view_rgb, ny, nx),
                            view_swir=crop_patch(view_swir, ny, nx),
                            view_physics=crop_patch(view_physics, ny, nx),
                            valid_mask=crop_patch(valid_mask, ny, nx),
                            qa_mask=crop_patch(qa_ortho, ny, nx),
                            label=crop_patch(union_plume_mask, ny, nx),
                        )
                        neg_saved = True
                        break

            saved_records.append({
                "id": pid,
                "scene_ts": scene_ts,
                "bbox": pbbox,
                "plume_pixels": int(pmask.sum()),
                "neg_saved": neg_saved,
                "has_diffmf": has_diffmf,
            })

        return scene_ts, saved_records, None, False
    except Exception as e:
        return scene_ts, saved_records, str(e), False
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-scenes", type=int, default=15, help="Max parent scenes to process in this run (0 = all)")
    parser.add_argument("--workers", type=int, default=3, help="Parallel scene workers (keep <= 3 for /tmp)")
    args = parser.parse_args()

    PATCH_DIR.mkdir(parents=True, exist_ok=True)
    STAGE_ROOT.mkdir(parents=True, exist_ok=True)
    auth = earthaccess.login(strategy="environment")
    if not auth.authenticated:
        raise RuntimeError("Earthdata login failed. Export EARTHDATA_USERNAME and EARTHDATA_PASSWORD first.")

    manifest = json.loads(MANIFEST_PATH.read_text()) if MANIFEST_PATH.exists() else []
    skipped = json.loads(SKIPPED_PATH.read_text()) if SKIPPED_PATH.exists() else {}
    done_scenes = {m["scene_ts"] for m in manifest} | set(skipped.keys())

    print("Fetching EMITL2BCH4PLM V002 catalog...")
    plumes = earthaccess.search_data(
        short_name="EMITL2BCH4PLM",
        version="002",
        temporal=("2022-08-09", "2026-08-31"),
    )

    grouped = defaultdict(list)
    for g in plumes:
        nid = g["meta"]["native-id"]
        m = re.search(r"_(\d{8}T\d{6})_", nid)
        te = g["umm"]["TemporalExtent"]
        fallback = te.get("SingleDateTime") or te.get("RangeDateTime", {}).get("BeginningDateTime", nid)
        scene_ts = m.group(1) if m else fallback.replace(":", "").replace("-", "")[:15]
        plume_urls = filter_urls(g, ["_CH4PLM_"])
        if not plume_urls:
            continue
        grouped[scene_ts].append({
            "id": nid,
            "bbox": get_bbox(g),
            "t_win": get_time_window(g),
            "url": plume_urls[0],
        })

    pending = []
    for scene_ts, entries in sorted(grouped.items()):
        if scene_ts in done_scenes:
            continue
        union_bbox = (
            min(e["bbox"][0] for e in entries),
            min(e["bbox"][1] for e in entries),
            max(e["bbox"][2] for e in entries),
            max(e["bbox"][3] for e in entries),
        )
        pending.append((scene_ts, union_bbox, entries[0]["t_win"], entries))

    if args.max_scenes > 0:
        pending = pending[:args.max_scenes]

    print(f"Completed/skipped scenes: {len(done_scenes)} | Queued this run: {len(pending)} scenes | Workers: {args.workers}")
    if not pending:
        return

    t_start = time.time()
    processed_now = 0

    with ProcessPoolExecutor(max_workers=args.workers, max_tasks_per_child=10, initializer=_worker_init) as ex:
        futures = {}
        idx = 0
        while idx < len(pending) or futures:
            while idx < len(pending) and len(futures) < args.workers * 2:
                free_gb = shutil.disk_usage(OUT_DIR).free / (1024**3)
                if free_gb < MIN_HOME_FREE_GB:
                    print(f"STOPPING: /home free space ({free_gb:.2f} GB) fell below {MIN_HOME_FREE_GB} GB safety limit.")
                    idx = len(pending)
                    break
                fut = ex.submit(process_scene_group, pending[idx])
                futures[fut] = pending[idx][0]
                idx += 1

            for fut in as_completed(list(futures.keys())):
                futures.pop(fut)
                scene_ts, records, err, perm_skip = fut.result()
                processed_now += 1
                if records:
                    manifest.extend(records)
                    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
                elif perm_skip:
                    skipped[scene_ts] = err
                    SKIPPED_PATH.write_text(json.dumps(skipped, indent=2))

                elapsed_min = (time.time() - t_start) / 60.0
                rate_hr = processed_now / max(elapsed_min / 60.0, 1e-6)
                free_gb = shutil.disk_usage(OUT_DIR).free / (1024**3)
                status = f"saved {len(records)} plumes" if not err else f"warn/err: {err}"
                print(
                    f"[{processed_now}/{len(pending)} | {scene_ts}] {status} | "
                    f"total_plumes={len(manifest)} | {rate_hr:.1f} scenes/hr | /home free={free_gb:.2f} GB",
                    flush=True,
                )
                break

    print(f"Batch complete. Total plumes saved: {len(manifest)} | Total time: {(time.time() - t_start)/60:.1f} min")


if __name__ == "__main__":
    main()
