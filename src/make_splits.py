import json
import math
import random
from collections import defaultdict
from pathlib import Path
import numpy as np


def extract_lon_lat(bbox):
    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        return 0.5 * (float(bbox[0]) + float(bbox[2])), 0.5 * (float(bbox[1]) + float(bbox[3]))
    if isinstance(bbox, dict):
        lon_keys = [("min_lon", "max_lon"), ("west", "east"), ("lon_min", "lon_max")]
        lat_keys = [("min_lat", "max_lat"), ("south", "north"), ("lat_min", "lat_max")]
        for k0, k1 in lon_keys:
            if k0 in bbox and k1 in bbox:
                lon = 0.5 * (float(bbox[k0]) + float(bbox[k1]))
                break
        for k0, k1 in lat_keys:
            if k0 in bbox and k1 in bbox:
                lat = 0.5 * (float(bbox[k0]) + float(bbox[k1]))
                break
        return lon, lat
    raise ValueError(f"Unsupported bbox format: {bbox}")


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def main():
    seed = 42
    rng = np.random.default_rng(seed)
    random.seed(seed)

    data_root = Path("/home/multiview/emit_methane_mvl")
    patches_dir = data_root / "patches"
    manifest = json.loads((data_root / "manifest.json").read_text())

    valid_records = []
    for rec in manifest:
        pid = rec["id"]
        pos_path = patches_dir / f"{pid}_pos.npz"
        neg_path = patches_dir / f"{pid}_neg.npz"
        if pos_path.exists() and pos_path.stat().st_size > 0:
            has_neg = bool(rec.get("neg_saved", False)) and neg_path.exists() and neg_path.stat().st_size > 0
            lon, lat = extract_lon_lat(rec["bbox"])
            valid_records.append({
                "id": pid,
                "scene_ts": rec["scene_ts"],
                "lon": lon,
                "lat": lat,
                "plume_pixels": int(rec.get("plume_pixels", 0)),
                "has_diffmf": bool(rec.get("has_diffmf", True)),
                "has_neg": has_neg,
            })

    n = len(valid_records)
    uf = UnionFind(n)

    scene_to_idx = {}
    grid_to_idx = {}
    grid_deg = 0.5
    for i, r in enumerate(valid_records):
        st = r["scene_ts"]
        if st in scene_to_idx:
            uf.union(i, scene_to_idx[st])
        else:
            scene_to_idx[st] = i

        gx = int(math.floor(r["lon"] / grid_deg))
        gy = int(math.floor(r["lat"] / grid_deg))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                cell = (gx + dx, gy + dy)
                if cell in grid_to_idx:
                    uf.union(i, grid_to_idx[cell])
        grid_to_idx[(gx, gy)] = i

    clusters = defaultdict(list)
    for i in range(n):
        clusters[uf.find(i)].append(i)

    cluster_list = list(clusters.values())
    random.shuffle(cluster_list)
    cluster_list.sort(key=len, reverse=True)

    targets = {"train": 0.70, "val": 0.15, "test": 0.15}
    counts = {"train": 0, "val": 0, "test": 0}
    split_clusters = {"train": 0, "val": 0, "test": 0}
    split_records = {"train": [], "val": [], "test": []}

    for cl in cluster_list:
        chosen = min(targets.keys(), key=lambda s: (counts[s] / max(1, n)) - targets[s])
        counts[chosen] += len(cl)
        split_clusters[chosen] += 1
        for idx in cl:
            split_records[chosen].append(valid_records[idx])

    views = ["view_rgb", "view_swir", "view_physics"]
    sums, sq_sums, pix_counts = {}, {}, {}
    quantile_samples = {v: [] for v in views}

    train_files = []
    for r in split_records["train"]:
        train_files.append(patches_dir / f"{r['id']}_pos.npz")
        if r["has_neg"]:
            train_files.append(patches_dir / f"{r['id']}_neg.npz")

    print(f"Computing train-split normalization stats across {len(train_files)} patches...")
    for fp in train_files:
        with np.load(fp) as d:
            vmask = d["valid_mask"] > 0
            if not np.any(vmask):
                continue
            for v in views:
                arr = d[v].astype(np.float64)
                c = arr.shape[0]
                if v not in sums:
                    sums[v] = np.zeros(c, dtype=np.float64)
                    sq_sums[v] = np.zeros(c, dtype=np.float64)
                    pix_counts[v] = np.zeros(c, dtype=np.int64)
                flat = arr[:, vmask]
                finite = np.isfinite(flat)
                clean = np.where(finite, flat, 0.0)
                sums[v] += clean.sum(axis=1)
                sq_sums[v] += (clean ** 2).sum(axis=1)
                pix_counts[v] += finite.sum(axis=1)

                n_v = flat.shape[1]
                if n_v > 0:
                    take = min(256, n_v)
                    sel = rng.choice(n_v, size=take, replace=False)
                    quantile_samples[v].append(flat[:, sel].astype(np.float32))

    norm_stats = {}
    for v in views:
        cnt = np.maximum(pix_counts[v], 1)
        mean = sums[v] / cnt
        var = np.maximum((sq_sums[v] / cnt) - (mean ** 2), 1e-12)
        std = np.sqrt(var)
        q_cat = np.concatenate(quantile_samples[v], axis=1)
        norm_stats[v] = {
            "channels": int(len(mean)),
            "mean": mean.tolist(),
            "std": std.tolist(),
            "p01": np.nanpercentile(q_cat, 1, axis=1).tolist(),
            "p50": np.nanpercentile(q_cat, 50, axis=1).tolist(),
            "p99": np.nanpercentile(q_cat, 99, axis=1).tolist(),
        }

    train_scenes = {r["scene_ts"] for r in split_records["train"]}
    val_scenes = {r["scene_ts"] for r in split_records["val"]}
    test_scenes = {r["scene_ts"] for r in split_records["test"]}
    assert len(train_scenes & val_scenes) == 0
    assert len(train_scenes & test_scenes) == 0
    assert len(val_scenes & test_scenes) == 0

    out = {
        "seed": seed,
        "grid_deg": grid_deg,
        "data_root": str(data_root),
        "view_channels": [norm_stats[v]["channels"] for v in views],
        "view_names": views,
        "norm_stats": norm_stats,
        "splits": split_records,
    }
    out_path = data_root / "stage1" / "splits" / "stage1_frozen_split.json"
    out_path.write_text(json.dumps(out, indent=2))

    print("\n=== Stage 1 Frozen Spatial-Cluster Split Summary ===")
    for s in ["train", "val", "test"]:
        recs = split_records[s]
        n_pos = len(recs)
        n_neg = sum(1 for r in recs if r["has_neg"])
        n_sc = len({r["scene_ts"] for r in recs})
        n_dmf = sum(1 for r in recs if r["has_diffmf"])
        print(f"{s.upper():5s} | clusters={split_clusters[s]:3d} | scenes={n_sc:4d} | "
              f"patches={n_pos + n_neg:4d} ({n_pos} pos, {n_neg} neg) | has_diffmf={n_dmf}/{n_pos}")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
