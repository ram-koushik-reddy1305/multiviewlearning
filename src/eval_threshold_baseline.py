import json
from pathlib import Path
import numpy as np
from scipy.ndimage import label as cc_label


def filter_cc(mask_2d: np.ndarray, min_px: int = 5) -> np.ndarray:
    if not mask_2d.any():
        return mask_2d
    labeled, num = cc_label(mask_2d, structure=np.ones((3, 3), dtype=int))
    if num == 0:
        return np.zeros_like(mask_2d, dtype=bool)
    counts = np.bincount(labeled.ravel())
    keep = counts >= min_px
    keep[0] = False
    return keep[labeled]


def eval_raw(split_meta: dict, split: str, thresholds: list[float], min_cc: int = 0):
    patches_dir = Path(split_meta["data_root"]) / "patches"
    tiles = []
    for r in split_meta["splits"][split]:
        for suffix, ip in [("_pos.npz", 1)] + ([("_neg.npz", 0)] if r.get("has_neg") else []):
            with np.load(patches_dir / f"{r['id']}{suffix}") as d:
                vm = d["valid_mask"] > 0
                ch4 = d["view_physics"][0].astype(np.float32)
                lbl = d["label"] > 0
                qa = d["qa_mask"].astype(np.uint8)
                tiles.append((ch4, lbl, vm, qa, ip, int((lbl & vm).sum())))

    fy = np.concatenate([lbl[vm].astype(np.float32) for _, lbl, vm, _, _, _ in tiles])
    fqa = np.concatenate([qa[vm] for _, _, vm, qa, _, _ in tiles])
    hazy = (fqa & (2 | 16)) > 0

    out = {}
    for th in thresholds:
        preds = []
        for ch4, _, vm, _, _, _ in tiles:
            p2d = np.isfinite(ch4) & (ch4 > th) & vm
            if min_cc > 1:
                p2d = filter_cc(p2d, min_px=min_cc)
            preds.append(p2d[vm].astype(np.float32))
        pred = np.concatenate(preds)
        tp, fp, fn = float((pred * fy).sum()), float((pred * (1 - fy)).sum()), float(((1 - pred) * fy).sum())
        neg_tot = sum(1 for t in tiles if t[4] == 0)
        neg_fp = sum(1 for t, pa in zip(tiles, preds) if t[4] == 0 and pa.sum() >= 5)

        def s_dice(sel):
            if sel.sum() == 0:
                return 0.0
            ps, ys = pred[sel], fy[sel]
            t_p, f_p, f_n = float((ps * ys).sum()), float((ps * (1 - ys)).sum()), float(((1 - ps) * ys).sum())
            return (2.0 * t_p) / max(2.0 * t_p + f_p + f_n, 1e-8)

        sz_m = {}
        for name, lo, hi in [("very_small_<30px", 1, 30), ("small_<100px", 1, 100), ("large_>=100px", 100, 10**9)]:
            idxs = [i for i, t in enumerate(tiles) if t[4] == 1 and lo <= t[5] < hi]
            sz_m[f"n_{name}"] = len(idxs)
            if idxs:
                pc = np.concatenate([preds[i] for i in idxs])
                yc = np.concatenate([tiles[i][1][tiles[i][2]].astype(np.float32) for i in idxs])
                t_p, f_p, f_n = float((pc * yc).sum()), float((pc * (1 - yc)).sum()), float(((1 - pc) * yc).sum())
                sz_m[name] = (2.0 * t_p) / max(2.0 * t_p + f_p + f_n, 1e-8)
            else:
                sz_m[name] = 0.0

        out[str(int(th))] = {
            "threshold_ppm_m": float(th), "min_cc_px": int(min_cc),
            "dice": (2.0 * tp) / max(2.0 * tp + fp + fn, 1e-8),
            "iou": tp / max(tp + fp + fn, 1e-8),
            "precision": tp / max(tp + fp, 1e-8),
            "recall": tp / max(tp + fn, 1e-8),
            "hard_neg_fpr": neg_fp / max(neg_tot, 1),
            "clear_dice": s_dice(~hazy), "hazy_cirrus_dice": s_dice(hazy), **sz_m,
        }
    return out


def main():
    stage1_dir = Path("/home/multiview/emit_methane_mvl/stage1")
    meta = json.loads((stage1_dir / "splits" / "stage1_frozen_split.json").read_text())
    grid = [100, 200, 300, 500, 750, 1000, 1500]
    vp = eval_raw(meta, "val", grid, 0)
    vc = eval_raw(meta, "val", grid, 5)
    bp = max(grid, key=lambda t: vp[str(t)]["dice"])
    bc = max(grid, key=lambda t: vc[str(t)]["dice"])

    tp = eval_raw(meta, "test", sorted(set([200, 500, 1000, 1500, bp])), 0)
    tc = eval_raw(meta, "test", sorted(set([500, bc])), 5)
    n_sm, n_vs = tp[str(bp)]["n_small_<100px"], tp[str(bp)]["n_very_small_<30px"]

    md = [
        "# Classical Non-ML Literature Baseline: Direct `CH4ENH` Thresholding (Pixel-Wise & 8-CC Filtered)\n",
        f"*(Val-optimal cutoffs: pixel-wise **`CH4ENH > {bp} ppm·m`**; operational 8-CC `>= 5 px`: **`CH4ENH > {bc} ppm·m`**.)*\n",
        f"| Rule | Filtering | Test Dice | Test IoU | Precision | Recall | Hard-Neg FPR | Clear | Cirrus/Haze | Small (`<100px`, n={n_sm}) | Very Small (`<30px`, n={n_vs}) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for th in sorted(set([200, 500, 1000, 1500, bp])):
        m = tp[str(th)]
        tag = f"`CH4ENH > {th} ppm·m`" + (" *(Val-Opt)*" if th == bp else "")
        md.append(f"| {tag} | Pixel-wise (none) | {m['dice']:.4f} | {m['iou']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['hard_neg_fpr']*100:.1f}% | {m['clear_dice']:.4f} | {m['hazy_cirrus_dice']:.4f} | {m['small_<100px']:.4f} | {m['very_small_<30px']:.4f} |")
    for th in sorted(set([500, bc])):
        m = tc[str(th)]
        tag = f"`CH4ENH > {th} ppm·m`" + (" *(Val-Opt)*" if th == bc else "")
        md.append(f"| {tag} | 8-CC Area `>= 5 px` | {m['dice']:.4f} | {m['iou']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['hard_neg_fpr']*100:.1f}% | {m['clear_dice']:.4f} | {m['hazy_cirrus_dice']:.4f} | {m['small_<100px']:.4f} | {m['very_small_<30px']:.4f} |")

    txt = "\n".join(md)
    print("\n" + txt + "\n")
    (stage1_dir / "results" / "threshold_baseline.md").write_text(txt)
    (stage1_dir / "results" / "threshold_baseline.json").write_text(json.dumps({
        "val_optimal_threshold_ppm_m": bp, "val_optimal_cc5_threshold_ppm_m": bc, "test": tp, "test_cc5": tc,
    }, indent=2))


if __name__ == "__main__":
    main()
