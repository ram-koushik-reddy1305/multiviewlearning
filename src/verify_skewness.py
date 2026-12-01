import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from dataset import EmitMultiViewDataset
from models import AgnosticKViewSegmenter
from train import EXPERIMENTS


def split_distribution_audit(meta: dict):
    patches_dir = Path(meta["data_root"]) / "patches"
    rows = []
    for sp in ["train", "val", "test"]:
        recs = meta["splits"][sp]
        px_counts, vfracs, hazes = [], [], []
        c_key = next((k for k in ["cluster_id", "cluster", "basin_id"] if k in recs[0]), "scene_ts")
        c_sizes = list(Counter(r[c_key] for r in recs).values())
        for r in recs:
            with np.load(patches_dir / f"{r['id']}_pos.npz") as d:
                vm = d["valid_mask"] > 0
                lbl = d["label"] > 0
                qa = d["qa_mask"]
                px_counts.append(int((lbl & vm).sum()))
                vfracs.append(float(vm.mean()))
                hazes.append(float(((qa[vm] & (2 | 16)) > 0).mean()) if vm.any() else 0.0)
        px = np.array(px_counts, dtype=float)
        nz = px[px > 0]
        rows.append({
            "split": sp.upper(), "n_pos": len(recs), "group_key": c_key,
            "n_groups": len(c_sizes), "grp_mean": float(np.mean(c_sizes)), "grp_max": int(np.max(c_sizes)),
            "zero_px": int((px == 0).sum()), "med_px": float(np.median(nz)), "mean_px": float(np.mean(nz)),
            "p90_px": float(np.percentile(nz, 90)), "haze_pct": float(np.mean(hazes) * 100),
            "low_valid": int(np.sum(np.array(vfracs) < 0.5)),
        })
    return rows


@torch.no_grad()
def model_skew_audit(s1: Path, meta: dict, dev):
    sj = str(s1 / "splits" / "stage1_frozen_split.json")
    ab = json.loads((s1 / "results" / "ablation_results.json").read_text())
    tf = json.loads((s1 / "results" / "transformer_results.json").read_text())
    test_recs = meta["splits"]["test"]
    c_key = next((k for k in ["cluster_id", "cluster", "basin_id"] if k in test_recs[0]), "scene_ts")
    grp_counts = Counter(r[c_key] for r in test_recs)
    id_to_grp = {r["id"]: r[c_key] for r in test_recs}

    models_to_check = [
        ("v3_phys_full", "cnn", s1 / "checkpoints" / "v3_phys_full_best.pt", float(ab["v3_phys_full"]["threshold"])),
        ("mv_swir_phys", "cnn", s1 / "checkpoints" / "mv_swir_phys_best.pt", float(ab["mv_swir_phys"]["threshold"])),
        ("mv_late", "cnn", s1 / "checkpoints" / "mv_late_best.pt", float(ab["mv_late"]["threshold"])),
        ("v3_phys_full (Mix-ViT)", "transformer", s1 / "checkpoints" / "tf_v3_phys_full_best.pt", float(tf["v3_phys_full"]["threshold"])),
    ]

    out = []
    for label, bb, ckpt_p, th in models_to_check:
        exp = label.split(" ")[0]
        cfg = EXPERIMENTS[exp]
        ck = torch.load(ckpt_p, map_location=dev, weights_only=True)
        m = AgnosticKViewSegmenter(cfg["view_channels"], cfg["fusion_mode"], ck.get("base_ch", 32), dropout=0.0, backbone=bb).to(dev)
        m.load_state_dict(ck["state_dict"]); m.eval()
        ds = EmitMultiViewDataset(sj, "test", cfg["view_specs"], False)
        ld = DataLoader(ds, batch_size=64, num_workers=4)

        items, off = [], 0
        for batch in ld:
            vs = [v.to(dev, non_blocking=True) for v in batch["views"]]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                probs = torch.sigmoid(m(vs)).float().cpu().numpy()
            vmask, lbls, is_pos = batch["valid_mask"].numpy() > 0.5, batch["label"].numpy() > 0.5, batch["is_pos"].numpy()
            for b in range(probs.shape[0]):
                vm = vmask[b]; y = lbls[b][vm]; p = probs[b][vm] >= th
                rid = ds.samples[off + b]["id"]
                grp = id_to_grp[rid]
                items.append({
                    "is_pos": int(is_pos[b]), "grp": grp, "grp_sz": grp_counts[grp],
                    "px": int(y.sum()), "tp": float((p & y).sum()), "fp": float((p & ~y).sum()), "fn": float((~p & y).sum()),
                })
            off += probs.shape[0]

        def micro_dice(sub):
            tp = sum(x["tp"] for x in sub); fp = sum(x["fp"] for x in sub); fn = sum(x["fn"] for x in sub)
            return (2 * tp) / max(2 * tp + fp + fn, 1e-8)

        pos_nz = [x for x in items if x["is_pos"] == 1 and x["px"] > 0]
        patch_dices = [(2 * x["tp"]) / max(2 * x["tp"] + x["fp"] + x["fn"], 1e-8) for x in pos_nz]

        # Drop top 5% largest plumes (positive + their paired negatives) to check giant-plume dominance
        p95_px = np.percentile([x["px"] for x in pos_nz], 95)
        no_giant = [x for x in items if x["px"] <= p95_px]

        # Group-equal-weighted Dice (every basin/scene weighted equally)
        by_grp = defaultdict(list)
        for x in items:
            by_grp[x["grp"]].append(x)
        grp_macro = float(np.mean([micro_dice(v) for v in by_grp.values() if sum(z["px"] for z in v) > 0]))

        # Stratified by cluster/group size
        g1 = [x for x in items if x["grp_sz"] == 1]
        g23 = [x for x in items if 2 <= x["grp_sz"] <= 3]
        g4p = [x for x in items if x["grp_sz"] >= 4]

        out.append({
            "model": label, "micro_all": micro_dice(items), "no_top5pct": micro_dice(no_giant),
            "grp_macro": grp_macro, "patch_mean": float(np.mean(patch_dices)), "patch_med": float(np.median(patch_dices)),
            "g1_dice": micro_dice(g1), "g1_n": len([x for x in g1 if x["is_pos"] == 1]),
            "g23_dice": micro_dice(g23), "g23_n": len([x for x in g23 if x["is_pos"] == 1]),
            "g4p_dice": micro_dice(g4p), "g4p_n": len([x for x in g4p if x["is_pos"] == 1]),
        })
    return out


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s1 = Path("/home/multiview/emit_methane_mvl/stage1")
    meta = json.loads((s1 / "splits" / "stage1_frozen_split.json").read_text())
    print("Split record keys:", list(meta["splits"]["test"][0].keys()))

    dist = split_distribution_audit(meta)
    ms = model_skew_audit(s1, meta, dev)

    md = [
        "# Stage 1 Skewness & Distribution Integrity Audit\n",
        "## 1. Cross-Split Feature & Size Distribution Parity (Positive Patches)",
        "| Split | Pos | Group Key | Groups | Mean/Grp | Max/Grp | 0-px Crops | Median px | Mean px | p90 px | Mean Haze% | <50% Valid |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in dist:
        md.append(f"| **{r['split']}** | {r['n_pos']} | `{r['group_key']}` | {r['n_groups']} | {r['grp_mean']:.2f} | {r['grp_max']} | {r['zero_px']} | {r['med_px']:.0f} | {r['mean_px']:.0f} | {r['p90_px']:.0f} | {r['haze_pct']:.1f}% | {r['low_valid']} |")

    ref = ms[0]
    md += [
        "\n## 2. Test-Set Skewness Stress Check (Giant-Plume Dominance & Cluster-Size Stratification)",
        f"| Model | Micro Dice (All) | Excl. Top-5% Plumes | Basin-Equal Macro | Per-Patch Mean | Per-Patch Median | Size=1 (n={ref['g1_n']}) | Size 2–3 (n={ref['g23_n']}) | Size 4+ (n={ref['g4p_n']}) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in ms:
        md.append(f"| **{r['model']}** | {r['micro_all']:.4f} | {r['no_top5pct']:.4f} | {r['grp_macro']:.4f} | {r['patch_mean']:.4f} | {r['patch_med']:.4f} | {r['g1_dice']:.4f} | {r['g23_dice']:.4f} | {r['g4p_dice']:.4f} |")

    txt = "\n".join(md)
    print("\n" + txt + "\n")
    (s1 / "results" / "skewness_audit.md").write_text(txt)
    (s1 / "results" / "skewness_audit.json").write_text(json.dumps({"dist": dist, "models": ms}, indent=2))


if __name__ == "__main__":
    main()
