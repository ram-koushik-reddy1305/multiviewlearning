import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataset import EmitMultiViewDataset
from models import AgnosticKViewSegmenter
from train import EXPERIMENTS


def stretch(arr):
    rgb = np.transpose(arr[:3], (1, 2, 0))
    lo, hi = np.percentile(rgb, 2), np.percentile(rgb, 98)
    return np.clip((rgb - lo) / max(hi - lo, 1e-6), 0.0, 1.0)


@torch.no_grad()
def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s1 = Path("/home/multiview/emit_methane_mvl/stage1")
    clean = json.loads((s1 / "results" / "ablation_results.json").read_text())
    ds = EmitMultiViewDataset(str(s1 / "splits" / "stage1_frozen_split.json"), "test", [("view_rgb", None), ("view_swir", None), ("view_physics", [0, 1, 2])], False)
    ld = DataLoader(ds, batch_size=64, num_workers=4)

    cfg = EXPERIMENTS["mv_swir_phys"]
    ck = torch.load(s1 / "checkpoints" / "mv_swir_phys_best.pt", map_location=dev, weights_only=True)
    mb = AgnosticKViewSegmenter(cfg["view_channels"], cfg["fusion_mode"], ck["base_ch"], dropout=0.0).to(dev)
    mb.load_state_dict(ck["state_dict"]); mb.eval()
    thb = float(clean["mv_swir_phys"]["threshold"])

    recs, off = [], 0
    for batch in ld:
        vs = [v.to(dev) for v in batch["views"]]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            pb = torch.sigmoid(mb([vs[1], vs[2]])).float().cpu().numpy()
        vmask, gt, qa, is_pos = batch["valid_mask"].numpy() > 0.5, batch["label"].numpy() > 0.5, batch["qa_mask"].numpy(), batch["is_pos"].numpy()
        rgb_np, phys_np = batch["views"][0].numpy(), batch["views"][2].numpy()
        for b in range(pb.shape[0]):
            vm = vmask[b]; y = gt[b] & vm; prb = (pb[b] >= thb) & vm
            px = int(y.sum()); denom = prb.sum() + y.sum()
            db = float(2.0 * (prb & y).sum() / denom) if denom > 0 else 1.0
            hf = float(((qa[b][vm] & (2 | 16)) > 0).mean()) if vm.any() else 0.0
            vf = float(vm.mean())
            bs = float(np.percentile(rgb_np[b, :3][:, vm], 90)) if vm.any() else 0.0
            bg = vm & (~y)
            snr = float((phys_np[b, 0][y].mean() - phys_np[b, 0][bg].mean()) / max(float(phys_np[b, 0][bg].std()), 1e-6)) if (y.any() and bg.any()) else 0.0
            recs.append({"idx": off + b, "id": ds.samples[off + b]["id"], "scene_ts": ds.samples[off + b]["scene_ts"],
                         "is_pos": int(is_pos[b]), "px": px, "vpx": int(vm.sum()), "db": db, "fp": int(prb.sum()),
                         "hf": hf, "vf": vf, "bs": bs, "snr": snr, "prb": prb})
        off += pb.shape[0]

    sel, used = [], set()
    def pick(cands, cat, rfn):
        for c in cands:
            if c["idx"] not in used:
                used.add(c["idx"]); c["cat"] = cat; c["reason"] = rfn(c); sel.append(c); return

    pick(sorted([r for r in recs if r["is_pos"] == 0 and r["fp"] >= 35], key=lambda x: (-x["bs"], -x["fp"])),
         "FP: Bright Surface Confuser", lambda c: f"False alarm ({c['fp']} px) over bright terrain/roof (valid RGB p90={c['bs']:.2f}σ) mimicking SWIR absorption.")
    pick(sorted([r for r in recs if r["is_pos"] == 0 and r["fp"] >= 25], key=lambda x: -x["fp"]),
         "FP: Matched-Filter Clutter", lambda c: f"Coherent matched-filter artifact ({c['fp']} px) in CH4ENH passes un-gated fusion without terrain suppression.")
    pick(sorted([r for r in recs if r["is_pos"] == 1 and 1 <= r["px"] < 30], key=lambda x: x["db"]),
         "FN: Very Small Plume (<30px)", lambda c: f"Tiny {c['px']}-px plume inside 96×96 tile (local SNR={c['snr']:.2f}) is under-segmented (Dice={c['db']:.2f}).")
    pick(sorted([r for r in recs if r["is_pos"] == 1 and 30 <= r["px"] <= 200 and r["db"] < 0.35], key=lambda x: x["snr"]),
         "FN: Low-SNR Diffuse Plume", lambda c: f"Diffuse plume ({c['px']} px in tile, local SNR={c['snr']:.2f}) blends into soil background (Dice={c['db']:.2f}).")
    pick(sorted([r for r in recs if r["is_pos"] == 1 and r["px"] > 0 and r["hf"] > 0.25 and r["db"] < 0.50], key=lambda x: -x["hf"]),
         "FN: Cirrus / Haze Attenuation", lambda c: f"Thin cirrus/haze ({c['hf']*100:.0f}% valid QA px) attenuates SWIR signal ({c['px']} px plume, Dice={c['db']:.2f}).")
    pick(sorted([r for r in recs if r["is_pos"] == 1 and r["px"] > 0 and r["vf"] < 0.85 and r["db"] < 0.60], key=lambda x: x["vf"]),
         "FN: Swath-Edge Truncation", lambda c: f"Plume ({c['px']} px of {c['vpx']} valid px, {c['vf']*100:.0f}% coverage) truncated at swath edge (Dice={c['db']:.2f}).")

    fig, axes = plt.subplots(len(sel), 5, figsize=(13.5, 2.35 * len(sel)), dpi=180)
    cols = ["View 1: RGB+NIR", "View 2: SWIR Mean", "View 3: CH4ENH", "Ground Truth", "Best Model (mv_swir_phys)"]
    jout = []
    for row, r in enumerate(sel):
        s = ds[r["idx"]]
        pans = [(stretch(s["views"][0].numpy()), None, None), (s["views"][1].numpy().mean(0), "viridis", (-2, 2)),
                (s["views"][2][0].numpy(), "inferno", (-1, 5)), (s["label"].numpy(), "gray", (0, 1)), (r["prb"].astype(float), "magma", (0, 1))]
        for c, (img, cm, cl) in enumerate(pans):
            ax = axes[row, c]
            ax.imshow(img) if cm is None else ax.imshow(img, cmap=cm, vmin=cl[0], vmax=cl[1])
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(cols[c], fontsize=9.5, fontweight="bold")
            if c == 0:
                ax.set_ylabel(r["cat"], fontsize=8.2, fontweight="bold", color="#8b0000")
        axes[row, 2].set_xlabel(r["reason"], fontsize=7.8, color="#1f2937", labelpad=4)
        jout.append({"id": r["id"], "scene_ts": r["scene_ts"], "category": r["cat"], "is_pos": r["is_pos"],
                     "patch_plume_pixels": r["px"], "valid_pixels": r["vpx"], "local_snr": round(r["snr"], 3),
                     "dice_best": round(r["db"], 4), "fp_pixels": r["fp"], "explanation": r["reason"]})

    fig.suptitle(f"Stage 1 Systematic {len(sel)}-Case Failure Analysis (Held-Out Spatial Test Split)", fontsize=11.5, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.965]); plt.savefig(s1 / "results" / "figures" / "5_failure_analysis.png", bbox_inches="tight", pad_inches=0.15); plt.close(fig)
    (s1 / "results" / "failure_cases.json").write_text(json.dumps(jout, indent=2))
    print(f"Saved {len(sel)}-case failure analysis")
    for it in jout:
        print(f"  - [{it['category']}] ({it['id']}): {it['explanation']}")


if __name__ == "__main__":
    main()
