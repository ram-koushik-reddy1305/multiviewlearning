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


def load_m(s1, exp, dev):
    cfg = EXPERIMENTS[exp]
    ck = torch.load(s1 / "checkpoints" / f"{exp}_best.pt", map_location=dev, weights_only=True)
    m = AgnosticKViewSegmenter(cfg["view_channels"], cfg["fusion_mode"], ck["base_ch"], dropout=0.0).to(dev)
    m.load_state_dict(ck["state_dict"]); m.eval()
    return m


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
    mp, ml = load_m(s1, "v3_phys_full", dev), load_m(s1, "mv_late", dev)
    tp, tl = float(clean["v3_phys_full"]["threshold"]), float(clean["mv_late"]["threshold"])

    recs, off = [], 0
    for batch in ld:
        vs = [v.to(dev) for v in batch["views"]]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            pp = torch.sigmoid(mp([vs[2]])).float().cpu().numpy()
            pl = torch.sigmoid(ml(vs)).float().cpu().numpy()
        vmask, gt, qa, is_pos = batch["valid_mask"].numpy() > 0.5, batch["label"].numpy() > 0.5, batch["qa_mask"].numpy(), batch["is_pos"].numpy()
        for b in range(pp.shape[0]):
            vm = vmask[b]; y = gt[b] & vm; prp = (pp[b] >= tp) & vm; prl = (pl[b] >= tl) & vm
            dice = lambda a, c: (2.0 * (a & c).sum() / (a.sum() + c.sum())) if (a.sum() + c.sum()) > 0 else 1.0
            hazy = bool(((qa[b][vm] & (2 | 16)) > 0).mean() > 0.15) if vm.any() else False
            recs.append({"idx": off + b, "is_pos": int(is_pos[b]), "px": int(y.sum()), "hazy": hazy,
                         "fpp": int(prp.sum()), "fpl": int(prl.sum()), "dp": dice(prp, y), "dl": dice(prl, y), "prp": prp, "prl": prl})
        off += pp.shape[0]

    suites = [
        ("1_fp_suppression.png", "Hard-Negative False-Positive Suppression (mv_late vetoes surface clutter)",
         sorted([r for r in recs if r["is_pos"] == 0 and r["fpp"] >= 20 and r["fpl"] == 0], key=lambda x: -x["fpp"])[:3]),
        ("2_small_plume_dilution.png", "Small-Plume (<100 px) Dilution in Un-Gated Late Fusion",
         sorted([r for r in recs if r["is_pos"] == 1 and 1 <= r["px"] < 100 and r["dp"] >= 0.35 and (r["dp"] - r["dl"]) >= 0.15], key=lambda x: -(x["dp"] - x["dl"]))[:3]),
        ("3_cirrus_haze_robustness.png", "Cirrus/Haze Plume Robustness (Multi-View > Single-View)",
         sorted([r for r in recs if r["is_pos"] == 1 and r["px"] > 0 and r["hazy"] and r["dl"] >= r["dp"] + 0.10], key=lambda x: -(x["dl"] - x["dp"]))[:3]),
    ]
    for fn, title, cases in suites:
        if not cases:
            continue
        fig, axes = plt.subplots(len(cases), 6, figsize=(15, 2.7 * len(cases)), dpi=160)
        if len(cases) == 1:
            axes = axes[None, :]
        cols = ["View 1: RGB+NIR", "View 2: SWIR (Mean)", "View 3: CH4ENH", "Ground Truth", "v3_phys_full", "mv_late (3-View)"]
        for row, r in enumerate(cases):
            s = ds[r["idx"]]
            pans = [(stretch(s["views"][0].numpy()), None, None), (s["views"][1].numpy().mean(0), "viridis", (-2, 2)),
                    (s["views"][2][0].numpy(), "inferno", (-1, 5)), (s["label"].numpy(), "gray", (0, 1)),
                    (r["prp"].astype(float), "magma", (0, 1)), (r["prl"].astype(float), "magma", (0, 1))]
            for c, (img, cm, cl) in enumerate(pans):
                ax = axes[row, c]
                ax.imshow(img) if cm is None else ax.imshow(img, cmap=cm, vmin=cl[0], vmax=cl[1])
                ax.set_xticks([]); ax.set_yticks([])
                if row == 0:
                    ax.set_title(cols[c], fontsize=9, fontweight="bold")
                if c == 0:
                    ax.set_ylabel(f"Neg FP: {r['fpp']}→{r['fpl']}px" if r["is_pos"] == 0 else f"Patch={r['px']}px\nDice: {r['dp']:.2f}→{r['dl']:.2f}", fontsize=8, fontweight="bold")
        fig.suptitle(title, fontsize=11, fontweight="bold", y=1.01)
        plt.tight_layout(); plt.savefig(s1 / "results" / "figures" / fn, bbox_inches="tight"); plt.close(fig)
        print(f"Saved {fn} ({len(cases)} rows)")


if __name__ == "__main__":
    main()
