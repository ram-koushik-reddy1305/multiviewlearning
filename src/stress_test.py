import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from dataset import EmitMultiViewDataset
from models import AgnosticKViewSegmenter
from train import EXPERIMENTS
from eval import score_predictions


@torch.no_grad()
def eval_corrupted(model, loader, device, mode: str, thresh: float):
    model.eval()
    gen = torch.Generator(device=device).manual_seed(42)
    pl, ll, ql, ipl, pxl, vfl = [], [], [], [], [], []
    for batch in loader:
        views = [v.to(device, non_blocking=True) for v in batch["views"]]
        vm_t = batch["valid_mask"].to(device, non_blocking=True).unsqueeze(1)
        if mode == "drop_physics":
            views[2] = torch.zeros_like(views[2])
        elif mode == "drop_swir":
            views[1] = torch.zeros_like(views[1])
        elif mode == "drop_rgb":
            views[0] = torch.zeros_like(views[0])
        elif mode == "noisy_physics":
            views[2] = (views[2] + torch.randn(views[2].shape, generator=gen, device=device, dtype=views[2].dtype) * 1.5) * vm_t
        elif mode == "noisy_optical":
            for i in (0, 1):
                views[i] = (views[i] + torch.randn(views[i].shape, generator=gen, device=device, dtype=views[i].dtype) * 1.5) * vm_t

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            probs = torch.sigmoid(model(views)).float().cpu().numpy()
        vmask, labels, qa, is_pos = batch["valid_mask"].numpy() > 0.5, batch["label"].numpy() > 0.5, batch["qa_mask"].numpy(), batch["is_pos"].numpy()
        for b in range(probs.shape[0]):
            vm = vmask[b]
            yv = labels[b][vm].astype(np.float32)
            pl.append(probs[b][vm]); ll.append(yv); ql.append(qa[b][vm]); ipl.append(int(is_pos[b])); pxl.append(int(yv.sum())); vfl.append(float(vm.mean()))
    return score_predictions(pl, ll, ql, ipl, pxl, thresh, vfl)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s1 = Path("/home/multiview/emit_methane_mvl/stage1")
    sj = str(s1 / "splits" / "stage1_frozen_split.json")
    clean = json.loads((s1 / "results" / "ablation_results.json").read_text())
    scens = [("Clean (All 3 Views)", "clean"), ("Drop Physics (RGB+SWIR)", "drop_physics"), ("Drop SWIR (RGB+Physics)", "drop_swir"),
             ("Drop RGB (SWIR+Physics)", "drop_rgb"), ("Noisy Physics (Gaussian σ=1.5)", "noisy_physics"), ("Noisy RGB+SWIR (Gaussian σ=1.5)", "noisy_optical")]
    out = {}
    for exp in ["mv_early", "mv_late"]:
        cfg = EXPERIMENTS[exp]
        ckpt = torch.load(s1 / "checkpoints" / f"{exp}_best.pt", map_location=device, weights_only=True)
        m = AgnosticKViewSegmenter(cfg["view_channels"], cfg["fusion_mode"], ckpt["base_ch"], dropout=0.0).to(device)
        m.load_state_dict(ckpt["state_dict"])
        tl = DataLoader(EmitMultiViewDataset(sj, "test", cfg["view_specs"], False), batch_size=64, num_workers=4)
        out[exp] = {mode: eval_corrupted(m, tl, device, mode, float(clean[exp]["threshold"])) for _, mode in scens}

    ref = out["mv_late"]["clean"]
    md = [
        "# Stage 1 Zero-Shot Missing-View & Noise Stress Test (No Retraining)\n",
        f"| Model | Test Condition | Test Dice | Test IoU | Hard-Neg FPR | Small (`<100px`, n={ref['n_small_<100px']}) | Very Small (`<30px`, n={ref['n_very_small_<30px']}) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for exp in ["mv_early", "mv_late"]:
        for lbl, mode in scens:
            r = out[exp][mode]
            md.append(f"| **{exp}** | {lbl} | {r['dice']:.4f} | {r['iou']:.4f} | {r['hard_neg_fpr']*100:.1f}% | {r['small_<100px']:.4f} | {r['very_small_<30px']:.4f} |")
    txt = "\n".join(md)
    print("\n" + txt + "\n")
    (s1 / "results" / "stress_test.md").write_text(txt)
    (s1 / "results" / "stress_test.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
