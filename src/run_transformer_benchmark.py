import json
import time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
import numpy as np

from dataset import EmitMultiViewDataset
from models import AgnosticKViewSegmenter
from train import EXPERIMENTS, seed_everything, masked_bce_dice_loss, evaluate_loader
from eval import collect_predictions, score_predictions


def main():
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stage1_dir = Path("/home/multiview/emit_methane_mvl/stage1")
    split_json = str(stage1_dir / "splits" / "stage1_frozen_split.json")
    cnn_res = json.loads((stage1_dir / "results" / "ablation_results.json").read_text())

    targets = ["v3_phys_full", "mv_swir_phys", "mv_early", "mv_late"]
    tf_results = {}

    for exp_name in targets:
        cfg = EXPERIMENTS[exp_name]
        train_ds = EmitMultiViewDataset(split_json, "train", cfg["view_specs"], augment=True)
        val_ds = EmitMultiViewDataset(split_json, "val", cfg["view_specs"], augment=False)
        test_ds = EmitMultiViewDataset(split_json, "test", cfg["view_specs"], augment=False)

        train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)
        test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

        model = AgnosticKViewSegmenter(
            view_channels=cfg["view_channels"],
            fusion_mode=cfg["fusion_mode"],
            base_ch=32,
            dropout=0.1,
            backbone="transformer",
        ).to(device)

        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30, eta_min=1e-5)

        best_dice = -1.0
        ckpt_path = stage1_dir / "checkpoints" / f"tf_{exp_name}_best.pt"
        t0 = time.time()
        print(f"[tf_{exp_name}] params={n_params:,}")

        for epoch in range(1, 31):
            model.train()
            for batch in train_loader:
                views = [v.to(device, non_blocking=True) for v in batch["views"]]
                vmask = batch["valid_mask"].to(device, non_blocking=True)
                target = batch["label"].to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    loss = masked_bce_dice_loss(model(views), target, vmask)
                loss.backward()
                opt.step()
            sched.step()

            vm = evaluate_loader(model, val_loader, device, threshold=0.5)
            if vm["dice"] > best_dice:
                best_dice = vm["dice"]
                torch.save({"state_dict": model.state_dict(), "val_dice": best_dice}, ckpt_path)
            if epoch in (1, 15, 30):
                print(f"  Epoch {epoch:02d}/30 | val_dice={vm['dice']:.4f} | val_neg_fpr={vm['fpr_neg']*100:.1f}% | best={best_dice:.4f}")

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["state_dict"])

        vp, vl, vq, vip, vsz = collect_predictions(model, val_loader, device)
        best_th, best_vd = 0.5, -1.0
        for th in np.linspace(0.25, 0.75, 11):
            m = score_predictions(vp, vl, vq, vip, vsz, float(th))
            if m["dice"] > best_vd:
                best_vd, best_th = m["dice"], float(th)

        tp, tl, tq, tip, tsz = collect_predictions(model, test_loader, device)
        tf_results[exp_name] = score_predictions(tp, tl, tq, tip, tsz, best_th)
        print(f"[tf_{exp_name}] Done in {time.time()-t0:.1f}s | Test Dice={tf_results[exp_name]['dice']:.4f}")

    md = ["# Stage 1 Backbone Comparison: CNN vs. Hierarchical Vision Transformer\n"]
    md.append("| Config | Backbone | Test Dice | Test IoU | AUPRC | Hard-Neg FPR | Cirrus/Haze | Small (<30px) |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for exp_name in targets:
        for bname, src in [("CNN (Res-UNet)", cnn_res[exp_name]), ("Transformer (Mix-ViT)", tf_results[exp_name])]:
            md.append(
                f"| **{exp_name}** | {bname} | {src['dice']:.4f} | {src['iou']:.4f} | "
                f"{src['auprc']:.4f} | {src['hard_neg_fpr']*100:.1f}% | "
                f"{src['hazy_cirrus_dice']:.4f} | {src['small_<30px']:.4f} |"
            )

    report = "\n".join(md)
    print("\n" + report + "\n")
    (stage1_dir / "results" / "backbone_comparison.md").write_text(report)
    (stage1_dir / "results" / "transformer_results.json").write_text(json.dumps(tf_results, indent=2))


if __name__ == "__main__":
    main()
