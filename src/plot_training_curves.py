import json
import time
from pathlib import Path
import torch
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import EmitMultiViewDataset
from models import AgnosticKViewSegmenter
from train import EXPERIMENTS, seed_everything, masked_bce_dice_loss, evaluate_loader


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stage1_dir = Path("/home/multiview/emit_methane_mvl/stage1")
    split_json = str(stage1_dir / "splits" / "stage1_frozen_split.json")

    tracked = [
        ("v3_phys_full", "v3_phys_full (Physics Only, 1-View)", "#1f77b4", "--"),
        ("mv_rgb_phys", "mv_rgb_phys (RGB + Physics, 2-View)", "#2ca02c", "-."),
        ("mv_swir_phys", "mv_swir_phys (SWIR + Physics, 2-View)", "#d62728", "-"),
        ("mv_late", "mv_late (Tri-View Un-Gated Late Fusion)", "#9467bd", ":"),
    ]

    histories = {}
    for exp_name, label, _, _ in tracked:
        seed_everything(42)
        cfg = EXPERIMENTS[exp_name]
        train_ds = EmitMultiViewDataset(split_json, "train", cfg["view_specs"], augment=True)
        val_ds = EmitMultiViewDataset(split_json, "val", cfg["view_specs"], augment=False)
        train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)

        model = AgnosticKViewSegmenter(cfg["view_channels"], cfg["fusion_mode"], base_ch=32, dropout=0.1).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30, eta_min=1e-5)

        hist = {"epoch": [], "train_loss": [], "val_dice": [], "val_fpr_neg": []}
        t0 = time.time()
        for epoch in range(1, 31):
            model.train()
            run_loss = 0.0
            for batch in train_loader:
                views = [v.to(device, non_blocking=True) for v in batch["views"]]
                vmask = batch["valid_mask"].to(device, non_blocking=True)
                target = batch["label"].to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    loss = masked_bce_dice_loss(model(views), target, vmask)
                loss.backward()
                opt.step()
                run_loss += loss.item()
            sched.step()
            vm = evaluate_loader(model, val_loader, device, threshold=0.5)
            hist["epoch"].append(epoch)
            hist["train_loss"].append(run_loss / max(len(train_loader), 1))
            hist["val_dice"].append(vm["dice"])
            hist["val_fpr_neg"].append(vm["fpr_neg"])

        histories[exp_name] = hist
        print(f"[Curves: {exp_name}] Done in {time.time()-t0:.1f}s | Final Val Dice={hist['val_dice'][-1]:.4f} (Peak={max(hist['val_dice']):.4f})")

    (stage1_dir / "results" / "training_histories.json").write_text(json.dumps(histories, indent=2))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.4), dpi=200)
    for exp_name, label, color, ls in tracked:
        h = histories[exp_name]
        ax1.plot(h["epoch"], h["train_loss"], label=label, color=color, linestyle=ls, linewidth=2.0)
        ax2.plot(h["epoch"], h["val_dice"], label=label, color=color, linestyle=ls, linewidth=2.0)

    ax1.set_title("Training Objective Convergence (Masked BCE + Dice)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=9.5)
    ax1.set_ylabel("Train Loss", fontsize=9.5)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8, loc="upper right")

    ax2.set_title("Validation Dice Progression Across 30 Epochs", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=9.5)
    ax2.set_ylabel("Validation Pixel Dice", fontsize=9.5)
    ax2.set_ylim(0.50, 0.82)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8, loc="lower right")

    plt.tight_layout()
    out_fig = stage1_dir / "results" / "figures" / "4_training_curves.png"
    plt.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved training curves -> {out_fig}")


if __name__ == "__main__":
    main()
