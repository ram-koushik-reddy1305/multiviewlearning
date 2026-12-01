import argparse
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import EmitMultiViewDataset
from models import AgnosticKViewSegmenter


EXPERIMENTS = {
    "v1_rgb": {
        "view_specs": [("view_rgb", None)],
        "view_channels": [4],
        "fusion_mode": "single",
    },
    "v2_swir": {
        "view_specs": [("view_swir", None)],
        "view_channels": [24],
        "fusion_mode": "single",
    },
    "v3_phys_ch4": {
        "view_specs": [("view_physics", [0])],
        "view_channels": [1],
        "fusion_mode": "single",
    },
    "v3_phys_full": {
        "view_specs": [("view_physics", [0, 1, 2])],
        "view_channels": [3],
        "fusion_mode": "single",
    },
    "mv_rgb_phys": {
        "view_specs": [("view_rgb", None), ("view_physics", [0, 1, 2])],
        "view_channels": [4, 3],
        "fusion_mode": "late",
    },
    "mv_swir_phys": {
        "view_specs": [("view_swir", None), ("view_physics", [0, 1, 2])],
        "view_channels": [24, 3],
        "fusion_mode": "late",
    },
    "mv_rgb_swir": {
        "view_specs": [("view_rgb", None), ("view_swir", None)],
        "view_channels": [4, 24],
        "fusion_mode": "late",
    },
    "mv_early": {
        "view_specs": [("view_rgb", None), ("view_swir", None), ("view_physics", [0, 1, 2])],
        "view_channels": [4, 24, 3],
        "fusion_mode": "early",
    },
    "mv_late": {
        "view_specs": [("view_rgb", None), ("view_swir", None), ("view_physics", [0, 1, 2])],
        "view_channels": [4, 24, 3],
        "fusion_mode": "late",
    },
}


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def masked_bce_dice_loss(logits: torch.Tensor, targets: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    bce_raw = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    bce = (bce_raw * valid_mask).sum() / valid_mask.sum().clamp_min(1.0)

    probs = torch.sigmoid(logits) * valid_mask
    t_masked = targets * valid_mask
    inter = (probs * t_masked).sum()
    denom = probs.sum() + t_masked.sum()
    dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
    return 0.5 * bce + 0.5 * dice


@torch.no_grad()
def evaluate_loader(model, loader, device, threshold: float = 0.5):
    model.eval()
    tp = fp = fn = 0.0
    neg_patches = 0
    neg_fp_patches = 0

    for batch in loader:
        views = [v.to(device, non_blocking=True) for v in batch["views"]]
        vmask = batch["valid_mask"].to(device, non_blocking=True)
        target = batch["label"].to(device, non_blocking=True)
        is_pos = batch["is_pos"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(views)
        probs = torch.sigmoid(logits)
        pred = ((probs >= threshold) & (vmask > 0.5)).float()
        gt = ((target > 0.5) & (vmask > 0.5)).float()

        tp += (pred * gt).sum().item()
        fp += (pred * (1.0 - gt)).sum().item()
        fn += ((1.0 - pred) * gt).sum().item()

        neg_sel = (is_pos == 0)
        if neg_sel.any():
            pred_px = pred[neg_sel].flatten(1).sum(dim=1)
            neg_patches += int(neg_sel.sum().item())
            neg_fp_patches += int((pred_px >= 5.0).sum().item())

    dice = (2.0 * tp) / max(2.0 * tp + fp + fn, 1e-8)
    iou = tp / max(tp + fp + fn, 1e-8)
    fpr_neg = neg_fp_patches / max(neg_patches, 1)
    return {"dice": dice, "iou": iou, "fpr_neg": fpr_neg}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=list(EXPERIMENTS.keys()))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--base-ch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    stage1_dir = Path("/home/multiview/emit_methane_mvl/stage1")
    split_json = str(stage1_dir / "splits" / "stage1_frozen_split.json")
    cfg = EXPERIMENTS[args.exp]

    train_ds = EmitMultiViewDataset(split_json, "train", cfg["view_specs"], augment=True)
    val_ds = EmitMultiViewDataset(split_json, "val", cfg["view_specs"], augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=True, persistent_workers=(args.workers > 0), drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True, persistent_workers=(args.workers > 0)
    )

    model = AgnosticKViewSegmenter(
        view_channels=cfg["view_channels"],
        fusion_mode=cfg["fusion_mode"],
        base_ch=args.base_ch,
        dropout=0.1,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    best_dice = -1.0
    ckpt_path = stage1_dir / "checkpoints" / f"{args.exp}_best.pt"
    t0 = time.time()
    print(f"[{args.exp}] device={device} | params={n_params:,} | train={len(train_ds)} | val={len(val_ds)}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            views = [v.to(device, non_blocking=True) for v in batch["views"]]
            vmask = batch["valid_mask"].to(device, non_blocking=True)
            target = batch["label"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(views)
                loss = masked_bce_dice_loss(logits, target, vmask)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        scheduler.step()
        val_metrics = evaluate_loader(model, val_loader, device, threshold=0.5)
        train_loss = running_loss / max(len(train_loader), 1)

        if val_metrics["dice"] > best_dice:
            best_dice = val_metrics["dice"]
            torch.save({
                "exp": args.exp,
                "cfg": cfg,
                "base_ch": args.base_ch,
                "epoch": epoch,
                "val_dice": best_dice,
                "state_dict": model.state_dict(),
            }, ckpt_path)

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"  Epoch {epoch:02d}/{args.epochs:02d} | loss={train_loss:.4f} | "
                f"val_dice={val_metrics['dice']:.4f} | val_iou={val_metrics['iou']:.4f} | "
                f"val_neg_fpr={val_metrics['fpr_neg']*100:.1f}% | best={best_dice:.4f}"
            )

    print(f"[{args.exp}] Finished in {time.time() - t0:.1f}s | Best Val Dice={best_dice:.4f} -> {ckpt_path}")


if __name__ == "__main__":
    main()
