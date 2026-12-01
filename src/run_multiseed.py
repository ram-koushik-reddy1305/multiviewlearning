import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import EmitMultiViewDataset
from models import AgnosticKViewSegmenter
from train import EXPERIMENTS, seed_everything, masked_bce_dice_loss, evaluate_loader
from eval import collect_predictions, score_predictions


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stage1_dir = Path("/home/multiview/emit_methane_mvl/stage1")
    split_json = str(stage1_dir / "splits" / "stage1_frozen_split.json")

    cnn_s42 = json.loads((stage1_dir / "results" / "ablation_results.json").read_text())
    tf_s42 = json.loads((stage1_dir / "results" / "transformer_results.json").read_text())

    configs = [
        ("v3_phys_full", "cnn", "CNN (Res-UNet)"),
        ("mv_swir_phys", "cnn", "CNN (Res-UNet)"),
        ("mv_late", "cnn", "CNN (Res-UNet)"),
        ("v3_phys_full", "transformer", "Transformer (Mix-ViT)"),
    ]
    extra_seeds = [123, 999]
    all_seed_results = {}

    for exp_name, backbone, b_label in configs:
        key = f"{backbone}_{exp_name}"
        base_s42 = cnn_s42[exp_name] if backbone == "cnn" else tf_s42[exp_name]
        all_seed_results[key] = {"label": b_label, "exp": exp_name, "seeds": {"42": base_s42}}

        cfg = EXPERIMENTS[exp_name]
        train_ds = EmitMultiViewDataset(split_json, "train", cfg["view_specs"], augment=True)
        val_ds = EmitMultiViewDataset(split_json, "val", cfg["view_specs"], augment=False)
        test_ds = EmitMultiViewDataset(split_json, "test", cfg["view_specs"], augment=False)

        for seed in extra_seeds:
            t0 = time.time()
            seed_everything(seed)
            train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True, drop_last=True)
            val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)
            test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

            model = AgnosticKViewSegmenter(
                view_channels=cfg["view_channels"],
                fusion_mode=cfg["fusion_mode"],
                base_ch=32,
                dropout=0.1,
                backbone=backbone,
            ).to(device)

            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30, eta_min=1e-5)

            best_dice = -1.0
            ckpt_path = stage1_dir / "checkpoints" / f"seed{seed}_{key}_best.pt"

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

            ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
            model.load_state_dict(ckpt["state_dict"])

            vp, vl, vq, vip, vsz = collect_predictions(model, val_loader, device)
            best_th, best_vd = 0.5, -1.0
            for th in np.linspace(0.25, 0.75, 11):
                m = score_predictions(vp, vl, vq, vip, vsz, float(th))
                if m["dice"] > best_vd:
                    best_vd, best_th = m["dice"], float(th)

            tp, tl, tq, tip, tsz = collect_predictions(model, test_loader, device)
            res = score_predictions(tp, tl, tq, tip, tsz, best_th)
            all_seed_results[key]["seeds"][str(seed)] = res
            print(f"[{key} | seed={seed}] Done in {time.time()-t0:.1f}s | Test Dice={res['dice']:.4f} | FPR={res['hard_neg_fpr']*100:.1f}%")

    md = ["# Stage 1 Multi-Seed Stability Benchmark (Mean ± SD across Seeds 42, 123, 999)\n"]
    md.append("| Config | Backbone | Test Dice | Test IoU | AUPRC | Hard-Neg FPR | Small (<30px) |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

    for key, info in all_seed_results.items():
        s_list = list(info["seeds"].values())
        def fmt(metric, pct=False):
            vals = [x[metric] * (100.0 if pct else 1.0) for x in s_list]
            mu, sd = float(np.mean(vals)), float(np.std(vals, ddof=1))
            return f"{mu:.1f}% ± {sd:.1f}%" if pct else f"{mu:.4f} ± {sd:.4f}"

        md.append(
            f"| **{info['exp']}** | {info['label']} | {fmt('dice')} | {fmt('iou')} | "
            f"{fmt('auprc')} | {fmt('hard_neg_fpr', pct=True)} | {fmt('small_<30px')} |"
        )

    report = "\n".join(md)
    print("\n" + report + "\n")
    (stage1_dir / "results" / "multiseed_summary.md").write_text(report)
    (stage1_dir / "results" / "multiseed_results.json").write_text(json.dumps(all_seed_results, indent=2))


if __name__ == "__main__":
    main()
