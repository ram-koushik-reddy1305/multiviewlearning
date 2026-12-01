import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from dataset import EmitMultiViewDataset
from models import AgnosticKViewSegmenter
from train import EXPERIMENTS
from eval import collect_predictions, score_predictions


def eval_ckpt(ckpt_p: Path, cfg: dict, backbone: str, sj: str, device):
    ckpt = torch.load(ckpt_p, map_location=device, weights_only=True)
    m = AgnosticKViewSegmenter(cfg["view_channels"], cfg["fusion_mode"], ckpt.get("base_ch", 32), dropout=0.0, backbone=backbone).to(device)
    m.load_state_dict(ckpt["state_dict"])
    vl = DataLoader(EmitMultiViewDataset(sj, "val", cfg["view_specs"], False), batch_size=64, num_workers=4)
    tl = DataLoader(EmitMultiViewDataset(sj, "test", cfg["view_specs"], False), batch_size=64, num_workers=4)
    vp = collect_predictions(m, vl, device)
    bth, bvd = 0.5, -1.0
    for th in np.linspace(0.25, 0.75, 11):
        sc = score_predictions(*vp[:5], float(th), vp[5])
        if sc["dice"] > bvd:
            bvd, bth = sc["dice"], float(th)
    tp = collect_predictions(m, tl, device)
    return score_predictions(*tp[:5], bth, tp[5])


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s1 = Path("/home/multiview/emit_methane_mvl/stage1")
    sj = str(s1 / "splits" / "stage1_frozen_split.json")
    cnn = json.loads((s1 / "results" / "ablation_results.json").read_text())

    tf_targets = ["v3_phys_full", "mv_swir_phys", "mv_early", "mv_late"]
    tf = {e: eval_ckpt(s1 / "checkpoints" / f"tf_{e}_best.pt", EXPERIMENTS[e], "transformer", sj, device) for e in tf_targets}
    ref = tf["v3_phys_full"]
    n_sm, n_vs = ref["n_small_<100px"], ref["n_very_small_<30px"]

    md_tf = [
        "# Stage 1 Backbone Comparison: CNN vs. Hierarchical Vision Transformer\n",
        f"| Config | Backbone | Test Dice | Test IoU | Precision | Recall | AUPRC | Hard-Neg FPR | Cirrus/Haze | Small (`<100px`, n={n_sm}) | Very Small (`<30px`, n={n_vs}) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for e in tf_targets:
        for bn, src in [("CNN (Res-UNet)", cnn[e]), ("Transformer (Mix-ViT)", tf[e])]:
            md_tf.append(f"| **{e}** | {bn} | {src['dice']:.4f} | {src['iou']:.4f} | {src['precision']:.4f} | {src['recall']:.4f} | {src['auprc']:.4f} | {src['hard_neg_fpr']*100:.1f}% | {src['hazy_cirrus_dice']:.4f} | {src['small_<100px']:.4f} | {src['very_small_<30px']:.4f} |")
    (s1 / "results" / "backbone_comparison.md").write_text("\n".join(md_tf))
    (s1 / "results" / "transformer_results.json").write_text(json.dumps(tf, indent=2))
    print("\n" + "\n".join(md_tf) + "\n")

    cfgs = [("v3_phys_full", "cnn", "CNN (Res-UNet)"), ("mv_swir_phys", "cnn", "CNN (Res-UNet)"), ("mv_late", "cnn", "CNN (Res-UNet)"), ("v3_phys_full", "transformer", "Transformer (Mix-ViT)")]
    ms = {}
    for e, bb, bl in cfgs:
        key = f"{bb}_{e}"
        ms[key] = {"label": bl, "exp": e, "seeds": {"42": cnn[e] if bb == "cnn" else tf[e]}}
        for seed in [123, 999]:
            cp = s1 / "checkpoints" / f"seed{seed}_{key}_best.pt"
            if cp.exists():
                ms[key]["seeds"][str(seed)] = eval_ckpt(cp, EXPERIMENTS[e], bb, sj, device)

    md_ms = [
        "# Stage 1 Multi-Seed Stability Benchmark (Mean ± SD across Seeds 42, 123, 999)\n",
        f"| Config | Backbone | Test Dice | Test IoU | Precision | Recall | AUPRC | Hard-Neg FPR | Small (`<100px`, n={n_sm}) | Very Small (`<30px`, n={n_vs}) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for info in ms.values():
        sl = list(info["seeds"].values())
        def fmt(k, pct=False):
            v = [x[k] * (100.0 if pct else 1.0) for x in sl]
            mu, sd = float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
            return f"{mu:.1f}% ± {sd:.1f}%" if pct else f"{mu:.4f} ± {sd:.4f}"
        md_ms.append(f"| **{info['exp']}** | {info['label']} | {fmt('dice')} | {fmt('iou')} | {fmt('precision')} | {fmt('recall')} | {fmt('auprc')} | {fmt('hard_neg_fpr', True)} | {fmt('small_<100px')} | {fmt('very_small_<30px')} |")
    (s1 / "results" / "multiseed_summary.md").write_text("\n".join(md_ms))
    (s1 / "results" / "multiseed_results.json").write_text(json.dumps(ms, indent=2))
    print("\n" + "\n".join(md_ms) + "\n")


if __name__ == "__main__":
    main()
