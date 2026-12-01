import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from dataset import EmitMultiViewDataset
from models import AgnosticKViewSegmenter
from train import EXPERIMENTS


def compute_auprc(probs: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(-probs)
    y = labels[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1.0 - y)
    rec = tp / max(float(y.sum()), 1.0)
    prec = tp / np.maximum(tp + fp, 1.0)
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    probs_l, labels_l, qa_l, pos_l, px_l, vf_l = [], [], [], [], [], []
    for batch in loader:
        views = [v.to(device, non_blocking=True) for v in batch["views"]]
        vmask = batch["valid_mask"].numpy() > 0.5
        labels = batch["label"].numpy() > 0.5
        qa = batch["qa_mask"].numpy()
        is_pos = batch["is_pos"].numpy()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            probs = torch.sigmoid(model(views)).float().cpu().numpy()
        for b in range(probs.shape[0]):
            vm = vmask[b]
            yv = labels[b][vm].astype(np.float32)
            probs_l.append(probs[b][vm])
            labels_l.append(yv)
            qa_l.append(qa[b][vm])
            pos_l.append(int(is_pos[b]))
            px_l.append(int(yv.sum()))
            vf_l.append(float(vm.mean()))
    return probs_l, labels_l, qa_l, pos_l, px_l, vf_l


def score_predictions(probs_l, labels_l, qa_l, pos_l, px_l, thresh: float, vf_l=None):
    fp_all = np.concatenate(probs_l)
    fy_all = np.concatenate(labels_l)
    fqa = np.concatenate(qa_l)
    pred = (fp_all >= thresh).astype(np.float32)
    tp, fp, fn = float((pred * fy_all).sum()), float((pred * (1 - fy_all)).sum()), float(((1 - pred) * fy_all).sum())

    neg_tot = sum(1 for p in pos_l if p == 0)
    neg_fp = sum(1 for p, pr in zip(pos_l, probs_l) if p == 0 and (pr >= thresh).sum() >= 5)
    hazy = (fqa & (2 | 16)) > 0

    def s_dice(sel):
        if sel.sum() == 0:
            return 0.0
        ps, ys = pred[sel], fy_all[sel]
        t_p, f_p, f_n = float((ps * ys).sum()), float((ps * (1 - ys)).sum()), float(((1 - ps) * ys).sum())
        return (2.0 * t_p) / max(2.0 * t_p + f_p + f_n, 1e-8)

    size_m = {}
    for name, lo, hi in [("very_small_<30px", 1, 30), ("small_<100px", 1, 100), ("med_30_100px", 30, 100), ("large_>=100px", 100, 10**9)]:
        idxs = [i for i, (ip, sz) in enumerate(zip(pos_l, px_l)) if ip == 1 and lo <= sz < hi]
        size_m[f"n_{name}"] = len(idxs)
        if idxs:
            pc = np.concatenate([probs_l[i] for i in idxs]) >= thresh
            yc = np.concatenate([labels_l[i] for i in idxs])
            t_p, f_p, f_n = float((pc * yc).sum()), float((pc * (1 - yc)).sum()), float(((1 - pc) * yc).sum())
            size_m[name] = (2.0 * t_p) / max(2.0 * t_p + f_p + f_n, 1e-8)
        else:
            size_m[name] = 0.0

    return {
        "threshold": thresh,
        "dice": (2.0 * tp) / max(2.0 * tp + fp + fn, 1e-8),
        "iou": tp / max(tp + fp + fn, 1e-8),
        "precision": tp / max(tp + fp, 1e-8),
        "recall": tp / max(tp + fn, 1e-8),
        "auprc": compute_auprc(fp_all, fy_all),
        "hard_neg_fpr": neg_fp / max(neg_tot, 1),
        "clear_dice": s_dice(~hazy),
        "hazy_cirrus_dice": s_dice(hazy),
        "n_pos_total": sum(1 for ip in pos_l if ip == 1),
        "n_zero_pos": sum(1 for ip, sz in zip(pos_l, px_l) if ip == 1 and sz == 0),
        "n_low_valid_50": sum(1 for ip, vf in zip(pos_l, vf_l) if ip == 1 and vf < 0.5) if vf_l is not None else 0,
        **size_m,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stage1_dir = Path("/home/multiview/emit_methane_mvl/stage1")
    split_json = str(stage1_dir / "splits" / "stage1_frozen_split.json")
    rows, full = [], {}

    for exp_name, cfg in EXPERIMENTS.items():
        ckpt_p = stage1_dir / "checkpoints" / f"{exp_name}_best.pt"
        if not ckpt_p.exists():
            continue
        ckpt = torch.load(ckpt_p, map_location=device, weights_only=True)
        model = AgnosticKViewSegmenter(cfg["view_channels"], cfg["fusion_mode"], ckpt["base_ch"], dropout=0.0).to(device)
        model.load_state_dict(ckpt["state_dict"])
        vl = DataLoader(EmitMultiViewDataset(split_json, "val", cfg["view_specs"], False), batch_size=64, num_workers=4)
        tl = DataLoader(EmitMultiViewDataset(split_json, "test", cfg["view_specs"], False), batch_size=64, num_workers=4)

        vp = collect_predictions(model, vl, device)
        best_th, best_vd = 0.5, -1.0
        for th in np.linspace(0.25, 0.75, 11):
            m = score_predictions(*vp[:5], float(th), vp[5])
            if m["dice"] > best_vd:
                best_vd, best_th = m["dice"], float(th)

        tp = collect_predictions(model, tl, device)
        tm = score_predictions(*tp[:5], best_th, tp[5])
        full[exp_name] = tm
        rows.append((exp_name, tm))

    ref = rows[0][1]
    n_sm, n_vs, n_lg = ref["n_small_<100px"], ref["n_very_small_<30px"], ref["n_large_>=100px"]
    md = [
        "# Stage 1 Controlled 9-Way Ablation Results (Held-Out Spatial Test Split)\n",
        f"*(Size slices computed on **actual valid positive pixels** inside each 96×96 tile; {ref['n_zero_pos']}/{ref['n_pos_total']} positive test crops have 0 valid plume pixels after swath masking and are excluded from size buckets.)*\n",
        f"| Model | Thresh | Test Dice | Test IoU | Precision | Recall | AUPRC | Hard-Neg FPR | Clear | Cirrus/Haze | Small (`<100px`, n={n_sm}) | Very Small (`<30px`, n={n_vs}) | Large (`>=100px`, n={n_lg}) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, m in rows:
        md.append(
            f"| **{name}** | {m['threshold']:.2f} | {m['dice']:.4f} | {m['iou']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['auprc']:.4f} | "
            f"{m['hard_neg_fpr']*100:.1f}% | {m['clear_dice']:.4f} | {m['hazy_cirrus_dice']:.4f} | {m['small_<100px']:.4f} | {m['very_small_<30px']:.4f} | {m['large_>=100px']:.4f} |"
        )
    out = "\n".join(md)
    print("\n" + out + "\n")
    (stage1_dir / "results" / "ablation_summary.md").write_text(out)
    (stage1_dir / "results" / "ablation_results.json").write_text(json.dumps(full, indent=2))


if __name__ == "__main__":
    main()
