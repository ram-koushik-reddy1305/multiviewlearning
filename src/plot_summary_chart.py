import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def main():
    s1 = Path("/home/multiview/emit_methane_mvl/stage1")
    rd = s1 / "results"
    ab = json.loads((rd / "ablation_results.json").read_text())
    tb = json.loads((rd / "threshold_baseline.json").read_text())
    op, oc = str(int(tb["val_optimal_threshold_ppm_m"])), str(int(tb["val_optimal_cc5_threshold_ppm_m"]))
    bp, bc = tb["test"][op], tb["test_cc5"][oc]

    entries = [
        (f"CH4ENH > {op}\n(Pixel Threshold)", bp["dice"], bp["precision"], bp["recall"], "#64748b"),
        (f"CH4ENH > {oc}\n(8-CC >= 5px)", bc["dice"], bc["precision"], bc["recall"], "#475569"),
        ("v1_rgb\n(RGB+NIR)", ab["v1_rgb"]["dice"], ab["v1_rgb"]["precision"], ab["v1_rgb"]["recall"], "#94a3b8"),
        ("v2_swir\n(24-Band SWIR)", ab["v2_swir"]["dice"], ab["v2_swir"]["precision"], ab["v2_swir"]["recall"], "#94a3b8"),
        ("mv_rgb_swir\n(RGB+SWIR)", ab["mv_rgb_swir"]["dice"], ab["mv_rgb_swir"]["precision"], ab["mv_rgb_swir"]["recall"], "#cbd5e1"),
        ("v3_phys_ch4\n(CH4ENH Only)", ab["v3_phys_ch4"]["dice"], ab["v3_phys_ch4"]["precision"], ab["v3_phys_ch4"]["recall"], "#3b82f6"),
        ("v3_phys_full\n(CH4ENH+DiffMF)", ab["v3_phys_full"]["dice"], ab["v3_phys_full"]["precision"], ab["v3_phys_full"]["recall"], "#1d4ed8"),
        ("mv_early\n(3-View Early)", ab["mv_early"]["dice"], ab["mv_early"]["precision"], ab["mv_early"]["recall"], "#f59e0b"),
        ("mv_late\n(3-View Late)", ab["mv_late"]["dice"], ab["mv_late"]["precision"], ab["mv_late"]["recall"], "#d97706"),
        ("mv_rgb_phys\n(RGB+Physics)", ab["mv_rgb_phys"]["dice"], ab["mv_rgb_phys"]["precision"], ab["mv_rgb_phys"]["recall"], "#10b981"),
        ("mv_swir_phys\n(SWIR+Physics)", ab["mv_swir_phys"]["dice"], ab["mv_swir_phys"]["precision"], ab["mv_swir_phys"]["recall"], "#047857"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.5), dpi=200, gridspec_kw={"width_ratios": [1.3, 1.05]})
    yp = np.arange(len(entries))
    bars = ax1.barh(yp, [e[1] for e in entries], color=[e[4] for e in entries], height=0.68, edgecolor="#1e293b", linewidth=0.5)
    ax1.set_yticks(yp); ax1.set_yticklabels([e[0] for e in entries], fontsize=8.2, fontweight="bold")
    ax1.set_xlim(0.0, 0.89); ax1.set_xlabel("Held-Out Spatial Test Pixel Dice", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. Test Dice Across Non-ML Baselines & All 9 ML Configurations", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.35); ax1.axvline(bc["dice"], color="#334155", linestyle="--", linewidth=1.1)
    for bar, e in zip(bars, entries):
        ax1.text(e[1] + 0.012, bar.get_y() + bar.get_height() / 2, f"{e[1]:.4f}", va="center", fontsize=8.0, fontweight="bold", color="#0f172a")
    ax1.legend(handles=[
        Patch(facecolor="#475569", edgecolor="#1e293b", label="Non-ML Threshold Baselines"),
        Patch(facecolor="#94a3b8", edgecolor="#1e293b", label="Raw Radiance Only"),
        Patch(facecolor="#2563eb", edgecolor="#1e293b", label="Single-View Physics"),
        Patch(facecolor="#d97706", edgecolor="#1e293b", label="3-View Un-Gated Fusion"),
        Patch(facecolor="#059669", edgecolor="#1e293b", label="2-View Physics-Guided Fusion"),
    ], fontsize=7.5, loc="lower right")

    # Clean non-overlapping absolute label coordinates with subtle leader lines
    pos_map = {
        "mv_swir_phys": (0.60, 0.91),
        "mv_rgb_phys":  (0.35, 0.86),
        "mv_early":     (0.35, 0.79),
        "mv_late":      (0.35, 0.72),
        "v3_phys_full": (0.40, 0.64),
        "v3_phys_ch4":  (0.45, 0.56),
        "CC>=5px":      (0.46, 0.39),
        "v2_swir":      (0.46, 0.33),
        "mv_rgb_swir":  (0.46, 0.27),
        "v1_rgb":       (0.46, 0.21),
        "Pix-Thresh":   (0.50, 0.165),
    }
    for name, d, prec, rec, col in entries:
        sh = name.split("\n")[0]
        if "CH4ENH" in sh:
            sh = "CC>=5px" if "8-CC" in name else "Pix-Thresh"
        ax2.scatter(rec, prec, s=85, color=col, edgecolors="#0f172a", linewidth=0.85, zorder=4)
        tx, ty = pos_map[sh]
        ax2.annotate(
            f"{sh} ({prec:.2f}/{rec:.2f})", xy=(rec, prec), xytext=(tx, ty),
            fontsize=7.2, fontweight="bold", color="#1e293b",
            arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.75, shrinkA=1, shrinkB=4),
            zorder=5,
        )

    rg = np.linspace(0.15, 0.98, 200)
    for iso in [0.50, 0.65, 0.75, 0.80]:
        pg = (iso * rg) / np.maximum(2 * rg - iso, 1e-4)
        v = (pg > 0) & (pg <= 1.0)
        ax2.plot(rg[v], pg[v], linestyle=":", color="#94a3b8", linewidth=0.9)
        if v.any():
            il = np.where(v)[0][-1]
            ax2.text(rg[il] - 0.06, min(pg[il] + 0.01, 0.96), f"Dice={iso:.2f}", fontsize=6.7, color="#64748b")
    ax2.set_xlim(0.20, 0.98); ax2.set_ylim(0.14, 0.98)
    ax2.set_xlabel("Pixel Recall (Sensitivity)", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Pixel Precision (Purity)", fontsize=9.5, fontweight="bold")
    ax2.set_title("B. Precision–Recall Tradeoff Across Configurations (Exact JSON Values)", fontsize=10.2, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(rd / "figures" / "6_ablation_summary_chart.png", bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    print("Updated 6_ablation_summary_chart.png")


if __name__ == "__main__":
    main()
