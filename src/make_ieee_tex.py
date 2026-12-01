import json, zipfile
from pathlib import Path
import numpy as np


def esc(s: str) -> str:
    out = str(s).replace("\\", "TMPBSLASH")
    for a, b in [("{", r"\{"), ("}", r"\}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_")]:
        out = out.replace(a, b)
    out = out.replace("~", r"\textasciitilde{}").replace("^", r"\textasciicircum{}").replace("TMPBSLASH", r"\textbackslash{}")
    for a, b in [("±", r"$\pm$"), ("σ", r"$\sigma$"), ("×", r"$\times$"), ("≥", r"$\ge$"), ("≤", r"$\le$"),
                 (">=", r"$\ge$"), ("<=", r"$\le$"), ("<", r"$<$"), (">", r"$>$"), ("·", r"$\cdot$"),
                 ("→", r"$\rightarrow$"), ("≈", r"$\approx$"), ("°", r"$^\circ$")]:
        out = out.replace(a, b)
    return out


def ms(entry, k, pct=False):
    v = [x[k] * (100.0 if pct else 1.0) for x in entry["seeds"].values()]
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)


def build_tex():
    s1 = Path("/home/multiview/emit_methane_mvl/stage1")
    rd, fd = s1 / "results", s1 / "results" / "figures"
    ab = json.loads((rd / "ablation_results.json").read_text())
    tb = json.loads((rd / "threshold_baseline.json").read_text())
    tf = json.loads((rd / "transformer_results.json").read_text())
    mseed = json.loads((rd / "multiseed_results.json").read_text())
    st = json.loads((rd / "stress_test.json").read_text())
    sk = json.loads((rd / "skewness_audit.json").read_text())
    fails = json.loads((rd / "failure_cases.json").read_text())

    op, oc = str(int(tb["val_optimal_threshold_ppm_m"])), str(int(tb["val_optimal_cc5_threshold_ppm_m"]))
    bp, bc = tb["test"][op], tb["test_cc5"][oc]
    n_sm, n_vs, n_lg = ab["v3_phys_full"]["n_small_<100px"], ab["v3_phys_full"]["n_very_small_<30px"], ab["v3_phys_full"]["n_large_>=100px"]

    cpd, cpds = ms(mseed["cnn_v3_phys_full"], "dice"); cpf, cpfs = ms(mseed["cnn_v3_phys_full"], "hard_neg_fpr", True)
    csd, csds = ms(mseed["cnn_mv_swir_phys"], "dice")
    cld, clds = ms(mseed["cnn_mv_late"], "dice"); clf, clfs = ms(mseed["cnn_mv_late"], "hard_neg_fpr", True)
    vpd, vpds = ms(mseed["transformer_v3_phys_full"], "dice"); vpf, vpfs = ms(mseed["transformer_v3_phys_full"], "hard_neg_fpr", True)

    dist_rows = "\n".join(
        f"{r['split']} & {r['n_pos']*2:,} ({r['n_pos']:,}/{r['n_pos']:,}) & {r['n_groups']} & {r['med_px']:.0f} & {r['p90_px']:.0f} & {r['haze_pct']:.1f}\\% & {r['zero_px']} \\\\"
        for r in sk["dist"]
    )
    order = ["v1_rgb", "v2_swir", "v3_phys_ch4", "v3_phys_full", "mv_rgb_phys", "mv_swir_phys", "mv_rgb_swir", "mv_early", "mv_late"]
    bl_rows = (
        f"\\texttt{{CH4ENH}} $>$ {op} (Pixel) & --- & {bp['dice']:.4f} & {bp['iou']:.4f} & {bp['precision']:.4f} & {bp['recall']:.4f} & --- & {bp['hard_neg_fpr']*100:.1f}\\% & {bp['hazy_cirrus_dice']:.4f} & {bp['small_<100px']:.4f} \\\\\n"
        f"\\texttt{{CH4ENH}} $>$ {oc} (8-CC$\\ge$5) & --- & {bc['dice']:.4f} & {bc['iou']:.4f} & {bc['precision']:.4f} & {bc['recall']:.4f} & --- & {bc['hard_neg_fpr']*100:.1f}\\% & {bc['hazy_cirrus_dice']:.4f} & {bc['small_<100px']:.4f} \\\\\n\\midrule\n"
    )
    ab_rows = bl_rows + "\n".join(
        f"\\texttt{{{esc(k)}}} & {ab[k]['threshold']:.2f} & {ab[k]['dice']:.4f} & {ab[k]['iou']:.4f} & {ab[k]['precision']:.4f} & "
        f"{ab[k]['recall']:.4f} & {ab[k]['auprc']:.4f} & {ab[k]['hard_neg_fpr']*100:.1f}\\% & {ab[k]['hazy_cirrus_dice']:.4f} & {ab[k]['small_<100px']:.4f} \\\\"
        for k in order
    )
    bb_rows = "\n".join(
        f"\\texttt{{{esc(e)}}} & {bn} & {src['dice']:.4f} & {src['precision']:.4f} & {src['recall']:.4f} & {src['hard_neg_fpr']*100:.1f}\\% & {src['hazy_cirrus_dice']:.4f} & {src['small_<100px']:.4f} \\\\"
        for e in ["v3_phys_full", "mv_swir_phys", "mv_early", "mv_late"]
        for bn, src in [("CNN", ab[e]), ("Mix-ViT", tf[e])]
    )
    ms_rows = "\n".join(
        f"\\texttt{{{esc(info['exp'])}}} & {'CNN' if 'CNN' in info['label'] else 'Mix-ViT'} & "
        f"{ms(info,'dice')[0]:.4f} $\\pm$ {ms(info,'dice')[1]:.4f} & "
        f"{ms(info,'hard_neg_fpr',True)[0]:.1f}\\% $\\pm$ {ms(info,'hard_neg_fpr',True)[1]:.1f}\\% & "
        f"{ms(info,'small_<100px')[0]:.4f} \\\\"
        for info in mseed.values()
    )
    sk_rows = "\n".join(
        f"{esc(r['model'].replace(' (Mix-ViT)', ' ViT'))} & {r['micro_all']:.4f} & {r['no_top5pct']:.4f} & {r['patch_med']:.4f} & {r['g1_dice']:.4f} & {r['g23_dice']:.4f} & {r['g4p_dice']:.4f} \\\\"
        for r in sk["models"]
    )
    sc_lbls = [("Clean (All 3 Views)", "clean"), ("Drop Physics", "drop_physics"), ("Drop SWIR", "drop_swir"),
               ("Drop RGB", "drop_rgb"), ("Noisy Physics ($\\sigma$=1.5)", "noisy_physics"), ("Noisy Optical ($\\sigma$=1.5)", "noisy_optical")]
    st_rows = "\n".join(
        f"\\texttt{{{esc(mn)}}} & {lb} & {st[mn][sk_k]['dice']:.4f} & {st[mn][sk_k]['hard_neg_fpr']*100:.1f}\\% & {st[mn][sk_k]['small_<100px']:.4f} \\\\"
        for mn in ["mv_early", "mv_late"] for lb, sk_k in sc_lbls
    )
    fail_items = "\n".join(f"\\item \\textbf{{{esc(x['category'])}}} (\\texttt{{{esc(x['id'])}}}): {esc(x['explanation'])}" for x in fails)

    tex = r"""\documentclass[conference]{IEEEtran}
\usepackage{cite,amsmath,amssymb,graphicx,booktabs}
\begin{document}
\title{Physics-Guided Tri-View Learning for Spaceborne Methane Plume Segmentation on NASA EMIT: Stage 1 Benchmark and Failure Diagnostics}
\author{\IEEEauthorblockN{Palugulla Ram Koushik Reddy\\BT2024241}
\IEEEauthorblockA{International Institute of\\Information Technology Bangalore}
\and
\IEEEauthorblockN{Parth Avinash Jade\\BT2024034}
\IEEEauthorblockA{International Institute of\\Information Technology Bangalore}
\and
\IEEEauthorblockN{Vadiyala Sohan Reddy\\BT2024112}
\IEEEauthorblockA{International Institute of\\Information Technology Bangalore}}
\maketitle

\begin{abstract}
Detecting point-source methane ($\text{CH}_4$) plumes from spaceborne imaging spectrometers is challenged by high-albedo surface confusers, atmospheric cirrus attenuation, and severe class imbalance. We present Stage 1 of a domain-agnostic $K$-view segmentation framework (\texttt{AgnosticKViewSegmenter}) evaluated on a leak-free 5,734-patch NASA EMIT V002/V003 spatial-cluster benchmark. Across controlled 9-way view ablations, CNN vs.\ Hierarchical Vision Transformer (Mix-ViT) comparisons, zero-shot corruption stress tests, 3-seed stability runs, and a skewness audit, neural models decisively surpass operational 8-connected-component matched-filter thresholding (<<BC_DICE>> Dice, <<BC_FPR>>\% FPR), reaching <<CSD>> $\pm$ <<CSDS>> (CNN \texttt{mv\_swir\_phys}) and <<VPD>> $\pm$ <<VPDS>> (Mix-ViT). Multi-seed, qualitative, and skewness diagnostics demonstrate that un-gated 3-view late fusion (<<CLD>> $\pm$ <<CLDS>> Dice, <<CLF>>\% $\pm$ <<CLFS>>\% FPR) fails to outperform single-view physics retrievals, dilutes small plumes, and collapses when anchor views drop, motivating Spatial Reliability-Gated Cross-View Fusion for Stage 2.
\end{abstract}

\begin{IEEEkeywords}
Methane plume segmentation, NASA EMIT, hyperspectral remote sensing, multi-view learning, Vision Transformer.
\end{IEEEkeywords}

\section{Introduction}
Point-source methane ($\text{CH}_4$) super-emitters across oil and gas basins, coal mines, and landfills account for a disproportionate share of anthropogenic radiative forcing. Spaceborne imaging spectrometers such as NASA's Earth Surface Mineral Dust Source Investigation (EMIT) map contiguous visible-to-shortwave infrared (380--2500\,nm) radiance at 60\,m spatial resolution, enabling global plume attribution \cite{emit,diffmf}. Yet operational plume segmentation remains difficult for three physical reasons: (i) bright desert soils, limestone, solar arrays, and metallic roofs mimic $\text{CH}_4$ absorption features in the 2150--2450\,nm short-wave infrared (SWIR) window; (ii) thin cirrus clouds and aerosols attenuate column radiance; and (iii) compact nascent plumes occupy fewer than 100 pixels inside a $96\times 96$ tile.

Classical operational pipelines threshold matched-filter concentration enhancements (\texttt{CH4ENH}), incurring extreme false-positive rates (FPR) over bright terrain. Conversely, naive neural multi-view fusion concatenates or averages heterogeneous sensor representations uniformly across space, allowing noisy radiance channels to dilute weak plumes and failing catastrophically if an input modality degrades. Stage 1 makes four contributions:
\begin{enumerate}
\item \textbf{Leak-Free Spatial-Cluster Benchmark:} A 5,734-patch NASA EMIT dataset partitioned via $0.5^\circ$ ($\approx 55$\,km) Union-Find clustering with 100\% V003 \texttt{DiffMF} coverage and same-granule hard negatives.
\item \textbf{Domain-Agnostic $K$-View Architecture:} \texttt{AgnosticKViewSegmenter}, supporting arbitrary view sets across Res-UNet (CNN) and Hierarchical Vision Transformer (Mix-ViT) backbones.
\item \textbf{Multi-Seed \& Skewness Verification:} Rigorous evaluation across 3 random seeds, pixel-wise vs.\ 8-connected-component non-ML baselines, and dominance/cluster-density stress checks.
\item \textbf{Quantitative \& Visual Failure Taxonomy:} Six concrete failure modes and zero-shot view-dropout diagnostics that directly specify Stage 2 reliability gating.
\end{enumerate}

\section{Dataset, Leak-Free Splits, and Methodology}
\subsection{Tri-View Representation and Same-Scene Hard Negatives}
Each $96\times 96$ ($5.76\times 5.76$\,km) tile pairs three co-registered physical views derived from NASA EMIT L1B radiance and L2B methane products:
\begin{itemize}
\item \textbf{View 1 (\texttt{view\_rgb}, 4 channels):} Calibrated VNIR RGB bands plus near-infrared (NIR) reflectance, capturing high-contrast surface morphology, urban structures, water boundaries, and cloud shadows.
\item \textbf{View 2 (\texttt{view\_swir}, 24 channels):} Contiguous calibrated SWIR radiance bands spanning the 2150--2450\,nm methane absorption doublet, preserving raw spectral shape and atmospheric continuum cues.
\item \textbf{View 3 (\texttt{view\_physics}, 3 channels):} Physics-based column enhancement (\texttt{CH4ENH}) paired with NASA V003 cluster-tuned \texttt{DiffMF} retrievals \cite{diffmf}, isolating narrow-band $\text{CH}_4$ absorption residuals while suppressing background mineral clutter.
\end{itemize}
To prevent models from exploiting scene-level background shortcuts, every verified positive plume tile is paired with a same-scene hard negative sampled from an emission-free region of the exact same EMIT granule.

\subsection{Union-Find Spatial Clustering and Patch Hygiene Audit}
Repeated EMIT overpasses frequently re-image active oil and gas basins (e.g., Permian, Turkmenistan). Random patch or scene splitting leaks identical terrain across train and test sets. We construct a spatial adjacency graph linking all granules whose centroids lie within $0.5^\circ$ ($\approx 55$\,km) and extract connected components via Union-Find. Clusters are partitioned into train (4,014 patches), validation (860 patches), and test (860 patches) splits with zero geographic overlap (Table~\ref{tab:splits}). Per-channel mean and standard deviation are computed strictly over valid train swath pixels.

Patch-level hygiene auditing over actual valid swath pixels ($(y>0)\wedge M$) revealed that 4/430 test (11/430 val) positive crops contain zero valid plume pixels due to swath-edge truncation. Rather than discarding difficult edge tiles, all 430 positive crops are retained in overall split metrics and excluded only from positive plume-area slices: Small ($<100$\,px, $n=<<N_SM>>$), Very Small ($<30$\,px, $n=<<N_VS>>$), and Large ($\ge 100$\,px, $n=<<N_LG>>$).

\begin{table}[t]
\centering
\caption{Leak-Free Spatial-Cluster Dataset Partition \& Hygiene Audit}
\label{tab:splits}
\scriptsize
\setlength{\tabcolsep}{3.2pt}
\begin{tabular}{lcccccc}
\toprule
Split & Patches (Pos/Neg) & Scenes & Med px & p90 px & Haze & 0-px \\
\midrule
<<DIST_ROWS>>
\bottomrule
\end{tabular}
\end{table}

\subsection{Agnostic $K$-View Architecture and Training Protocol}
\texttt{AgnosticKViewSegmenter} accepts any list of input channel counts $[C_1,\dots,C_K]$ with zero domain hardcoding. Each view $k$ passes through a dedicated stem convolution into a shared feature width before entering either a 4-scale Res-UNet (\texttt{cnn}) or a 4-stage spatial-reduction Hierarchical Vision Transformer (\texttt{transformer}, Mix-ViT \cite{segformer}). We evaluate three fusion regimes: (i) single-view ($K=1$); (ii) \emph{early fusion}, concatenating projected view stems at full resolution; and (iii) \emph{multi-scale late fusion}, running independent per-view encoders and fusing multi-scale feature pyramids $\{\mathbf{F}_k^{(s)}\}_{k=1}^K$ via $1\times 1$ projection convolutions prior to a shared U-Net decoder.

All models train for 30 epochs (batch size 64, AdamW, $\text{lr}=1\times 10^{-3}$, weight decay $10^{-4}$, cosine decay to $\eta_{\min}=1\times 10^{-5}$, BF16 mixed precision) under a swath-masked composite objective:
\begin{equation}
\mathcal{L}(\hat{p}, y, M) = 0.5\,\mathcal{L}_{\text{BCE}}(\hat{p}, y; M) + 0.5\left(1 - \frac{2\sum M\hat{p}y + 1}{\sum M\hat{p} + \sum My + 1}\right),
\end{equation}
where $M \in \{0,1\}^{H\times W}$ masks invalid off-swath padding. Decision thresholds are calibrated on validation Dice over $[0.25, 0.75]$ and frozen prior to test evaluation. Hard-negative FPR is defined as the fraction of negative test tiles with $\ge 5$ false-positive pixels.

\section{Experimental Results and Analysis}
\subsection{Non-ML Threshold Baselines and 9-Way View Ablation}
Table~\ref{tab:ablation} and Fig.~\ref{fig:summary} benchmark classical matched-filter thresholding against all 9 neural configurations on the held-out spatial test split. Direct pixel-wise thresholding (\texttt{CH4ENH} $>$ <<OP_TH>>\,ppm$\cdot$m) reaches only <<BP_DICE>> Dice with a <<BP_FPR>>\% Hard-Neg FPR. Applying operational 8-connected-component area filtering ($\ge 5$\,px) removes isolated sensor speckle and improves Dice to <<BC_DICE>>, yet still triggers false alarms on <<BC_FPR>>\% of hard-negative scenes.

Among neural models, raw optical (\texttt{v1\_rgb}: 0.2911) and 24-band SWIR (\texttt{v2\_swir}: 0.3198) fail alone because background mineral variability overwhelms weak $\text{CH}_4$ absorption. Conversely, single-view physics (\texttt{v3\_phys\_ch4}) jumps to 0.7476 Dice, and adding V003 \texttt{DiffMF} (\texttt{v3\_phys\_full}) boosts Dice to 0.7640 while cutting FPR by 35\% relative (14.0\% $\rightarrow$ 9.1\%) and raising small-plume ($<100$\,px) Dice from 0.3616 to 0.4350. Pairwise \texttt{mv\_swir\_phys} achieves the highest CNN Dice (0.7730), precision (0.7751), and AUPRC (0.8469), whereas un-gated tri-view \texttt{mv\_late} reduces small-plume Dice from 0.4350 to 0.4002.

\begin{table*}[t]
\centering
\caption{Non-ML Threshold Baselines \& Controlled 9-Way View Ablation on Held-Out Spatial Test Split (CNN Res-UNet)}
\label{tab:ablation}
\scriptsize
\begin{tabular}{lccccccccc}
\toprule
Model / Rule & Th & Dice & IoU & Prec & Rec & AUPRC & Neg FPR & Cirrus & $<$100px ($n$=<<N_SM>>) \\
\midrule
<<AB_ROWS>>
\bottomrule
\end{tabular}
\end{table*}

\begin{figure*}[t]
\centering
\includegraphics[width=0.94\textwidth]{figures/6_ablation_summary_chart.png}
\caption{(A) Held-out spatial test pixel Dice across non-ML threshold baselines and all 9 ML configurations. (B) Precision--Recall tradeoff with iso-Dice contours.}
\label{fig:summary}
\end{figure*}

\subsection{Cross-Backbone Generalization: CNN vs.\ Mix-ViT}
Table~\ref{tab:backbone} compares CNN (Res-UNet) against Hierarchical Mix-ViT across four configurations. On single-view physics (\texttt{v3\_phys\_full}), Mix-ViT's self-attention captures long-range plume dispersion tails, outperforming CNN on overall Dice (0.7757 vs.\ 0.7640), cirrus Dice (0.7485 vs.\ 0.7228), and small-plume Dice (0.4837 vs.\ 0.4350), though at a higher Hard-Neg FPR (15.8\% vs.\ 9.1\%). However, under un-gated multi-view fusion (\texttt{mv\_swir\_phys} and \texttt{mv\_late}), Mix-ViT drops from 0.7757 to <<TF_LATE_DICE>> Dice because un-gated cross-view token mixing disrupts spatial attention over weak plumes.

\begin{table}[t]
\centering
\caption{Cross-Backbone Generalization: CNN vs.\ Mix-ViT (Seed 42)}
\label{tab:backbone}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llcccccc}
\toprule
Config & Backbone & Dice & Prec & Rec & FPR & Cirrus & $<$100px \\
\midrule
<<BB_ROWS>>
\bottomrule
\end{tabular}
\end{table}

\subsection{Multi-Seed Stability and Skewness Verification}
To ensure findings are not artifacts of a single initialization or split skew, we trained key configurations across three random seeds (42, 123, 999) (Table~\ref{tab:multiseed}). Although Seed 42 showed a 7.4\% FPR for \texttt{mv\_late}, 3-seed evaluation proves that un-gated \texttt{mv\_late} (<<CLD>> $\pm$ <<CLDS>> Dice, <<CLF>>\% $\pm$ <<CLFS>>\% FPR) does \emph{not} outperform single-view \texttt{v3\_phys\_full} (<<CPD>> $\pm$ <<CPDS>> Dice, <<CPF>>\% $\pm$ <<CPFS>>\% FPR). Pairwise \texttt{mv\_swir\_phys} achieves the strongest CNN mean Dice (<<CSD>> $\pm$ <<CSDS>>) with $8\times$ lower run-to-run variance ($\pm$<<CSDS>>), while Mix-ViT leads overall Dice across every seed (<<VPD>> $\pm$ <<VPDS>>). Fig.~\ref{fig:curves} confirms smooth 30-epoch convergence (validation curves are evaluated at fixed $\text{th}=0.50$ prior to threshold tuning and reflect val's higher count of 0-plume crops).

We further audited test metrics against plume-size and cluster-density skew (Table~\ref{tab:skew}). Per-patch median Dice (0.7755--0.7789) exceeds micro Dice, removing the top 5\% largest plumes shifts Dice by only $\sim$0.032 without altering model rankings, and isolated single-plume scenes ($n$=242) outperform dense multi-plume scenes ($n$=44)—verifying zero skew inflation.

\begin{table}[t]
\centering
\caption{3-Seed Stability (Mean $\pm$ SD, Seeds 42, 123, 999)}
\label{tab:multiseed}
\scriptsize
\setlength{\tabcolsep}{3.2pt}
\begin{tabular}{llccc}
\toprule
Config & Backbone & Test Dice & Neg FPR & $<$100px \\
\midrule
<<MS_ROWS>>
\bottomrule
\end{tabular}
\end{table}

\begin{table}[t]
\centering
\caption{Skewness \& Dominance Stress Audit on Test Split}
\label{tab:skew}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccccc}
\toprule
Model & All & Excl.5\% & Med & Sz=1 & Sz=2--3 & Sz=4+ \\
\midrule
<<SK_ROWS>>
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{figures/4_training_curves.png}
\caption{30-epoch training loss convergence and fixed-threshold (0.50) validation Dice progression across top configurations.}
\label{fig:curves}
\end{figure}

\section{Stress Tests, Qualitative Tradeoffs, and Failure Diagnostics}
Table~\ref{tab:stress} evaluates zero-shot robustness without retraining. Dropping \texttt{view\_physics} collapses both \texttt{mv\_early} (0.0117) and \texttt{mv\_late} (0.0052), confirming over-reliance on the physics anchor. Under $\sigma=1.5$ optical noise, \texttt{mv\_late} isolates channel corruption far better than \texttt{mv\_early} (6.0\% vs.\ 37.7\% FPR).

Figs.~\ref{fig:fp}--\ref{fig:haze} illustrate the exact qualitative tradeoff of un-gated fusion: multi-view context vetoes bright terrain false positives (Fig.~\ref{fig:fp}}) and recovers cirrus-attenuated plumes (Fig.~\ref{fig:haze}), yet dilutes compact $<100$\,px plumes where optical channels lack plume signal (Fig.~\ref{fig:small}). Systematic test inspection (Fig.~\ref{fig:fail}) isolates six recurring failure categories:
\begin{itemize}
<<FAIL_ITEMS>>
\end{itemize}

\begin{table}[t]
\centering
\caption{Zero-Shot Missing-View \& Sensor Noise Stress Test}
\label{tab:stress}
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{llccc}
\toprule
Model & Test Condition & Dice & Neg FPR & $<$100px \\
\midrule
<<ST_ROWS>>
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{figures/1_fp_suppression.png}
\caption{Hard-negative false-positive suppression: tri-view \texttt{mv\_late} vetoes bright surface confusers triggered in single-view \texttt{v3\_phys\_full}.}
\label{fig:fp}
\end{figure}

\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{figures/2_small_plume_dilution.png}
\caption{Small-plume ($<$100\,px) dilution in un-gated late fusion (\texttt{mv\_late} vs.\ \texttt{v3\_phys\_full}), motivating spatial reliability gating in Stage 2.}
\label{fig:small}
\end{figure}

\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{figures/3_cirrus_haze_robustness.png}
\caption{Cirrus/haze plume recovery: multi-view spectral context restores plume extent under thin atmospheric attenuation.}
\label{fig:haze}
\end{figure}

\begin{figure*}[t]
\centering
\includegraphics[height=0.68\textheight,keepaspectratio]{figures/5_failure_analysis.png}
\caption{Six-case systematic failure diagnostics on the held-out spatial test split covering surface confusers, matched-filter clutter, sub-30\,px plumes, low-SNR tails, cirrus attenuation, and swath-edge truncation.}
\label{fig:fail}
\end{figure*}

\section{Limitations and Stage 2 Blueprint}
Greedy largest-first cluster assignment placed denser multi-scene basins into train (mean 2.23 plumes/scene, max 34) than test (mean 1.37, max 10). Stage 2 will address all Stage 1 bottlenecks through three concrete upgrades on the full $\sim$12.4k patch archive:
\begin{enumerate}
\item \textbf{Stratified Cluster-Size Balancing:} Enforcing matched cluster-size distributions across train, validation, and test splits.
\item \textbf{Spatial Reliability-Gated Cross-View Fusion:} Replacing static $1\times 1$ fusion in \texttt{AgnosticKViewSegmenter} with learned per-view spatial confidence gates $\mathbf{G}_k(x,y) \in [0,1]$ conditioned on local SNR, surface albedo, and QA flags, combining Mix-ViT plume recall with calibrated false-positive suppression.
\item \textbf{Modality-Dropout Training:} Randomly zeroing individual views during training so multi-view models degrade gracefully when any sensor view is missing or noisy.
\end{enumerate}

\begin{thebibliography}{3}
\bibitem{emit} R. O. Green et al., ``The Earth Surface Mineral Dust Source Investigation: An Earth Science Imaging Spectroscopy Mission,'' in \emph{Proc.\ IEEE Aerospace Conf.}, 2020.
\bibitem{diffmf} A. K. Thorpe et al., ``Attribution of individual methane and carbon dioxide emission sources using EMIT observations from space,'' \emph{Science Advances}, vol.\ 9, no.\ 46, 2023.
\bibitem{segformer} E. Xie et al., ``SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers,'' in \emph{NeurIPS}, 2021.
\end{thebibliography}
\end{document}
"""
    repl = {
        "<<BC_DICE>>": f"{bc['dice']:.4f}", "<<BC_FPR>>": f"{bc['hard_neg_fpr']*100:.1f}",
        "<<BP_DICE>>": f"{bp['dice']:.4f}", "<<BP_FPR>>": f"{bp['hard_neg_fpr']*100:.1f}",
        "<<OP_TH>>": op, "<<CSD>>": f"{csd:.4f}", "<<CSDS>>": f"{csds:.4f}",
        "<<VPD>>": f"{vpd:.4f}", "<<VPDS>>": f"{vpds:.4f}", "<<VPF>>": f"{vpf:.1f}", "<<VPFS>>": f"{vpfs:.1f}",
        "<<CLD>>": f"{cld:.4f}", "<<CLDS>>": f"{clds:.4f}", "<<CLF>>": f"{clf:.1f}", "<<CLFS>>": f"{clfs:.1f}",
        "<<CPD>>": f"{cpd:.4f}", "<<CPDS>>": f"{cpds:.4f}", "<<CPF>>": f"{cpf:.1f}", "<<CPFS>>": f"{cpfs:.1f}",
        "<<TF_LATE_DICE>>": f"{tf['mv_late']['dice']:.4f}",
        "<<N_SM>>": str(n_sm), "<<N_VS>>": str(n_vs), "<<N_LG>>": str(n_lg),
        "<<DIST_ROWS>>": dist_rows, "<<AB_ROWS>>": ab_rows, "<<BB_ROWS>>": bb_rows,
        "<<MS_ROWS>>": ms_rows, "<<SK_ROWS>>": sk_rows, "<<ST_ROWS>>": st_rows, "<<FAIL_ITEMS>>": fail_items,
    }
    for k, v in repl.items():
        tex = tex.replace(k, v)
    assert "<<" not in tex, "Unreplaced token found!"

    tex_path = rd / "IEEE_Stage1_Report.tex"
    tex_path.write_text(tex)
    zip_path = rd / "IEEE_Stage1_Overleaf.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(tex_path, "main.tex")
        for fp in sorted(fd.glob("*.png")):
            zf.write(fp, f"figures/{fp.name}")
    print(f"Built Overleaf LaTeX bundle -> {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_tex()
