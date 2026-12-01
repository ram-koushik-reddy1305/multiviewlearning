# Stage 1 Final Technical Report: EMIT Methane Plume Multi-View Segmentation

# Classical Non-ML Literature Baseline: Direct `CH4ENH` Thresholding (Pixel-Wise & 8-CC Filtered)

*(Val-optimal cutoffs: pixel-wise **`CH4ENH > 500 ppm·m`**; operational 8-CC `>= 5 px`: **`CH4ENH > 500 ppm·m`**.)*

| Rule | Filtering | Test Dice | Test IoU | Precision | Recall | Hard-Neg FPR | Clear | Cirrus/Haze | Small (`<100px`, n=53) | Very Small (`<30px`, n=7) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CH4ENH > 200 ppm·m` | Pixel-wise (none) | 0.2056 | 0.1146 | 0.1197 | 0.7273 | 99.8% | 0.2116 | 0.1781 | 0.0461 | 0.0227 |
| `CH4ENH > 500 ppm·m` *(Val-Opt)* | Pixel-wise (none) | 0.2705 | 0.1564 | 0.2003 | 0.4168 | 97.9% | 0.2806 | 0.2254 | 0.0869 | 0.0476 |
| `CH4ENH > 1000 ppm·m` | Pixel-wise (none) | 0.2241 | 0.1262 | 0.4354 | 0.1509 | 66.5% | 0.2300 | 0.1959 | 0.1515 | 0.0565 |
| `CH4ENH > 1500 ppm·m` | Pixel-wise (none) | 0.1106 | 0.0585 | 0.6762 | 0.0602 | 24.4% | 0.1121 | 0.1029 | 0.1120 | 0.0488 |
| `CH4ENH > 500 ppm·m` *(Val-Opt)* | 8-CC Area `>= 5 px` | 0.3499 | 0.2120 | 0.3315 | 0.3704 | 85.8% | 0.3621 | 0.2934 | 0.1487 | 0.0840 |

---

# Stage 1 Controlled 9-Way Ablation Results (Held-Out Spatial Test Split)

*(Size slices computed on **actual valid positive pixels** inside each 96×96 tile; 4/430 positive test crops have 0 valid plume pixels after swath masking and are excluded from size buckets.)*

| Model | Thresh | Test Dice | Test IoU | Precision | Recall | AUPRC | Hard-Neg FPR | Clear | Cirrus/Haze | Small (`<100px`, n=53) | Very Small (`<30px`, n=7) | Large (`>=100px`, n=373) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v1_rgb** | 0.50 | 0.2911 | 0.1704 | 0.2570 | 0.3358 | 0.2162 | 92.8% | 0.2941 | 0.2757 | 0.2245 | 0.1010 | 0.4097 |
| **v2_swir** | 0.35 | 0.3198 | 0.1904 | 0.3005 | 0.3418 | 0.2609 | 88.8% | 0.3231 | 0.3048 | 0.2508 | 0.0863 | 0.4151 |
| **v3_phys_ch4** | 0.60 | 0.7476 | 0.5969 | 0.7136 | 0.7849 | 0.8258 | 14.0% | 0.7564 | 0.7010 | 0.3616 | 0.2368 | 0.7812 |
| **v3_phys_full** | 0.45 | 0.7640 | 0.6181 | 0.7480 | 0.7806 | 0.8385 | 9.1% | 0.7721 | 0.7228 | 0.4350 | 0.3256 | 0.7766 |
| **mv_rgb_phys** | 0.40 | 0.7695 | 0.6254 | 0.7727 | 0.7663 | 0.8403 | 8.6% | 0.7762 | 0.7354 | 0.4350 | 0.3274 | 0.7805 |
| **mv_swir_phys** | 0.30 | 0.7730 | 0.6300 | 0.7751 | 0.7708 | 0.8469 | 10.7% | 0.7809 | 0.7328 | 0.4406 | 0.3445 | 0.7877 |
| **mv_rgb_swir** | 0.25 | 0.3170 | 0.1884 | 0.2877 | 0.3530 | 0.2545 | 83.3% | 0.3150 | 0.3264 | 0.2380 | 0.0613 | 0.4132 |
| **mv_early** | 0.35 | 0.7525 | 0.6033 | 0.7602 | 0.7450 | 0.8269 | 9.1% | 0.7613 | 0.7085 | 0.4383 | 0.2537 | 0.7637 |
| **mv_late** | 0.35 | 0.7669 | 0.6220 | 0.7623 | 0.7717 | 0.8382 | 7.4% | 0.7734 | 0.7341 | 0.4002 | 0.2047 | 0.7782 |

---

# Stage 1 Zero-Shot Missing-View & Noise Stress Test (No Retraining)

| Model | Test Condition | Test Dice | Test IoU | Hard-Neg FPR | Small (`<100px`, n=53) | Very Small (`<30px`, n=7) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **mv_early** | Clean (All 3 Views) | 0.7525 | 0.6033 | 9.1% | 0.4383 | 0.2537 |
| **mv_early** | Drop Physics (RGB+SWIR) | 0.0117 | 0.0059 | 4.4% | 0.0250 | 0.0000 |
| **mv_early** | Drop SWIR (RGB+Physics) | 0.7533 | 0.6042 | 12.6% | 0.4051 | 0.2430 |
| **mv_early** | Drop RGB (SWIR+Physics) | 0.7449 | 0.5935 | 11.4% | 0.4217 | 0.3059 |
| **mv_early** | Noisy Physics (Gaussian σ=1.5) | 0.6357 | 0.4660 | 10.7% | 0.2974 | 0.2059 |
| **mv_early** | Noisy RGB+SWIR (Gaussian σ=1.5) | 0.6121 | 0.4410 | 37.7% | 0.2586 | 0.3238 |
| **mv_late** | Clean (All 3 Views) | 0.7669 | 0.6220 | 7.4% | 0.4002 | 0.2047 |
| **mv_late** | Drop Physics (RGB+SWIR) | 0.0052 | 0.0026 | 18.1% | 0.0000 | 0.0000 |
| **mv_late** | Drop SWIR (RGB+Physics) | 0.7565 | 0.6083 | 10.7% | 0.3760 | 0.2281 |
| **mv_late** | Drop RGB (SWIR+Physics) | 0.7605 | 0.6136 | 10.5% | 0.4040 | 0.2332 |
| **mv_late** | Noisy Physics (Gaussian σ=1.5) | 0.6037 | 0.4324 | 2.1% | 0.2525 | 0.2796 |
| **mv_late** | Noisy RGB+SWIR (Gaussian σ=1.5) | 0.7565 | 0.6083 | 6.0% | 0.4085 | 0.3421 |

---

# Stage 1 Backbone Comparison: CNN vs. Hierarchical Vision Transformer

| Config | Backbone | Test Dice | Test IoU | Precision | Recall | AUPRC | Hard-Neg FPR | Cirrus/Haze | Small (`<100px`, n=53) | Very Small (`<30px`, n=7) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v3_phys_full** | CNN (Res-UNet) | 0.7640 | 0.6181 | 0.7480 | 0.7806 | 0.8385 | 9.1% | 0.7228 | 0.4350 | 0.3256 |
| **v3_phys_full** | Transformer (Mix-ViT) | 0.7757 | 0.6336 | 0.7758 | 0.7756 | 0.8485 | 15.8% | 0.7485 | 0.4837 | 0.3311 |
| **mv_swir_phys** | CNN (Res-UNet) | 0.7730 | 0.6300 | 0.7751 | 0.7708 | 0.8469 | 10.7% | 0.7328 | 0.4406 | 0.3445 |
| **mv_swir_phys** | Transformer (Mix-ViT) | 0.7525 | 0.6032 | 0.7276 | 0.7792 | 0.8193 | 18.1% | 0.7105 | 0.4051 | 0.3721 |
| **mv_early** | CNN (Res-UNet) | 0.7525 | 0.6033 | 0.7602 | 0.7450 | 0.8269 | 9.1% | 0.7085 | 0.4383 | 0.2537 |
| **mv_early** | Transformer (Mix-ViT) | 0.7619 | 0.6154 | 0.7535 | 0.7706 | 0.8352 | 12.8% | 0.7299 | 0.4393 | 0.2746 |
| **mv_late** | CNN (Res-UNet) | 0.7669 | 0.6220 | 0.7623 | 0.7717 | 0.8382 | 7.4% | 0.7341 | 0.4002 | 0.2047 |
| **mv_late** | Transformer (Mix-ViT) | 0.7473 | 0.5965 | 0.7252 | 0.7707 | 0.8166 | 14.4% | 0.7153 | 0.3531 | 0.2476 |

---

# Stage 1 Multi-Seed Stability Benchmark (Mean ± SD across Seeds 42, 123, 999)

| Config | Backbone | Test Dice | Test IoU | Precision | Recall | AUPRC | Hard-Neg FPR | Small (`<100px`, n=53) | Very Small (`<30px`, n=7) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v3_phys_full** | CNN (Res-UNet) | 0.7700 ± 0.0061 | 0.6260 ± 0.0081 | 0.7636 ± 0.0165 | 0.7767 ± 0.0047 | 0.8442 ± 0.0056 | 9.2% ± 1.2% | 0.4448 ± 0.0085 | 0.3781 ± 0.0550 |
| **mv_swir_phys** | CNN (Res-UNet) | 0.7725 ± 0.0007 | 0.6293 ± 0.0010 | 0.7681 ± 0.0062 | 0.7770 ± 0.0058 | 0.8464 ± 0.0004 | 10.5% ± 0.8% | 0.4453 ± 0.0162 | 0.3146 ± 0.0684 |
| **mv_late** | CNN (Res-UNet) | 0.7699 ± 0.0028 | 0.6259 ± 0.0036 | 0.7631 ± 0.0039 | 0.7769 ± 0.0050 | 0.8430 ± 0.0050 | 9.7% ± 2.1% | 0.4325 ± 0.0301 | 0.2803 ± 0.0768 |
| **v3_phys_full** | Transformer (Mix-ViT) | 0.7768 ± 0.0018 | 0.6350 ± 0.0025 | 0.7720 ± 0.0036 | 0.7817 ± 0.0055 | 0.8481 ± 0.0006 | 11.6% ± 4.1% | 0.4737 ± 0.0099 | 0.3455 ± 0.0194 |

---
## Systematic 6-Case Failure Diagnostics (Held-Out Test Split)

- **FP: Bright Surface Confuser (`EMIT_L2B_CH4PLM_002_20230724T091919_001540`):** False alarm (130 px) over bright terrain/roof (valid RGB p90=6.39σ) mimicking SWIR absorption.
- **FP: Matched-Filter Clutter (`EMIT_L2B_CH4PLM_002_20230806T052141_001087`):** Coherent matched-filter artifact (783 px) in CH4ENH passes un-gated fusion without terrain suppression.
- **FN: Very Small Plume (<30px) (`EMIT_L2B_CH4PLM_002_20240109T131446_002419`):** Tiny 19-px plume inside 96×96 tile (local SNR=0.37) is under-segmented (Dice=0.00).
- **FN: Low-SNR Diffuse Plume (`EMIT_L2B_CH4PLM_002_20230215T063626_000642`):** Diffuse plume (106 px in tile, local SNR=0.50) blends into soil background (Dice=0.00).
- **FN: Cirrus / Haze Attenuation (`EMIT_L2B_CH4PLM_002_20230321T133812_000754`):** Thin cirrus/haze (100% valid QA px) attenuates SWIR signal (66 px plume, Dice=0.00).
- **FN: Swath-Edge Truncation (`EMIT_L2B_CH4PLM_002_20230825T170557_001108`):** Plume (7 px of 923 valid px, 10% coverage) truncated at swath edge (Dice=0.00).