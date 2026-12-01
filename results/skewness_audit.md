# Stage 1 Skewness & Distribution Integrity Audit

## 1. Cross-Split Feature & Size Distribution Parity (Positive Patches)
| Split | Pos | Group Key | Groups | Mean/Grp | Max/Grp | 0-px Crops | Median px | Mean px | p90 px | Mean Haze% | <50% Valid |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TRAIN** | 2007 | `scene_ts` | 902 | 2.23 | 34 | 40 | 377 | 1001 | 2790 | 15.8% | 63 |
| **VAL** | 430 | `scene_ts` | 304 | 1.41 | 7 | 11 | 421 | 858 | 2064 | 19.0% | 25 |
| **TEST** | 430 | `scene_ts` | 315 | 1.37 | 10 | 4 | 425 | 824 | 2108 | 18.3% | 14 |

## 2. Test-Set Skewness Stress Check (Giant-Plume Dominance & Cluster-Size Stratification)
| Model | Micro Dice (All) | Excl. Top-5% Plumes | Basin-Equal Macro | Per-Patch Mean | Per-Patch Median | Size=1 (n=242) | Size 2–3 (n=144) | Size 4+ (n=44) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v3_phys_full** | 0.7640 | 0.7273 | 0.6808 | 0.6748 | 0.7691 | 0.7682 | 0.7694 | 0.7259 |
| **mv_swir_phys** | 0.7730 | 0.7407 | 0.6968 | 0.6917 | 0.7755 | 0.7827 | 0.7687 | 0.7408 |
| **mv_late** | 0.7669 | 0.7326 | 0.6901 | 0.6772 | 0.7633 | 0.7761 | 0.7674 | 0.7216 |
| **v3_phys_full (Mix-ViT)** | 0.7757 | 0.7417 | 0.7029 | 0.6961 | 0.7789 | 0.7895 | 0.7756 | 0.7115 |