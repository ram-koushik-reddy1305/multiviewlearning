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