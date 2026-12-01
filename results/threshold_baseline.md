# Classical Non-ML Literature Baseline: Direct `CH4ENH` Thresholding (Pixel-Wise & 8-CC Filtered)

*(Val-optimal cutoffs: pixel-wise **`CH4ENH > 500 ppm·m`**; operational 8-CC `>= 5 px`: **`CH4ENH > 500 ppm·m`**.)*

| Rule | Filtering | Test Dice | Test IoU | Precision | Recall | Hard-Neg FPR | Clear | Cirrus/Haze | Small (`<100px`, n=53) | Very Small (`<30px`, n=7) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CH4ENH > 200 ppm·m` | Pixel-wise (none) | 0.2056 | 0.1146 | 0.1197 | 0.7273 | 99.8% | 0.2116 | 0.1781 | 0.0461 | 0.0227 |
| `CH4ENH > 500 ppm·m` *(Val-Opt)* | Pixel-wise (none) | 0.2705 | 0.1564 | 0.2003 | 0.4168 | 97.9% | 0.2806 | 0.2254 | 0.0869 | 0.0476 |
| `CH4ENH > 1000 ppm·m` | Pixel-wise (none) | 0.2241 | 0.1262 | 0.4354 | 0.1509 | 66.5% | 0.2300 | 0.1959 | 0.1515 | 0.0565 |
| `CH4ENH > 1500 ppm·m` | Pixel-wise (none) | 0.1106 | 0.0585 | 0.6762 | 0.0602 | 24.4% | 0.1121 | 0.1029 | 0.1120 | 0.0488 |
| `CH4ENH > 500 ppm·m` *(Val-Opt)* | 8-CC Area `>= 5 px` | 0.3499 | 0.2120 | 0.3315 | 0.3704 | 85.8% | 0.3621 | 0.2934 | 0.1487 | 0.0840 |