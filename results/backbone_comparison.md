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