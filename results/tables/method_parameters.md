# Fitted Parameters & Tuned Thresholds Across 5 Folds (Qwen/Qwen3.8-27B)

- Mean clean-AP fit split: `268.0` QIDs
- Mean clean-AP cal split: `180.0` QIDs
- TempScaling tau: `1.0687 ± 0.0636`
- Batch Calibration prior L2 dev: `1.7248 ± 0.0787`
- L2-Mahalanobis Ledoit-Wolf shrinkage: `0.0817 ± 0.0028`
- GeoMargin weights: `p_max = 0.4038 ± 0.0134`, `delta_idk = 0.2343 ± 0.0153`, `proto_last = 0.3619 ± 0.0190`

| Scorer | tau_Kalai (mean ± std) | tau_CRC(0.02) (mean ± std) |
|---|---|---|
| Raw-MSP | +0.6694 ± 0.0820 | +0.8188 ± 0.0716 |
| Self-Certainty | +2.2672 ± 0.3331 | +3.1061 ± 0.2565 |
| TempScaling | +0.6200 ± 0.0545 | +0.7983 ± 0.0680 |
| Batch Calibration | +0.7866 ± 0.0497 | +0.8495 ± 0.0479 |
| L2-Mahalanobis | -86.3175 ± 8.3127 | -90.6954 ± 6.6235 |
| GeoMargin | +0.1356 ± 0.3938 | +0.5639 ± 0.1330 |
