# Attempt 7, idea 1: threshold chosen on validation

Model: `forge_model.onnx`, 16.0 MB, temperature 1.334.
Swept on validation (n=5399), reported on test (n=5400).

| threshold | false accusations (val) | false accusations (test) | fake recall (test) | StyleGAN3 (test) |
|---:|---:|---:|---:|---:|
| 0.500 | 0.057 | 0.054 | 0.922 | 0.515 |
| 0.525 | 0.052 | 0.052 | 0.918 | 0.496 |
| 0.550 | 0.049 | 0.049 | 0.914 | 0.480 |
| 0.575 | 0.045 | 0.045 | 0.909 | 0.456 |
| 0.600 | 0.040 | 0.042 | 0.904 | 0.443 |
| 0.625 | 0.037 | 0.040 | 0.896 | 0.413 |
| 0.650 | 0.035 | 0.037 | 0.890 | 0.387 |
| 0.675 | 0.033 | 0.031 | 0.881 | 0.344 |
| 0.700 | 0.027 | 0.030 | 0.873 | 0.309 |
| 0.725 | 0.026 | 0.027 | 0.863 | 0.275 |
| 0.750 | 0.022 | 0.025 | 0.853 | 0.251 |
| 0.775 | 0.020 | 0.023 | 0.842 | 0.205 |
| 0.800 | 0.019 | 0.020 | 0.830 | 0.168 |
| 0.825 | 0.015 | 0.019 | 0.814 | 0.139 |
| 0.850 | 0.013 | 0.017 | 0.798 | 0.104 |
| 0.875 | 0.013 | 0.011 | 0.780 | 0.064 |
| 0.900 | 0.012 | 0.011 | 0.760 | 0.051 |
| 0.925 | 0.007 | 0.010 | 0.733 | 0.032 |
| 0.950 | 0.005 | 0.006 | 0.695 | 0.013 |
| 0.975 | 0.004 | 0.002 | 0.619 | 0.000 |

## What the trade actually costs

**Shipped today, threshold 0.500.** 5.4% of real photos are called AI (about 1 in 18), and 92.2% of fakes are caught.

**Threshold 0.800**, the lowest whose *validation* false-accusation rate is at or under 2%. On test, false accusations fall from 5.4% to 2.0% (about 1 in 49), and fake recall falls from 92.2% to 83.0%.

Plainly: **3.4% fewer real photos wrongly accused, paid for with 9.2% fewer fakes caught.** There is no setting that improves both; this is one model's curve, not a choice between models.

**The catch.** StyleGAN3 detection falls from 51.5% to 16.8% over the same move, far faster than the other families. Its predictions sit close to the boundary, so raising the bar to protect real photos wipes out the hardest family first. Whichever threshold ships, that has to be said out loud rather than averaged away.

Which point to ship is a judgement about which mistake is worse, not a technical question. It is recorded here so it is made deliberately instead of inherited from a default of 0.5.
