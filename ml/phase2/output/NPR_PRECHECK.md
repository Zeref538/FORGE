# Attempt 7, idea 5 pre-check: NPR on StyleGAN3

Logistic regression on NPR summary statistics, 5-fold cross-validation. Chance is 0.500.

| comparison | n | accuracy |
|---|---:|---:|
| BigGAN vs all reals (control) | 1000 | 0.674 (+/- 0.031) |
| StyleGAN3 vs its own reals | 1000 | 0.577 (+/- 0.029) |
| StyleGAN3 vs all reals | 1000 | 0.696 (+/- 0.037) |

**Verdict.** NPR works (0.674 on the control) but does NOT separate StyleGAN3 (0.577, near chance). That is consistent with StyleGAN3 being alias-free by design. Skip the full NPR training run.
