# Attempt 7, idea 3: leave-one-family-out checkpoint selection

No GPU. Re-reads the baseline's per-epoch logs and asks which checkpoint a different selection rule would have kept.

Today's rule is highest overall validation accuracy, where validation holds only families the model trained on. The alternative scores each epoch on every family except one, so the excluded family stands in for a generator the selector cannot see.

Three seeds, 5 epochs each. Test accuracy on the excluded family, mean across seeds:

| family | current rule | leave-one-out | change | better on every seed |
|---|---:|---:|---:|:--|
| real-and-fake-ai-generated-art-images-dataset/aigen | 0.972 | 0.916 | -0.055 | no |
| ai-vs-real-images-dataset/aigen | 0.956 | 0.956 | +0.000 | yes |
| real | 0.932 | 0.932 | +0.000 | yes |
| deepfake-face-images/Fake | 0.989 | 0.989 | +0.000 | yes |
| real-vs-fake-faces-stylegan3/Fake faces | 0.877 | 0.877 | +0.000 | yes |
| sfhq-t2i-synthetic-faces-from-text-2-image-models/sfhq-t2i-synthetic-faces-from-text-2-image-models | 0.995 | 0.995 | +0.000 | yes |
| unbiased-tiny-genimage/ADM | 0.954 | 0.954 | +0.000 | yes |
| unbiased-tiny-genimage/BigGAN | 1.000 | 1.000 | +0.000 | yes |
| unbiased-tiny-genimage/Midjourney | 0.914 | 0.914 | +0.000 | yes |
| unbiased-tiny-genimage/VQDM | 0.967 | 0.967 | +0.000 | yes |
| unbiased-tiny-genimage/glide | 0.996 | 0.996 | +0.000 | yes |
| unbiased-tiny-genimage/stable_diffusion_v_1_5 | 0.956 | 0.956 | +0.000 | yes |
| unbiased-tiny-genimage/wukong | 0.963 | 0.963 | +0.000 | yes |

StyleGAN3 specifically: 0.877 to 0.877 (+0.000), range 0.789 to 0.933 across seeds.

**Verdict.** Leave-one-family-out selection does not help: mean -0.004 across families. With only 5 epochs per seed the rule is choosing between very similar checkpoints, so there may be little for any rule to find.

Limit of this test: it can only choose among checkpoints that were already trained, so it measures whether a better epoch existed and was missed, not whether a different rule would have produced better epochs.
