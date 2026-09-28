# Attempt 7: plan, written before any training runs

Status: **plan only. Nothing trained yet. Awaiting approval.**
Written 2026-09-29.

Six attempts to fix the held-out-generator failure are already recorded in
the README, plus calibrated confidence and two novelty detectors. None of
those are repeated here.

---

## Part 0: what I measured before proposing anything

The task said to check StyleGAN3's image count, resolution and labels before
changing the model. I did that, plus two checks nobody asked for, and the
results reframe the whole problem. All of it ran locally on the surviving
1.9 GB of normalised data. No Kaggle time was used.

### 0.1 A model with no pixels at all scores 86.1%

I trained a decision tree on **only** the original file's width, height,
area, aspect ratio and format. It never sees an image.

Script: `ml/phase1/metadata_leak_test.py` (committed with this plan).
Split: identical to the shipped model's in-memory 70/15/15 resplit, seed 0.

| | accuracy |
|---|---:|
| metadata only, no pixels | **0.861** |
| always guess the majority class | 0.771 |
| the shipped model, which sees pixels | 0.927 |

Per family, on the same test set:

| family | n | metadata only | shipped model |
|---|---:|---:|---:|
| ai-vs-real-images-dataset/aigen | 38 | 1.000 | 0.974 |
| deepfake-face-images/Fake | 375 | 1.000 | 0.968 |
| art-images-dataset/aigen | 375 | 1.000 | 0.869 |
| sfhq-t2i | 375 | 1.000 | 0.987 |
| genimage/ADM | 375 | 1.000 | 0.957 |
| genimage/BigGAN | 375 | 1.000 | 1.000 |
| genimage/Midjourney | 375 | 1.000 | 0.933 |
| genimage/VQDM | 375 | 1.000 | 0.973 |
| genimage/glide | 375 | 1.000 | 0.995 |
| genimage/stable_diffusion_v_1_5 | 375 | 1.000 | 0.965 |
| genimage/wukong | 375 | 1.000 | 0.973 |
| real | 1238 | 0.697 | 0.946 |
| **stylegan3/Fake faces** | 375 | **0.000** | **0.515** |

**Eleven of twelve fake families are perfectly identified by file size and
format alone.** The twelfth, StyleGAN3, is the only one metadata cannot
touch, and it is the only one the real model struggles with.

### 0.2 Why StyleGAN3 is the odd one out

Median original dimensions and format, from `manifest.csv`:

| group | n | median size | format |
|---|---:|---|---|
| genimage/BigGAN | 2500 | 128 x 128 | JPEG |
| genimage/ADM, glide, VQDM | 2500 ea | 256 x 256 | JPEG |
| genimage/SD1.5, wukong | 2500 ea | 512 x 512 | JPEG |
| genimage/Midjourney | 2500 | 1024 x 1024 | JPEG |
| sfhq-t2i | 2500 | 1024 x 1024 | JPEG |
| ai-vs-real/aigen | 250 | 512 x 512 | PNG |
| **stylegan3 fakes** | 2500 | **256 x 256** | **PNG** |
| **stylegan3 reals** | 2500 | **256 x 256** | **PNG** |
| real / genimage | 2500 | 500 x 500 | JPEG |
| real / ai-vs-real | 745 | 1080 x 827 | JPEG |

StyleGAN3 is the only family whose fakes and reals match on **resolution,
format and content at once**. Its real half is FFHQ style face crops, the
exact distribution StyleGAN3 was built to imitate. I opened one to confirm:
a real person at an event, same tight crop, same 256 px PNG.

So the honest reading is uncomfortable:

> **StyleGAN3 at 51.5% is not a broken family. It is the only family being
> measured fairly.** The other eleven are sitting on a provenance shortcut.

### 0.3 What that does and does not prove

It does **not** prove the CNN uses the shortcut. The CNN never sees the
original file, only a 512 px JPEG re-encode. Phase 0's leak audit checked
post-normalisation size and passed, which is why this was missed.

It does prove the dataset is **confounded**: class correlates almost
perfectly with source resolution. And resampling leaves visible traces. A
128 px BigGAN image blown up to 512 is soft and blocky in a way a native
512 px image is not, and that trace survives into the 224 px tensor. The
pattern in the table is exactly what you would expect if the model were
partly reading it: matched resolution gives 0.515, mismatched gives 0.93
to 1.00.

Attempt 7 has to test that directly rather than assume it.

### 0.4 Two clean bills of health

- **Labels are correct.** `ml/phase1/test_labeling.py` passes all 10 cases,
  and the image I opened matched its label.
- **No duplicate images and no conflicting labels** across splits, on a
  4,000 image sample hashed with MD5. Zero duplicate groups.

### 0.5 Every run in this project so far was on CPU

Every `kernel-metadata.json` sets `enable_gpu: true` but none sets
`machine_shape`. Kaggle then assigns a **P100**, which current PyTorch
cannot run, so `usable_device()` falls back to CPU. Every report in `ml/`
says `device=cpu`, including the 8 hour backbone comparison.

One line fixes it:

```json
{ "enable_gpu": true, "machine_shape": "NvidiaTeslaT4" }
```

The weekly 30 GPU-hour quota has never been touched. This is what makes a
3-seed plan affordable at all.

---

## Part 1: targets, in priority order

**(a) StyleGAN3 accuracy.** Today 0.515, a coin flip. Given 0.2 above, the
honest goal is not "make the number go up" but "make it go up for a reason
that survives the shortcut being removed".

**(b) Real-photo accuracy without losing fake accuracy.** Today 0.946, so
about 1 genuine photo in 19 is called AI. Wrong direction for the error to
run.

**(c) The held-out family.** Today 0.000. Six attempts failed. Expectations
here stay low.

A fourth target is now unavoidable:

**(d) Establish whether the headline 92.7% is inflated by the provenance
shortcut, and report the corrected number even if it is worse.** If it is
inflated, saying so is worth more than any accuracy gain.

---

## Part 2: the ideas

Ordered cheapest first. Each says why it should work, and what would make me
drop it.

### Idea 1: pick the decision threshold on validation and publish the trade-off

**Cost: zero training. Targets (b).**

Right now one threshold is used, and 94.6% real accuracy is a consequence of
it, not a property of the model. Sweeping the threshold on validation data
converts one number into a curve: at each false-accusation rate, how much
fake detection is lost.

Then ship the threshold that caps false accusations at a stated rate, and put
the curve on the site so the trade is visible.

**Why it should work:** it is the standard ROC trade. Nothing about the model
changes; only which point on its own curve is chosen. It cannot fail to
produce a useful answer, though it may show the trade is bad.

**Drop it if:** the curve is so flat that lowering false accusations costs
more fake detection than it is worth. That is still a reportable result.

### Idea 2: resolution-matched training, to remove the shortcut

**Cost: rebuild the dataset, retrain. Targets (a) and (d).**

Every image currently gets resized to 512 then to 224, so images born at 128
are upscaled 4x and images born at 1024 are downscaled 4x. Class and
resampling direction are almost perfectly correlated.

Fix: put every image through the **same resampling chain** regardless of
where it started. Concretely, downscale everything to the smallest common
native size before the shared pipeline, so nothing is ever upscaled.

**Why it should work:** it removes the specific cue the metadata test proved
exists. The metadata tree cannot separate StyleGAN3 because its two halves
match; making every family match should remove the crutch everywhere else.

**What I expect:** overall accuracy **drops**. That is the point. If
accuracy holds while the shortcut is gone, the model was genuinely reading
the image and the 92.7% was honest after all. Either outcome is worth
publishing.

**Drop it if:** downscaling to a common size destroys so much signal that
every family collapses together. Check on one family before committing.

### Idea 3: leave-one-family-out validation for choosing the checkpoint

**Cost: training change only, no new data. Targets (c).**

The README already names the cause: checkpoints are chosen on a validation
set containing only trained families, so selection is blind to the unseen
case. Nobody has fixed it, only measured it.

Fix: hold one **trained** family out of the checkpoint-selection validation
set, rotating across runs. Choose the checkpoint that scores best on a family
it did not train on, which is a stand-in for the truly unseen case.

**Why it should work:** it makes the selection rule optimise the thing being
measured, instead of something correlated with it. The per-epoch logs already
in `stability_check` show held-out accuracy swinging 0.005 to 0.305 across
epochs, so a better rule has real room to pick a better epoch.

**Drop it if:** the swing is pure noise with no epoch consistently better
across seeds. The 3-seed rule below is what tells us.

### Idea 4: family-balanced sampling

**Cost: training change only. Targets (a).**

Real images number 8,245. Each fake family has 2,500. `pos_weight` balances
real against fake overall, but within the fake class StyleGAN3 is one family
of twelve, so it contributes roughly 7% of the fake gradient. The model has
little incentive to solve the hardest family.

Fix: sample families evenly per batch, so StyleGAN3 carries the same weight
as BigGAN.

**Why it should work:** hard examples currently get drowned out. This is the
standard remedy for long-tail imbalance and it is close to free.

**Drop it if:** easy families degrade by more than the 2 point rule allows.

### Idea 5: NPR, neighbouring pixel relationships

**Cost: new preprocessing plus retraining. Targets (a) and (c).**

Tan et al., *Rethinking the Up-Sampling Operations in CNN-based Generative
Network for Generalizable Deepfake Detection*, CVPR 2024
([arXiv 2312.10461](https://arxiv.org/abs/2312.10461),
[code](https://github.com/chuangchuangtan/NPR-DeepfakeDetection)). It splits
the image into small grids, typically 2x2, and takes pairwise differences
inside each grid, which amplifies the grid-locked traces that upsampling
layers leave. Reported +12.8% over prior work across 28 generators.

It is a fixed transform, not a learned model, so it drops in front of the
existing EfficientNet with no size cost.

**Honest risk, stated before running:** StyleGAN3's entire published purpose
is removing exactly this kind of artifact. It is *Alias-Free GAN* (Karras et
al., NeurIPS 2021), redesigned so detail sticks to surfaces rather than pixel
coordinates. NPR may therefore help least precisely where target (a) needs it
most.

**Cheap pre-check before spending GPU time:** compute NPR features on 500
StyleGAN3 fakes and 500 matched reals and test whether a simple classifier
separates them at all. If that is near chance, skip the full run and record
why. This costs minutes on CPU.

**Drop it if:** the pre-check is at chance on StyleGAN3.

### Explicitly not repeating

Higher resolution, FFT input channel, blur and JPEG augmentation, frozen CLIP
features, adding a related GAN family, checkpoint averaging, calibrated
confidence as a safety net, and both novelty detectors. All recorded as
failures in the README.

---

## Part 3: rules, fixed now, before any run

These are set in advance so results cannot be tuned into looking good.

1. **The held-out family and the test sets do not change.** Same families,
   same 70/15/15 resplit, same seed 0 partitioning logic as
   `phase2_backbones.py`. Idea 2 changes how pixels are processed, never
   which image lands in which split.
2. **At least 3 seeds per idea** (0, 1, 2). One seed is an anecdote; the
   whole point of attempt 6 was a single lucky checkpoint.
3. **Accuracy logged after every epoch**, per family, for train, validation,
   test and held-out. Written to a file, not only printed, because Kaggle
   logs come back empty sometimes.
4. **The checkpoint selection rule is written down before the run**, in the
   script, and is the only rule used. Baseline rule: highest validation
   accuracy. Idea 3's rule: highest accuracy on the rotated held-out trained
   family. No post-hoc picking.
5. **Results reported as mean and range across seeds**, never a single best
   number. A result whose range crosses the baseline's range is a null
   result and will be written up as one.
6. **Shipping gate**, decided now: a new model ships only if it beats the
   current one **on the pre-written rule, across all 3 seeds**, and makes no
   other family worse by more than 2 points. If nothing clears that bar, the
   shipped model stays and the README records attempt 7 as a negative result.

---

## Part 4: the browser limit

The model must still run client side. Today: **EfficientNet-B0, 16.0 MB
ONNX**, about 2 seconds to download on a normal connection, cached for a
year afterwards by `web/_headers`.

- Ideas 1, 3 and 4 change **nothing** about size. Same architecture, same
  export.
- Idea 2 changes only the input pipeline, so size is unchanged, but the
  browser preprocessing in `web/index.html` must be updated to match the new
  resampling chain exactly, or predictions silently go wrong.
- Idea 5 adds the NPR transform. It is arithmetic on pixels, a few lines of
  JavaScript, so the download does not grow. It costs a small amount of CPU
  per prediction, which I will measure rather than estimate.

A bigger backbone is **not** on the table. The backbone comparison already
showed ResNet-50 at 94 MB buying no accuracy. If some idea only works with a
larger model, I will report that and not ship it.

---

## Part 5: budget

Rule from CLAUDE.md: measure one unit of the real work, then multiply. Do not
copy a number from another project.

**Known, measured:** the 3-epoch backbone comparison took 130 minutes for
EfficientNet-B0 alone, on CPU, on 25,196 training images. Every run so far
has been CPU because of the `machine_shape` bug in 0.5.

**Unknown:** the T4 speed-up for this exact job. Reported speed-ups vary far
too much to guess, and guessing is how a previous project's budget came out
7x wrong.

**So, calibration run first:**

1. Add `"machine_shape": "NvidiaTeslaT4"` to one kernel.
2. Read the setting back from the API before trusting it, because wrong
   values are accepted silently and downgrade to a P100.
3. Run **one seed, 5 epochs**, baseline configuration, with the arch guard
   in the first seconds so a wrong GPU fails in a minute rather than an hour.
4. Record actual minutes per epoch. Only then multiply.

**Provisional shape of the bill, to be replaced by measured numbers:**

- 5 ideas, but ideas 1 and 5's pre-check need no GPU at all.
- So 3 GPU ideas (2, 3, 4) plus one baseline for comparison = 4 configs.
- 4 configs x 3 seeds = **12 runs**.
- At the CPU rate that is far beyond the weekly quota. At any plausible T4
  rate it fits inside 30 GPU-hours, but I will not claim a figure before
  step 4 above.

**Hard stops:**
- Kaggle kills batch sessions at 12 hours. Budget 11.9 and write results
  incrementally.
- One GPU job at a time. Pushing a second while one is queued steals its
  machine.
- One notebook per run, because `kernels output` only ever serves the latest
  version and a re-push makes the previous result unreachable.
- Expect up to an hour of queue before treating a GPU push as stuck.

---

## What I will report

Every run, including the failures, with mean and range across seeds, into
this file and into the README's attempts table. If attempt 7 finds nothing
that clears the shipping gate, that is the result and it gets written up as
plainly as a win would be.

The finding in Part 0 gets reported regardless of what the training does,
because it is already measured and it changes how every other number in this
project should be read.
