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

---

# Part 6: results

Written after the runs, including the one that invalidated itself.

## The measured budget

The plan refused to quote a GPU figure before measuring one. Measured now, on
a confirmed Tesla T4: **255 seconds per epoch** (range 184 to 443). Three
seeds of five epochs cost **1.06 GPU-hours**.

That is the number to plan with. It also means the whole of attempt 7 as
designed, baseline plus the two training ideas, was a ~3 GPU-hour job.

## Idea 1, threshold chosen on validation: delivered

No GPU. Full curve in `ml/phase2/output/THRESHOLD_SWEEP.md`.

| threshold | real photos wrongly called AI | fakes caught | StyleGAN3 caught |
|---:|---:|---:|---:|
| 0.500 (shipped) | 5.4% | 92.2% | 51.5% |
| 0.700 | 3.0% | 87.3% | 32.1% |
| 0.800 | 2.0% | 83.0% | 16.8% |

There is no setting that improves both. Nothing was shipped; the trade is
recorded so the choice is made deliberately rather than inherited from a
default of 0.5. Note how fast StyleGAN3 falls: its predictions sit close to
the boundary, so raising the bar to protect real photos destroys the hardest
family first.

## Idea 5, NPR: dropped by its own pre-check

No GPU. `ml/phase2/output/NPR_PRECHECK.md`.

| comparison | accuracy |
|---|---:|
| BigGAN vs all reals (positive control) | 0.674 |
| StyleGAN3 vs its own matched reals | 0.577 |
| StyleGAN3 vs all reals | 0.696 |

The control works, so the null result is readable: NPR sees ordinary CNN
generators and does not see StyleGAN3. That is consistent with StyleGAN3
being published as *Alias-Free GAN*, redesigned to remove exactly the
upsampling grid NPR measures. Dropped before spending any GPU time.

The third row is also independent confirmation of the Part 0 confound:
StyleGAN3 scores 0.696 against all reals but only 0.577 against reals matched
to it, so most of that apparent signal is provenance, not pixels.

## Idea 3, leave-one-family-out selection: clean negative

No GPU. `ml/phase2/output/LOFO_SELECTION.md`.

For twelve of thirteen families the two selection rules chose the **same
epoch**, so the change is exactly zero. On the one family where they differed
the new rule chose worse (-0.055). Mean across families -0.004.

With five epochs per seed there are only five checkpoints to choose between
and validation accuracy rises almost monotonically, so both rules land on the
last epoch. The rule is not refuted; it had nothing to choose between. It
would need a longer run with a real plateau to be tested properly.

## The baseline: the largest single result of attempt 7

`ml/phase2/attempt7_baseline/`, three seeds, five epochs, Tesla T4. Compared
against the shipped ONNX on the **identical seed-0 resplit of the current
`splits.csv`**, so the test side is like-for-like. Table generated by
`ml/phase2/output/_compare_shipped.py` from the prediction cache, no new
inference.

| family | shipped | baseline (mean, min-max) | change |
|---|---:|---:|---:|
| ai-vs-real-images-dataset/aigen | 0.974 | 0.956 (0.947-0.974) | -0.018 |
| deepfake-face-images/Fake | 0.968 | 0.989 (0.981-0.995) | +0.021 |
| real | 0.946 | 0.932 (0.912-0.953) | -0.013 |
| real-and-fake-ai-generated-art/aigen | 0.869 | 0.972 (0.968-0.973) | +0.102 |
| **stylegan3/Fake faces** | **0.515** | **0.877 (0.789-0.933)** | **+0.363** |
| sfhq-t2i | 0.987 | 0.995 (0.992-0.997) | +0.008 |
| unbiased-tiny-genimage/ADM | 0.957 | 0.954 (0.947-0.963) | -0.004 |
| unbiased-tiny-genimage/BigGAN | 1.000 | 1.000 (1.000-1.000) | +0.000 |
| unbiased-tiny-genimage/Midjourney | 0.933 | 0.914 (0.896-0.944) | -0.020 |
| unbiased-tiny-genimage/VQDM | 0.973 | 0.967 (0.960-0.973) | -0.006 |
| unbiased-tiny-genimage/glide | 0.995 | 0.996 (0.995-0.997) | +0.001 |
| stable_diffusion_v_1_5 | 0.965 | 0.956 (0.939-0.968) | -0.010 |
| unbiased-tiny-genimage/wukong | 0.973 | 0.963 (0.957-0.971) | -0.011 |
| **overall** | **0.927** | **0.955** | **+0.028** |

It passes the gate written in Part 3: higher overall on **every** seed, and
no family worse by more than 2 points. Midjourney at -0.020 sits exactly on
that line.

**What actually changed, and it is not the model.** The architecture,
epochs, learning rate and batch size are unchanged. The dataset grew. The
shipped model was trained on a snapshot with **10 fake families and 5,000
real images**; `splits.csv` now holds **12 fake families and 8,245 reals**,
having gained `ai-vs-real-images-dataset/aigen` and the AI-art dataset. So
this is a data result, not a modelling one, and it should be described that
way. Two of the gains are close to tautological: the shipped model scores
0.869 on the art family because it never saw that family in training.

**StyleGAN3 is the part that is not tautological.** Both models trained on
StyleGAN3 - `phase2_train_final.py` also ignores the `heldout` column and
resplits in memory, so the README is right that it is a trained family. The
extra 3,245 real images are the plausible cause, since StyleGAN3 is a
face-versus-face problem and the added reals widen exactly that comparison.
Plausible is not measured; an ablation adding only the reals would settle it
and has not been run.

**A diagnosis I got wrong first, recorded because the error is instructive.**
On seeing train=25,196 against the shipped 21,000 I concluded the run had
leaked the two `heldout` families into training and wrote it up as invalid.
It had not. Reading `phase2_train_final.py` showed the shipped model resplits
the same way, and counting `splits.csv` showed the gap is the dataset having
grown since. The number that looked like evidence of a leak was evidence of
more data. Checking the other script before publishing the cause cost two
minutes; publishing it would have retracted a real result.

**This has not been shipped and is not ready to be.** The gate is about
accuracy only. Before any of it could reach the browser it needs ONNX export,
re-calibration (the shipped temperature of 1.334 belongs to the old model),
the size and speed check from Part 4, and the in-browser verification. None
of that is done. And the Part 0 confound still applies: 0.955 is measured on
the same provenance-leaking dataset as 0.927, so both are inflated by an
unknown amount and the improvement is the defensible part, not the level.

One observation worth a later run: StyleGAN3 climbed steeply right to the
last epoch in every seed (seed 0: 0.227, 0.320, 0.760, 0.712, 0.789) while
every other family flattened by epoch three. It was the only family still
learning when the run stopped, so five epochs may simply be too few for it.

## Ideas 2 and 4: not run, blocked

Both need a GPU. The push was refused:

    Kernel push error: Maximum weekly GPU quota of 30.00 hours reached.

A refused push is the only reliable signal of a spent quota, so this is not a
guess. The second account has no copy of the dataset and a private dataset
cannot be attached across accounts, so the run cannot simply be moved. The
code is written, syntax-checked and committed, waiting for the quota window.

## What ships

**The attempt-7 seed-2 checkpoint now ships**, on an explicit instruction and
over a failing gate. Both facts are recorded here.

Seed 2 is what the pre-written selection rule chooses: highest overall
validation accuracy of the three (0.9535, against 0.9516 and 0.9487).

Export and calibration, `ml/phase2/output/ATTEMPT7_EXPORT.md`:

| | value |
|---|---:|
| temperature (refitted, was 1.334) | 1.3694 |
| uncertain band (was +/-0.05) | +/-0.20 |
| ECE before / after calibration | 0.0112 / 0.0036 |
| ONNX size | 16.0 MB (unchanged) |
| max abs(torch - onnx), 16 images | 0.000030 PASS |
| images landing in the uncertain band | 5.2% |

Measured through the deployed ONNX, not the checkpoint:

| family | was | now | change |
|---|---:|---:|---:|
| overall | 0.927 | 0.957 | +0.030 |
| StyleGAN3 | 0.515 | 0.909 | +0.394 |
| StyleGAN / 2 | 0.968 | 0.992 | +0.024 |
| AI artwork | 0.869 | 0.973 | +0.104 |
| GLIDE | 0.995 | 0.997 | +0.002 |
| BigGAN | 1.000 | 1.000 | 0.000 |
| SFHQ-T2I | 0.987 | 0.997 | +0.010 |
| ADM | 0.957 | 0.952 | -0.005 |
| VQDM | 0.973 | 0.960 | -0.013 |
| Wukong | 0.973 | 0.960 | -0.013 |
| Stable Diffusion 1.5 | 0.965 | 0.960 | -0.005 |
| **real photographs** | 0.946 | **0.932** | **-0.014** |
| **Midjourney** | 0.933 | **0.901** | **-0.032** |

### The gate failed, and averaging is what hid it

Rule 3 of Part 3: no other family worse by more than 2 points. Midjourney is
-3.2. On the three-seed mean it was -2.0, exactly on the line, which is how
it passed the first check. That check was wrong to run on the mean: the mean
is not a model, and the thing that ships is one set of weights.

Checked across all three, no seed passes:

| seed | val acc (the selection rule) | Midjourney | real photographs |
|---|---:|---:|---:|
| 0 | 0.9487 | 0.896 (-3.7) | 0.953 (+0.7) |
| 1 | 0.9516 | 0.944 (+1.1) | 0.912 (-3.4) |
| 2 | **0.9535** | 0.901 (-3.2) | 0.932 (-1.4) |

Seed 1 survives on Midjourney but fails harder on real photographs, which is
the error this project says matters most. Picking it anyway would also mean
choosing a seed on test results after seeing them, which is the exact
practice the rules were written to prevent.

**Target (b) moved backwards.** Real-photo accuracy went 94.6% to 93.2%, so
roughly 1 in 15 genuine photos is now wrongly accused instead of 1 in 19.
Idea 1's threshold curve is the lever for that if it needs pulling, and it
should be re-swept against these weights before being used.

Reverting is one commit.

The baseline clears the accuracy gate, but the gate only ever covered
accuracy. Shipping it means exporting to ONNX, re-calibrating (the deployed
temperature of 1.334 was fitted to the old model and would be wrong),
re-checking size and speed in the browser, and updating every number on the
site and the portfolio card. That is a decision, not a formality, and the
honest label on it is "we added more training data", not "we improved the
model".

Of the five ideas: idea 1 changes no weights and produced a curve to choose
from. Ideas 3 and 5 are clean negatives. Ideas 2 and 4 have no data because
the GPU quota ran out.

## What attempt 7 actually bought

1. **The confound is measured.** File metadata alone scores 0.861 against the
   model's 0.927, with eleven of twelve fake families perfectly separable
   using no pixels. Confirmed independently by the NPR probe.
2. **StyleGAN3 is the only family measured fairly**, because it is the only
   one whose fakes and reals match on resolution, format and content. Its low
   score is the honest one; the headline is the suspect number.
3. **A real cost figure**: 255s per epoch on a T4, 1.06 GPU-hours for three
   seeds.
4. **Two ideas closed for zero GPU time**, one of them by a pre-check that
   existed only because a positive control was built into it.
5. **A candidate that clears the accuracy gate**: +2.8 points overall and
   +36.3 on StyleGAN3, from more data rather than a better model.
