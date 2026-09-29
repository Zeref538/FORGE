"""Rebuild web/case-study.html: keep LiitLLM's head/CSS and controls JS,
replace all of the body content with FORGE's."""
import re
from pathlib import Path

# Always read the pristine LiitLLM build and write to the FORGE page.
# Reading the output back in compounds every run's edits: an earlier
# version did exactly that and a bad CSS prune became permanent.
SRC = Path('../../LiitLLM/docs/index.html')
P = Path('web/case-study.html')
t = SRC.read_text(encoding='utf-8')

# FORGE's project colour, replacing LiitLLM's clay. Validated in BRAND.md.
t = t.replace('--clay-w', '--proj-w').replace('--clay', '--proj')
for _a, _b in (('--proj: #b0401f', '--proj: #a1123c'),
               ('--proj: #e6653a', '--proj: #ff9db0'),
               ('--ash: #b0401f', '--ash: #a1123c'),
               ('--ash: #e6653a', '--ash: #ff9db0'),
               ('--ink-3: #78716c', '--ink-3: #6b645f'),
               ('--proj-w: #fbe3da', '--proj-w: #fadde4'),
               ('--proj-w: #4a2417', '--proj-w: #40131f')):
    t = t.replace(_a, _b)

head = t[: t.index("</head>")]
head = head.replace(
    "<title>LiitLLM: A Small Model That Speaks Taglish</title>",
    "<title>FORGE: What A Detector Does On A Generator It Has Never Seen</title>")
head = re.sub(r'<meta name="description"[^>]*>',
              '<meta name="description" content="Case study: an in-browser '
              'AI-image detector that scores 95.7% on the generators it '
              'trained on and 0.000 on one it did not, and what seven '
              'attempts to fix that actually found.">', head)
# LiitLLM drew its charts as inline SVG, so only svg was made responsive.
# These figures are PNG and overflow their card without this.
SVG_RULE = '  svg { display: block; max-width: 100%; height: auto; }'
FIG_RULE = '  figure img { display: block; width: 100%; height: auto; }'
head = head.replace(SVG_RULE, SVG_RULE + chr(10) + FIG_RULE)



# Drop CSS rules for the LiitLLM widgets this page does not have (the word
# scorer's chips, its two-column comparison blocks, its inline legends).
# edge-light is NOT in this list: the border-glow script creates it at runtime.
DEAD = ("chips", "chip", "gen-tag", "two", "big", "legend", "pair",
        "doc-fig", "verdict.keep", "fail", "txt")


def is_dead(sel):
    sel = sel.strip()
    return any(sel == "." + d or sel.startswith("." + d + ":")
               or sel.startswith("." + d + " ") or sel.startswith("." + d + ".")
               or sel.endswith(" ." + d) or ("." + d + " ") in sel
               for d in DEAD)


def prune_css(css):
    """Remove rules for classes this page does not use.

    A rule with several comma-separated selectors keeps the live ones. An
    earlier version dropped the whole rule when ANY selector matched, which
    silently deleted the shared card styling for .note, .card, pre and .tw.
    """
    out, i, removed, trimmed = [], 0, [], []
    while i < len(css):
        brace = css.find("{", i)
        if brace == -1:
            out.append(css[i:]); break
        prefix = css[i:brace]
        depth, j = 1, brace + 1
        while j < len(css) and depth:
            if css[j] == "{": depth += 1
            elif css[j] == "}": depth -= 1
            j += 1
        sel = re.sub(r"/[*].*?[*]/", "", prefix, flags=re.S).strip().split("}")[-1].strip()
        if "@" in sel or not sel:
            out.append(css[i:j]); i = j; continue
        parts = [x.strip() for x in sel.split(",")]
        live = [x for x in parts if not is_dead(x)]
        if not live:
            removed.append(sel)
        elif len(live) != len(parts):
            trimmed.append((sel, ", ".join(live)))
            out.append(prefix.replace(sel, ", ".join(live)) + css[brace:j])
        else:
            out.append(css[i:j])
        i = j
    print("removed whole rules:", len(removed))
    for r in removed: print("   -", r)
    print("trimmed shared rules:", len(trimmed))
    for a, b in trimmed: print("   ~", a, "=>", b)
    return "".join(out)


style_a = head.index("<style>") + len("<style>")
style_b = head.index("</style>")
head = head[:style_a] + prune_css(head[style_a:style_b]) + head[style_b:]
head = head.replace("turn clay and lean toward the pointer",
                    "turn the project colour and lean toward the pointer")

controls = t[t.index("/* ---------- controls ---------- */"): t.index("</script>")]


def sec(n, tag, sid, h_plain, h_expert, body):
    return f'''
<section class="panel-sec" id="{sid}">
<div class="console">
  <div class="console-head"><span class="step-no">{n}</span><span class="caps">{tag}</span></div>
  <div class="console-body">
    <div class="console-side"><div class="side-stick">
    <h2 data-mode="plain">{h_plain}</h2>
    <h2 data-mode="expert">{h_expert}</h2>
    </div></div>
    <div class="console-main">
{body}
    </div>
  </div>
</div>
</section>
'''


def fig(name, cap):
    return (f'  <figure>\n    <a href="img/{name}" class="fig-open">'
            f'<img src="img/{name}" alt="{cap}" loading="lazy"></a>\n'
            f'    <figcaption>{cap}</figcaption>\n  </figure>\n')


S = []

S.append(sec("01", "The result", "result",
  "Good on the generators it has seen, and it is the worst one that matters",
  "95.7% pooled over 13 families, 90.1% on the weakest, measured per family",
  '''
  <div class="headline-num">
    <span class="x">90.1%</span>
    <p>on its weakest generator. The pooled figure is 95.7%, and quoting that alone would hide this.</p>
  </div>

  <p data-mode="plain">
    A single accuracy number for a detector is close to meaningless, because it
    depends entirely on which generators you tested. Averaging across them
    lets a strong family carry a weak one. So every figure here is reported
    per generator.
  </p>
  <p data-mode="expert">
    Pooled accuracy is a function of test-set composition, so it is not
    comparable across papers or releases. Reported per family on a fixed
    seed-0 resplit, 15% test, with the same split used for every run in this
    project so the numbers can be compared to each other.
  </p>
''' + fig("fig-families.png",
          "Accuracy for each of the 13 generator families, sorted worst to best. "
          "The dashed line marks the single pooled number.") + '''
  <div class="note">
    <p class="kicker caps">Read this one carefully</p>
    <p>Real photographs sit at 93.2%, which means about 1 in 15 genuine photos
    gets called AI. For a tool like this that is the expensive mistake, worse
    than missing a fake, and it is the number to judge it on.</p>
  </div>
'''))

S.append(sec("02", "The actual question", "unseen",
  "The interesting number is not the accuracy, it is what happens on a generator it never saw",
  "Held-out generator family, never in training: 0.000 to 0.210 across six interventions",
  '''
  <p data-mode="plain">
    Anyone can build a detector that recognises the image generators it was
    trained on. The useful question is what it does when someone uses a
    generator that did not exist when the detector shipped. So two generator
    families were held out of training completely, and the detector was
    measured on them.
  </p>
  <p data-mode="expert">
    Two families (StyleGAN3 and SFHQ-T2I, 2,500 images each) were withheld
    entirely. Generalisation to an unseen generator is the property that
    determines whether a detector is useful after release, and it is the
    property almost never reported.
  </p>

  <div class="headline-num">
    <span class="x">0.000</span>
    <p>on the held-out generator. Not poor. Zero. All 2,500 fakes were called real.</p>
  </div>

  <p data-mode="plain">
    Six different fixes were tried. Every one of them stayed far below a coin
    flip, and four of them almost never got it right.
  </p>
  <p data-mode="expert">
    Six interventions, each a separate training run: blur and JPEG
    augmentation after Wang et al. 2020, an FFT magnitude input channel,
    frozen CLIP features after Ojha et al. 2023, longer training, higher input
    resolution, and adding a related GAN family to the training mix.
  </p>
''' + fig("fig-unseen.png",
          "Accuracy on StyleGAN3, a generator held out of training, for each of "
          "six attempted fixes. All sit far below the 0.5 coin-flip line.") + '''
  <div class="note warn">
    <p class="kicker caps">Why this is not a bug</p>
    <p>Every one of these detectors learns what a particular generator leaves
    behind. A generator built differently leaves something else behind, and
    there is nothing in the training data that describes it. The failure is
    the honest answer to the question, not a defect in the code.</p>
  </div>
'''))

S.append(sec("03", "How it fails", "confident",
  "It does not fail quietly. It fails confidently",
  "58.2% of unseen-generator images are confidently misclassified, only 10.5% land in the uncertain band",
  '''
  <p data-mode="plain">
    A tool that says "I am not sure" when it is out of its depth would still be
    useful. This one does not. On the generator it never trained on, the most
    common single outcome is a confident wrong answer.
  </p>
  <p data-mode="expert">
    Measured on the deployed model with its calibrated temperature and
    uncertain band applied. Confidence here is post-temperature-scaling, so
    this is not an artefact of an uncalibrated sigmoid.
  </p>
''' + fig("fig-confident.png",
          "For an unseen generator and for real photographs, the share of images "
          "called right, called uncertain, and called wrong with confidence.") + '''
  <p data-mode="plain">
    Two separate detectors were built to catch exactly this, to notice "this
    looks like nothing I was trained on" and force an uncertain verdict. Both
    failed, and the reason is worth knowing.
  </p>
  <p data-mode="expert">
    Two novelty detectors were fitted on the training distribution. Both
    flagged under 0.5% of unseen-generator images, against 9.7% of ordinary
    ones.
  </p>

  <div class="note warn">
    <p class="kicker caps">The measured reason</p>
    <p>Images from the unseen generator sat <em>closer</em> to the training
    data than ordinary photographs did. A well made synthetic face does not
    look unusual. Looking ordinary is the entire point of it, so the thing
    that would flag it is the thing it is designed to defeat.</p>
  </div>
'''))

S.append(sec("04", "The retraction", "broke",
  "One fix appeared to work, went live, and then did not reproduce",
  "0.365 on the held-out family, unreproducible: re-running gave 0.005 to 0.305 on identical data",
  '''
  <p data-mode="plain">
    Adding a related GAN family to the training data lifted the held-out
    generator from zero to 0.365. That was the first thing that had ever
    worked, and it was published to the live site.
  </p>
  <p data-mode="expert">
    The source-diversity ablation scored 0.365 on the held-out family at its
    best-validation checkpoint. It was shipped on that basis.
  </p>

  <div class="note warn">
    <p class="kicker caps">It did not reproduce</p>
    <p>Re-running it while recording accuracy after <em>every</em> epoch,
    instead of trusting the one saved checkpoint, gave numbers swinging
    between <b>0.005 and 0.305</b> on identical data. The 0.365 never appeared
    again. The checkpoint the selection rule would actually have kept scored
    <b>0.034</b>.</p>
  </div>

  <p data-mode="plain">
    The cause is structural rather than bad luck. Checkpoints are chosen by
    validation accuracy, and the validation set only contains generators the
    model trained on. So the thing choosing the checkpoint is blind to the
    exact thing being measured, and across a noisy run it will sometimes pick
    a lucky one.
  </p>
  <p data-mode="expert">
    Checkpoint selection maximises in-distribution validation accuracy, which
    is uncorrelated with held-out-family accuracy. With per-epoch held-out
    variance this wide, selecting on validation is close to sampling the
    held-out score at random, and reporting the selected checkpoint's value as
    a result is a garden-of-forking-paths error.
  </p>

  <p data-mode="plain">The site was corrected to report a range instead of the single number.</p>
  <p data-mode="expert">The published figure was replaced with the per-epoch range and the selection rule was written down in advance for later runs.</p>
'''))

S.append(sec("05", "The confound", "confound",
  "A decision tree that never sees a pixel scores 0.861",
  "Metadata-only baseline: 0.861 against the model's 0.927, 11 of 12 fake families perfectly separable",
  '''
  <p data-mode="plain">
    Before trying anything else, one cheap test: give a simple decision tree
    only the original file's width, height and format. No pixels at all. If
    the dataset is clean it should score near a coin flip.
  </p>
  <p data-mode="expert">
    Decision tree on five features derived from source metadata: width,
    height, area, aspect ratio and container format. No image content. Trained
    and evaluated on the identical resplit as the real model.
  </p>

  <div class="headline-num">
    <span class="x">0.861</span>
    <p>from file metadata alone, against 0.927 for the real model on the same split.</p>
  </div>

  <div class="tw"><table>
    <thead><tr><th>What the classifier sees</th><th class="num">Accuracy</th></tr></thead>
    <tbody>
      <tr><td>Width, height and format only, no pixels</td><td class="num">0.861</td></tr>
      <tr><td>The trained model at the time</td><td class="num">0.927</td></tr>
      <tr><td>Fake families separated perfectly by metadata</td><td class="num">11 of 12</td></tr>
    </tbody>
  </table></div>

  <p data-mode="plain">
    Class correlates with where the file came from. Each generator's images
    were born at a particular size and saved in a particular format, so the
    detector can do well by learning provenance rather than by looking at the
    picture.
  </p>
  <p data-mode="expert">
    Source resolution is near perfectly predictive of family. BigGAN is
    generated at 128px and upscaled, Midjourney at 1024px and downscaled, and
    resampling history survives normalisation into the tensor.
  </p>

  <div class="note warn">
    <p class="kicker caps">What this does to the headline</p>
    <p>StyleGAN3 is the only family whose fakes and real comparisons match on
    resolution, format and content. It is also the only family the model finds
    hard. On that reading its low score is not a broken family, it is the only
    number here being measured fairly, and the high pooled figure is the one to
    distrust.</p>
  </div>
'''))

S.append(sec("06", "Seventh attempt", "attempt7",
  "Five more ideas, written down before running any of them",
  "Pre-registered rules, three seeds per arm, per-epoch logging, selection rule fixed in advance",
  '''
  <p data-mode="plain">
    After six failures, the rules were written down before anything was run:
    the held-out family and test sets could not change, at least three
    training runs per idea, accuracy logged after every epoch, the rule for
    picking a checkpoint fixed in advance, and results reported as a range
    rather than a best number.
  </p>
  <p data-mode="expert">
    Pre-registered protocol: frozen splits, n=3 seeds per arm, per-epoch
    per-family evaluation on validation and test, checkpoint selection rule
    committed before the first run, and a shipping gate requiring a win on
    every seed with no family regressing more than 2 points.
  </p>

  <div class="tw"><table>
    <thead><tr><th>Idea</th><th>Cost</th><th>Outcome</th></tr></thead>
    <tbody>
      <tr><td>Choose the decision threshold on validation</td><td>no GPU</td><td>Delivered a trade-off curve, see below</td></tr>
      <tr><td>Neighbouring pixel relationships (Tan et al. 2024)</td><td>no GPU</td><td>Dropped by its own pre-check</td></tr>
      <tr><td>Leave-one-family-out checkpoint selection</td><td>no GPU</td><td>Clean negative</td></tr>
      <tr><td>Resolution-matched input</td><td>GPU</td><td>Not run, quota exhausted</td></tr>
      <tr><td>Family-balanced sampling</td><td>GPU</td><td>Not run, quota exhausted</td></tr>
    </tbody>
  </table></div>

  <p data-mode="plain">
    The pixel-relationship idea is the one worth explaining. It looks for the
    faint grid pattern that image generators leave when they build a picture by
    repeatedly enlarging it. Before spending any GPU time, it was tested on a
    generator known to have that pattern, as a control.
  </p>
  <p data-mode="expert">
    NPR computes the residual between an image and its own nearest-neighbour
    downsample-upsample cycle. The pre-check ran the same measurement on
    BigGAN as a positive control, so that a null result on StyleGAN3 would be
    interpretable rather than ambiguous.
  </p>

  <div class="tw"><table>
    <thead><tr><th>Comparison</th><th class="num">Accuracy</th></tr></thead>
    <tbody>
      <tr><td>BigGAN against real photos (the control)</td><td class="num">0.674</td></tr>
      <tr><td>StyleGAN3 against its own matched real photos</td><td class="num">0.577</td></tr>
      <tr><td>StyleGAN3 against all real photos</td><td class="num">0.696</td></tr>
    </tbody>
  </table></div>

  <p data-mode="plain">
    The control worked, so the null result can be trusted: the method sees
    ordinary generators and genuinely cannot see StyleGAN3. That fits, because
    StyleGAN3 was published as "Alias-Free GAN", redesigned specifically to
    remove the grid this method looks for. The idea was dropped without
    spending any GPU time on it.
  </p>
  <p data-mode="expert">
    Control at 0.674 with the fair comparison at 0.577 is consistent with
    StyleGAN3's stated design goal (Karras et al., NeurIPS 2021). Note also
    that the third row, 0.696 against all reals, is an independent
    reproduction of the provenance confound in section 05: most of the
    apparent signal disappears once the real images are matched.
  </p>
'''))

S.append(sec("07", "What shipped", "shipped",
  "The model was replaced, and it broke a rule set before the run",
  "Seed 2 selected on validation: +3.0 overall, +39.4 on StyleGAN3, -3.2 on Midjourney against a 2 point gate",
  '''
  <p data-mode="plain">
    Retraining on the current dataset, which has grown since the previous
    model was trained, beat it on every run. That is the model now on the site.
    The honest label is more training data rather than a better method:
    architecture, epochs, learning rate and batch size are all unchanged.
  </p>
  <p data-mode="expert">
    EfficientNet-B0, three seeds, five epochs, identical hyperparameters. The
    corpus grew from 10 fake families and 5,000 reals to 12 and 8,245. Seed 2
    selected by the pre-committed rule, highest overall validation accuracy.
  </p>

  <div class="tw"><table>
    <thead><tr><th>Family</th><th class="num">Before</th><th class="num">Now</th><th class="num">Change</th></tr></thead>
    <tbody>
      <tr><td>Pooled over all families</td><td class="num">0.927</td><td class="num">0.957</td><td class="num">+0.030</td></tr>
      <tr><td>StyleGAN3</td><td class="num">0.515</td><td class="num">0.909</td><td class="num">+0.394</td></tr>
      <tr><td>AI artwork</td><td class="num">0.869</td><td class="num">0.973</td><td class="num">+0.104</td></tr>
      <tr><td><b style="color:var(--proj)">Real photographs</b></td><td class="num">0.946</td><td class="num">0.932</td><td class="num">-0.014</td></tr>
      <tr><td><b style="color:var(--proj)">Midjourney</b></td><td class="num">0.933</td><td class="num">0.901</td><td class="num">-0.032</td></tr>
    </tbody>
  </table></div>

  <div class="note warn">
    <p class="kicker caps">The gate it failed</p>
    <p>The rule written before the run said no family may get worse by more
    than 2 points. Midjourney is 3.2 points worse. It passed the first check
    only because that check was run on the average of three seeds, where
    Midjourney landed at exactly 2.0. An average is not a model. Checked one
    seed at a time, <b>no seed passes</b>: seed 0 is 3.7 points down on
    Midjourney, seed 1 is 3.4 down on real photographs, seed 2 is 3.2 down on
    Midjourney.</p>
  </div>

  <p data-mode="plain">
    It shipped anyway, as a deliberate choice, and the broken rule is recorded
    here rather than dropped. Real-photo accuracy also moved the wrong way,
    from 94.6% to 93.2%, which was one of the things the attempt set out to
    improve.
  </p>
  <p data-mode="expert">
    Shipping over a failed pre-registered gate is recorded in the repository
    and in this page. Calibration was refitted on the same validation split
    used for selection, temperature 1.334 to 1.369, and expected calibration
    error improved from 0.0112 to 0.0036.
  </p>
'''))

S.append(sec("08", "The trade", "threshold",
  "Fewer false accusations always costs caught fakes",
  "Threshold swept on validation, reported on test: no operating point improves both rates",
  '''
  <p data-mode="plain">
    The one lever that needs no retraining is where the cutoff sits between
    "real" and "generated". It was never chosen deliberately, it was just left
    at the halfway point. Sweeping it shows exactly what the choice costs.
  </p>
  <p data-mode="expert">
    Threshold swept on the validation split and reported on test, so the
    operating point is not selected on the data it is scored against.
  </p>
''' + fig("fig-threshold.png",
          "As the decision threshold rises, the share of real photos wrongly "
          "called AI falls and the share of fakes caught falls with it.") + '''
  <div class="tw"><table>
    <thead><tr><th>Cutoff</th><th class="num">Real photos wrongly accused</th><th class="num">Fakes caught</th></tr></thead>
    <tbody>
      <tr><td>0.50, the shipped setting</td><td class="num">5.4%</td><td class="num">92.2%</td></tr>
      <tr><td>0.70</td><td class="num">3.0%</td><td class="num">87.3%</td></tr>
      <tr><td>0.80</td><td class="num">2.0%</td><td class="num">83.0%</td></tr>
    </tbody>
  </table></div>

  <p data-mode="plain">
    There is no setting that improves both. Which point to ship is a judgement
    about which mistake is worse, not a technical question, so it is written
    down here rather than inherited from a default.
  </p>
  <p data-mode="expert">
    The curve is one model's ROC trade-off, not a choice between models.
    Nothing was changed; the sweep exists so the operating point is a
    deliberate decision with a published cost.
  </p>
'''))

S.append(sec("09", "Limits", "limits",
  "What this cannot do",
  "Failure modes and scope",
  '''
  <ul>
    <li data-mode="plain"><b>A generator it has not seen.</b> This is the main one. It scored 0.000 on a held-out family and it fails confidently, so a high score on a new generator means very little.</li>
    <li data-mode="expert"><b>Unseen generator families.</b> 0.000 held-out accuracy with 58.2% confident misclassification. No calibration or novelty signal recovers it.</li>

    <li data-mode="plain"><b>Real photos get accused.</b> About 1 in 15. If you only test it on AI images you will never notice this, and it is the mistake that actually costs someone something.</li>
    <li data-mode="expert"><b>False accusation rate 6.8%</b> at the shipped threshold, measured on the real-photograph test slice.</li>

    <li data-mode="plain"><b>The dataset flatters it.</b> File size and format alone get 0.861, so some of the headline accuracy is the detector recognising where files came from, not what is in them.</li>
    <li data-mode="expert"><b>Provenance confound.</b> Metadata-only baseline 0.861. Absolute accuracy figures are inflated by an unmeasured amount; the differences between runs on the same split remain valid.</li>

    <li data-mode="plain"><b>Heavy recompression hurts it.</b> A screenshot of a screenshot, or something re-saved by several apps, is harder than the original file.</li>
    <li data-mode="expert"><b>JPEG recompression degrades accuracy</b> monotonically with quality loss; the published curve was measured on the previous model and is pending re-measurement.</li>

    <li data-mode="plain"><b>It is not evidence.</b> It is one number from one model. It should change how closely you look at something, not settle anything.</li>
    <li data-mode="expert"><b>Not admissible as provenance.</b> No C2PA verification, no saliency map, single-model single-score output.</li>
  </ul>
'''))

S.append(sec("10", "Run it yourself", "repro",
  "Everything here can be rebuilt",
  "Commands, hardware and cost",
  '''
  <p data-mode="plain">
    The detector runs in your browser, so you can try it on your own images
    without uploading anything. Every figure on this page is drawn by a script
    from the result files in the repository, so re-running the script rebuilds
    them.
  </p>
  <p data-mode="expert">
    Client-side ONNX Runtime Web inference. Figures are regenerated from
    committed JSON and report files, so a stale chart is a build failure
    rather than an oversight.
  </p>

  <div class="card">
    <pre><code>git clone https://github.com/Zeref538/FORGE
cd FORGE
python docs/make_figures.py        # rebuild every figure on this page
python -m http.server -d web 8000  # then open localhost:8000</code></pre>
  </div>

  <div class="tw"><table>
    <thead><tr><th>Item</th><th>Detail</th></tr></thead>
    <tbody>
      <tr><td>Model</td><td>EfficientNet-B0, 4.05M parameters, 16.0 MB ONNX</td></tr>
      <tr><td>Training hardware</td><td>Free Kaggle Tesla T4</td></tr>
      <tr><td>Measured cost</td><td>255 seconds per epoch, 1.06 GPU-hours for 3 seeds of 5 epochs</td></tr>
      <tr><td>Money spent</td><td>&#8369;0</td></tr>
      <tr><td>Training corpus</td><td>12 generator families and 8,245 real photographs, 35,995 images</td></tr>
    </tbody>
  </table></div>

  <div class="side-cta">
    <a class="pill" href="index.html">Open the detector</a>
    <p class="small muted">Runs in your browser. The image never leaves your device.</p>
  </div>
'''))

body = '''<body>
<canvas class="dot-field" aria-hidden="true"></canvas>

<div class="bar">
  <div class="wrap">
    <a class="mark" href="https://johnandrei.vercel.app" aria-label="zeref. portfolio home">zeref<span>.</span></a>
    <div class="brand"><span class="sep">/</span> FORGE</div>
    <div class="seg" role="group" aria-label="Reading level">
      <button type="button" id="m-plain" aria-pressed="true">Simple</button>
      <button type="button" id="m-expert" aria-pressed="false">Technical</button>
    </div>
    <button type="button" class="iconbtn" id="theme" aria-label="Switch colour theme">&#9686;</button>
  </div>
</div>

<header class="hero">
<div class="console">
  <div class="console-head">
    <span class="step-no">01</span><span class="caps">Case study</span>
    <span class="caps status"><i></i>Runs in the browser, &#8369;0</span>
  </div>
  <div class="console-body">
    <div class="console-side">
      <div class="hero-kick">
        <p class="caps lined">AI image detector</p>
      </div>
      <h1>FORGE</h1>
      <p class="spec it">4.05M parameters &middot; 13 generator families</p>
  <p class="lede side-lede" data-mode="plain">
    A detector that tells you whether a picture came from a camera or from an
    image generator, running entirely inside your browser. It is accurate on
    the generators it was trained on. The point of this page is what it does
    on one it was not, which is fail, confidently, and what seven attempts to
    fix that actually found.
  </p>
  <p class="lede side-lede" data-mode="expert">
    EfficientNet-B0 binary classifier, ONNX Runtime Web, client-side
    inference. 95.7% pooled over 13 trained families and 0.000 on a withheld
    family, with 58.2% of those misclassified confidently. Seven documented
    interventions, one published result retracted for failing to reproduce,
    and a metadata-only baseline that scores 0.861.
  </p>

      <dl class="specs">
        <div><dt>Pooled, 13 families</dt><dd>95.7%</dd></div>
        <div><dt>Weakest family</dt><dd>90.1%</dd></div>
        <div><dt>Unseen generator</dt><dd>0.000</dd></div>
        <div><dt>Download size</dt><dd>16 MB</dd></div>
      </dl>
      <div class="side-cta">
        <a class="pill" href="index.html">Open the detector</a>
        <p class="small muted">Nothing is uploaded. The image stays on your device.</p>
      </div>
    </div>
    <div class="console-main">
      <p class="caps">What this project shows</p>
      <p class="display">It is accurate on the generators it has seen. <span class="it">On one it has not, it is confidently wrong.</span></p>
      <ol class="steps">
        <li><span class="it">01</span><b>Hold out</b>Keep two generator families out of training completely.</li>
        <li><span class="it">02</span><b>Measure</b>Report every family separately, never pooled into one figure.</li>
        <li><span class="it">03</span><b>Publish the failures</b>Including the result that was shipped and then withdrawn.</li>
      </ol>
      <p class="caps try">The three verdicts <span class="it">as the tool reports them</span></p>
  <div class="scorer">
    <div class="scorer-head">
      <p class="small muted" style="margin:0">Calibrated probability that an image was generated</p>
    </div>
    <div class="readout">
      <div class="meter m-en">
        <div class="lbl"><span>Photo</span><b>0.09</b></div>
        <div class="bar-track"><div class="bar-fill" style="width:9%"></div></div>
      </div>
      <div class="meter m-tl">
        <div class="lbl"><span>AI</span><b>0.82</b></div>
        <div class="bar-track"><div class="bar-fill" style="width:82%"></div></div>
      </div>
      <div class="verdict drop">Anything between 0.30 and 0.70 is reported as <b>uncertain</b>, not guessed</div>
    </div>
  </div>
    </div>
  </div>
</div>
</header>

<div class="page-grid">
<nav class="rail" aria-label="Chapters"><p class="caps rail-h">Contents</p></nav>
<main>
''' + "".join(S) + '''
</main>
</div>

<section class="closing">
  <p class="display closing-line">It knows the generators it was shown. <span class="it">The rest of this page is about the ones it was not.</span></p>
</section>

<footer class="site-foot">
  <div class="wrap foot-grid">
    <div>
      <div class="author">
        <img src="img/john.jpg" alt="" width="56" height="56">
        <div>
          <p class="author-name">John Andrei Martinez</p>
          <p class="author-role">Builds and measures small machine learning systems. This page is one of his case studies.</p>
          <a class="author-link" href="https://johnandrei.vercel.app">Visit my portfolio</a>
        </div>
      </div>
    </div>
    <nav aria-label="More">
      <p class="foot-h">This project</p>
      <a href="index.html">Open the detector</a>
      <a href="https://github.com/Zeref538/FORGE">Source code</a>
      <a href="https://github.com/Zeref538/FORGE/blob/main/docs/ATTEMPT_7.md">The seventh attempt, in full</a>
    </nav>
    <nav aria-label="Elsewhere">
      <p class="foot-h">More work</p>
      <a href="https://johnandrei.vercel.app">Portfolio</a>
      <a href="https://zeref538.github.io/liitllm/">LiitLLM, a Taglish language model</a>
      <a href="https://github.com/Zeref538">GitHub</a>
    </nav>
  </div>
  <div class="foot-strip caps">
    <span>FORGE case study</span><span>EfficientNet-B0 &middot; ONNX Runtime Web &middot; free Kaggle T4</span><span>Runs client side</span>
  </div>
  <div class="wrap foot-base small">
    Figures drawn by <code>docs/make_figures.py</code> from the result files in
    the repository. Fonts: Schibsted Grotesk, Newsreader and Sora, SIL OFL.
  </div>
</footer>

<script>
''' + controls + '''</script>

</body>
</html>
'''

P.write_text(head + "</head>\n" + body, encoding="utf-8")
print("wrote", P)
