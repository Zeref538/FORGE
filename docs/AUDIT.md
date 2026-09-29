# Pre-ship audit

Run 2026-09-29 against the repo and https://zeref538.github.io/FORGE/.

**Scope.** FORGE is a single static HTML page on GitHub Pages that runs an
ONNX model in the visitor's browser. No server, no database, no accounts, no
payments, no forms that collect anything, nothing stored about anyone. So most
of the security, legal and reliability lists do not apply, and padding them
out would be worse than saying so.

Lists that apply: parts of Security, parts of Legal (accessibility and honest
claims), parts of Trust/findability, a little of Reliability. The model
case-study list applies because the README works as the case study.

---

## The three things asked for hardest

### 1. Do images ever leave the browser? No - PASS, with evidence

Recorded every network request in a full session, including choosing a file
and waiting for the verdict:

```
=== requests AFTER the image was chosen ===
  GET https://cdn.jsdelivr.net/.../ort-wasm-simd-threaded.mjs   script
  GET http://localhost:8848/model/calibration.json              fetch
  GET https://cdn.jsdelivr.net/.../ort-wasm-simd-threaded.wasm  fetch
  GET http://localhost:8848/model/forge_model.onnx              fetch
  GET blob:http://localhost:8848/f0e37a2c-...                   image

=== any POST / PUT anywhere in the session ===
   none

=== non-localhost hosts contacted ===
   ['cdn.jsdelivr.net', 'localhost:8848']
```

Nothing is uploaded. There is no POST or PUT anywhere in the session, so there
is no request that could carry an image body. The only things fetched after
the image is chosen are the model, the runtime and a `blob:` URL, which is a
handle to memory inside the tab and never touches the network. The claim on
the page is true.

One caveat qualifies it: see S1, the runtime is loaded from a third party with
no integrity check.

### 2. Dataset images of people, committed or shown

Five images are tracked, all screenshots:

```
$ git ls-files | grep -iE "\.(jpg|jpeg|png|webp|gif|bmp)$"
docs/screenshots/forge-01-hero.png
docs/screenshots/forge-02-verdict.png
docs/screenshots/forge-03-accuracy.png
docs/screenshots/forge-04-generators.png
docs/screenshots/forge-05-full.png
```

The live page ships **no** images: no `<img src>` pointing at a file, and
`grep -c "data:image" web/index.html` returns 0. The three demo buttons are
text only - they set a word, a probability and a note, no picture. So nothing
from the dataset reaches a visitor.

`docs/screenshots/forge-02-verdict.png` **does show a close-up of a woman's
face**, captioned "Likely Generated, p = 0.85". If it came from one of the
synthetic families (SFHQ-T2I, deepfake-face-images, StyleGAN3) it is not a
real person and there is nothing to consent to. If it came from a `real`
folder it is a photograph of an identifiable person in a public repo.
**Resolved: it is a generated face**, `real-vs-fake-faces-stylegan3-Fake
faces__0.jpg`, identified by pixel matching rather than by asking. See L1.

### 3. Model and runtime headers

`web/_headers` sets a one-year immutable cache on the model. **GitHub Pages
ignores that file** - it is a Cloudflare Pages / Netlify format. Measured on
the live site:

```
$ curl -sI https://zeref538.github.io/FORGE/model/forge_model.onnx
HTTP/1.1 200 OK
Content-Length: 16025317
Content-Type: application/octet-stream
ETag: "6a95bac3-f486e5"
Cache-Control: max-age=600
```

`max-age=600` is GitHub Pages' own default, not the year the file asks for.

This is lucky rather than correct. `_headers` warns, in its own comment, that
re-uploading the model under the same name would strand visitors on the old
one for a year - and the attempt-7 model was just written over
`forge_model.onnx` under exactly that name. Because the file is ignored the
trap did not spring: `max-age=600` plus a changed `ETag` means everyone picks
up the new weights within ten minutes. If the site ever moves to Cloudflare or
Netlify, the trap becomes real and silent. See S2.

Other live headers: `Strict-Transport-Security` is present, and
`Access-Control-Allow-Origin: *` is the GitHub Pages default, fine for a
public static page. There is no CSP, no `X-Content-Type-Options` and no frame
protection, and GitHub Pages offers no way to add them. See S3.

---

## Security

### NEEDED - FAIL (3)

- **S1. The ONNX runtime is loaded from a CDN with no integrity check.**
  `web/index.html:20` loads `ort.min.js` from `cdn.jsdelivr.net` with no
  `integrity` attribute. The whole promise of this page is that your image
  stays on your machine, and that promise is enforced by JavaScript this repo
  does not control. Anyone who can change what jsDelivr serves can add an
  upload. Subresource Integrity is a hash in the tag: the browser refuses to
  run the file if it does not match.
  **FIX NOW, but only as a partial fix.** SRI covers the entry script only.
  The network log shows `ort.min.js` then fetches `ort-wasm-simd-threaded.mjs`
  and `.wasm` from the same CDN at runtime, and those carry no hash, so a
  compromised jsDelivr could still swap them. The complete fix is to vendor
  the runtime into `web/` and stop calling a third party at all, which also
  removes the IP leak below. That is a size-and-hosting decision, so it is
  flagged rather than done.
- **S2. `web/_headers` is dead configuration on GitHub Pages**, and it
  documents cache behaviour the site does not have. Never document behaviour
  that is not implemented; it stops the next reader checking.
  **FIX NOW** - correct the file to say what actually happens.
- **S3. No CSP, `X-Content-Type-Options` or frame protection.** GitHub Pages
  serves fixed headers with no way to add more, so this cannot be fixed
  without changing host. A `<meta http-equiv="Content-Security-Policy">` tag
  can carry most of a CSP and is the only lever available.
  **FIX LATER** - real, but it needs a hosting decision, not an edit.

### NEEDED - PASS (4)

- No secrets in the code or history.
  `git log -p --all | grep -iE "api[_-]?key|secret|password|BEGIN .*PRIVATE KEY|KGAT_"`
  returns only `KAGGLE_USERNAME: ${{ secrets.KAGGLE_USERNAME }}` style
  references in the workflow, which are placeholders resolved by GitHub, not
  values.
- No `.env`, notebook, dump or token file is tracked:
  `git ls-files | grep -iE "\.env|\.ipynb$|\.sql$|\.db$|\.bak$|access_token"`
  returns nothing.
- No debug mode, and no stack traces reach the user; failures are caught and
  shown as plain text.
- `.gitignore` keeps the ~5 GB of normalized images and every `.pt` / `.onnx`
  out of the repo except the one deliberately shipped under `web/model/`.

### NOT APPLICABLE (11)

- No server, so no admin routes, no authentication, no per-user data, no
  server-side validation, no API endpoints, no CORS decisions of our own, no
  rate limiting, no password storage.
- No database, so nothing about database exposure or row-level rules.
- Nothing a user types is ever shown to another user, so there is no XSS
  surface between people.
- The shipped page reads no environment variables.

---

## Legal, accessibility and honest claims

### NEEDED - FAIL (4)

- **L2. Focus is invisible in dark mode.** The page never declares
  `color-scheme`, so the browser draws the default focus ring for a light
  page: measured `outlineColor rgb(16, 16, 16)` against the `#191B17`
  background. A keyboard user in dark mode cannot see where they are. This is
  a consequence of the dark mode just shipped. **FIX NOW** - one CSS line.
- **L3. A demo note describes analysis the model does not perform.** The
  "camera photo" example says *"no compression or resizing anomalies detected
  relative to typical camera output"*. The shipped model is a single image
  classifier; it does not detect compression or resizing anomalies and reports
  nothing of the kind. The numbers are disclosed as canned, but the described
  capability is invented. **FIX NOW** - honesty is this project's entire
  selling point.
- **L4. The "Source" nav link goes nowhere** - `<a href="#">Source</a>`. On a
  project whose credibility rests on people reading the code, the link to the
  code is dead. **FIX NOW** - one href.
- **L5. Committed screenshots show superseded numbers.** All five still show
  92.7% overall and StyleGAN3 at 51.5%, which the current model no longer
  produces. **FIX LATER** - they get regenerated in the screenshot pass
  anyway.

### RESOLVED, was NEEDS JOHN (1)

- **L1. Not a problem.** The face in `docs/screenshots/forge-02-verdict.png`
  is `real-vs-fake-faces-stylegan3-Fake faces__0.jpg`, a **StyleGAN3-generated
  face**. It is not a photograph of anyone, so there is no consent to obtain
  and nothing to remove.

  How it was identified, since guessing would have been worthless. The page
  draws the 224x224 model input into a canvas measured from the DOM at
  332 x 248.5 CSS pixels with `object-fit: cover`, so a candidate file has to
  be put through the same squash and crop before it can be compared. Each of
  the 35,995 dataset images was reduced to a difference hash, and the
  screenshot was compared against that table over a range of alignments.

  A positive control decided whether the answer could be trusted: the same
  search was run first on a screenshot whose source file was known, produced
  by replaying the old page and the old model out of git history so the
  layout matched. It returned the correct file at distance 7 of 256 bits. The
  unknown screenshot then matched at **distance 6**, with the next best at
  76. A gap that size is not a coincidence.

  A first attempt scored 47 and looked like "no match in the dataset". That
  was wrong, and it was wrong because the crop rectangle and the cover band
  were both guessed rather than measured. Without the control it would have
  been published as a negative result.

### NEEDED - PASS (6)

- Colour contrast meets 4.5:1 for all body text and all three verdict colours
  in both themes. Worst cases measured: dark `--fake` 5.29:1, light
  `--uncertain` 4.71:1. Two light-theme colours failed before this pass
  (`--uncertain` at 2.53:1) and were corrected.
- Keyboard reachable and operable. Tab order runs nav links, theme toggle,
  dropzone, three demo buttons. The dropzone carries `role="button"`,
  `tabindex="0"` and `aria-label="Upload an image to examine"`, and **Enter
  and Space both open the file chooser** - verified by driving the keyboard,
  not by reading the code.
- Focus is visible in light mode; nothing sets `outline: none`.
- Every `<img>` has an `alt` attribute, before and after a classification.
- One `<h1>`, and `lang="en"` is set.
- No fake reviews, logos, counts or testimonials, and no invented business.
  Every accuracy figure traces to committed `ml/` output.

### NOT APPLICABLE (9)

- Nothing about a person is stored, transmitted or logged - no accounts, no
  forms, no analytics, no cookies at all - so no privacy policy, no consent,
  no cookie banner, no Data Privacy Act notice, no deletion path.
- No money changes hands: no terms, no refund policy.
- Not medical, legal or financial advice.

**Worth noting, not a finding:** the only third-party request the page makes
is to jsDelivr for the runtime, which reveals the visitor's IP address to
jsDelivr. That is disclosed nowhere. It is not data the project stores, and it
is ordinary practice, but S1's fix does not remove it - only self-hosting the
runtime would.

---

## Trust and findability

### NEEDED - FAIL (4)

- **T1. No meta description.** The page has a `<title>` and nothing else, so
  search results and link previews get whatever is scraped. **FIX LATER.**
- **T2. No Open Graph image or tags.** Pasted into LinkedIn or Discord this
  renders as a bare link, which matters for a portfolio piece. **FIX LATER** -
  needs an image made, not just a tag.
- **T3. No `robots.txt` and no `sitemap.xml`.** **FIX LATER** - low value for
  one page, but free.
- **T4. No custom 404 page.** **FIX LATER** - a one-page site has little to
  404 on.

### NEEDED - PASS (3)

- A clear call to action above the fold: the dropzone is the first thing under
  the headline.
- A real case study exists - the README is a genuine write-up of real work,
  including the failures.
- Buttons and links say what they do; no "click here".

### NOT APPLICABLE (7)

- One page, so no internal linking structure, no breadcrumbs, no per-page
  titles beyond the one.
- No form to submit, so no thank-you page and no sticky contact CTA.
- Not a business and not a physical place: no map, no local schema, no stated
  response time, no reviews, no team photo.

---

## Reliability and cost

### NEEDED - FAIL (1)

- **R1. No declared Python dependencies.** There is no `requirements.txt` or
  `pyproject.toml`, yet `ml/` imports torch, torchvision, onnxruntime, PIL,
  numpy, sklearn and kaggle. Nobody can reproduce the training without
  guessing versions, and the case-study list asks for exact reproduction
  steps. **FIX LATER** - it belongs with the case-study work.

### NEEDED - PASS (4)

- Error handling and a user-visible message on the paths that can fail: model
  fetch, runtime load, image decode.
- Loading states: the verdict reads "Analyzing..." and a status line reports
  model progress, so nothing looks frozen.
- Empty state: the page opens on an explicit "Place an image on the light
  table" prompt rather than a blank panel.
- No console errors at any of the four widths tested, in either theme.

### NOT APPLICABLE (13)

- No server, no paid API, no outbound calls of our own, no payments, no
  database, no uploads to storage, no shared state between users. So no rate
  limits, spending caps, idempotency keys, query plans, indexes, pagination,
  server-side upload limits or backups to restore.
- Static hosting on GitHub Pages; uptime is GitHub's.

**Worth noting:** the model is a 16 MB download on every cold visit under a
`max-age=600` cache. That cost is borne by the visitor, not by John, but on a
phone connection it is the slowest thing about the page.

---

## Model case study

The README works as the case study; the dedicated page is not built yet.

### NEEDED - PASS (5)

- There is a baseline and the comparison is fair: same test split, same
  resplit seed, same evaluation code.
- Three seeds, with the spread reported as mean plus min and max rather than
  a single flattering number.
- Limitations have their own space, and the failures get more room than the
  wins: six failed attempts are listed with their numbers, including one that
  was published and then retracted when it did not reproduce.
- No local paths leak: `grep -rn "C:\\Users" web/ README.md` returns nothing.
- Weights and data are on Kaggle, and the kernels that produced them are
  committed.

### NEEDED - FAIL (3)

- **M1. No results figure generated by a committed script.** The charts on the
  page are hand-written HTML with the numbers typed into the markup, which is
  exactly how they went stale. **FIX LATER** - the right fix, and not small.
- **M2. The README does not open with a results image.** It opens on text.
  **FIX LATER** - depends on M1.
- **M3. No side-by-side output example near the top.** **FIX LATER.**

Item 85 passes: a live demo already exists, which is the strongest signal to a
hiring reader.

---

## The single highest-value fix

**S1: put an integrity hash on the ONNX runtime script.**

Everything this project claims rests on one sentence - your image never leaves
your device - and that sentence is currently enforced by a JavaScript file
fetched from a third party, unverified, on every page load. If jsDelivr ever
served something else, the page would go on saying "nothing uploaded" while
uploading.

The hash added now covers the entry script and not the `.wasm` and `.mjs` it
pulls in afterwards, so treat it as narrowing the hole rather than closing it.
Closing it means vendoring onnxruntime-web into `web/` and serving it from the
same origin. That is the recommendation; it needs a call on repo size first.

---

# Cleanup, 2026-09-29

Run alongside the case-study page.

## Removed

- `ml/phase1/__pycache__/` and `ml/phase2/__pycache__/`, untracked build junk.
- 17 dead CSS rules on the case-study page, for LiitLLM widgets this page does
  not have (`.chip`, `.chips`, `.gen-tag`, `.two`, `.big`, `.legend`, `.pair`,
  `.doc-fig img`, `.verdict.keep`).

One near miss worth recording. The first pruner dropped a whole rule whenever
any of its comma-separated selectors matched, which silently deleted
`.note, blockquote, .card, pre, .tw, .doc-fig img` - the shared card styling
the page depends on. Only `.doc-fig img` was dead. It now trims the dead
selector and keeps the rule. The same pass also read its own output as input,
so the bad prune survived a rebuild; it now always reads the pristine source.

## Kept, despite looking unused

`confidence_check.py`, `degradation_eval.py`, `ensemble_eval.py`,
`export_attempt7.py`, `lofo_selection.py`, `npr_precheck.py` and
`ood_check_freq.py` are named by no other file. They are not dead: each is a
standalone entry point that produced a committed result file, so they are the
reproducibility record for numbers this project publishes.

`web/_headers` is kept too. It does nothing on GitHub Pages, and now says so.

## Big untracked files: John runs these, not me

About 5.9 GB. Nothing here is deleted automatically.

| Path | Size | Safe to delete? |
|---|---:|---|
| `ml/phase1/output/normalized.zip` | 1.8 GB | **Yes.** The upload artifact for the Kaggle dataset. It was already uploaded, and no script or document references it. |
| `ml/phase1/output/normalized_new/` | 1.5 GB | **Yes.** A staging copy from a rebuild. Referenced by nothing at all: no script, no document, no config. |
| `ml/phase1/output/normalized/` | 1.9 GB | **No, not yet.** This is the working image set. Eleven scripts read it, including the threshold sweep and the export. It is re-downloadable from the Kaggle dataset, so it is recoverable, but deleting it means any local re-run starts with a multi-gigabyte download. |
| `ml/**/output/*.pt` (22 files) | 705 MB | **Mostly yes, one at a time.** Every checkpoint is rebuildable by re-running its kernel, and the one that matters is already exported to `web/model/forge_model.onnx`. Keep `attempt7_baseline/output/attempt7_baseline_seed2.pt` until the shipped model settles, because it is the only copy of the weights now live on the site. |

The two safe ones, 3.3 GB, in PowerShell:

```powershell
cd "C:\Users\johna\OneDrive\Documents\Portfolio\FORGE"
Remove-Item -Force  "ml\phase1\output\normalized.zip"
Remove-Item -Recurse -Force "ml\phase1\output\normalized_new"
```

Checkpoints except the shipped one, 670 MB or so:

```powershell
cd "C:\Users\johna\OneDrive\Documents\Portfolio\FORGE"
Get-ChildItem -Recurse -Filter *.pt -Path ml |
  Where-Object { $_.Name -ne "attempt7_baseline_seed2.pt" } |
  Remove-Item -Force
```

Check what the second one would remove before running it, by swapping
`Remove-Item -Force` for `Select-Object FullName, @{n="MB";e={[math]::Round($_.Length/1MB)}}`.

---

# Model case-study list (items 75 to 86), case-study page

Run 2026-09-29 against `web/case-study.html`.

## NEEDED - PASS (8)

- **75. Headline result in the first screen.** Hero statement plus four
  numbers, each with what it is measured against: 95.7% pooled over 13
  families, 90.1% weakest family, 0.000 unseen generator, 16 MB download.
  Hero card bottom sits at 743px, inside a 1366x768 screen.
- **77. There is a control, and the comparison is fair.** The shipped model
  and the new one are scored on the identical seed-0 resplit with the same
  code. The NPR pre-check carries an explicit positive control (BigGAN) so
  that its null result on StyleGAN3 is interpretable rather than ambiguous.
- **78. Seeds, and the noise stated next to the gap.** The shipped comparison
  is three seeds reported as mean with min and max. The six-attempt chart is
  single runs, which the page now says on the chart's own section after this
  audit flagged it missing.
- **79. Figures generated by a committed script from committed files.**
  Deleted all four PNGs, ran `python docs/make_figures.py`, and they came
  back byte-identical: `git status web/img/` reported no change.
- **80. Figure quality.** Every chart has a plain-English title and a subtitle
  saying what one bar is, and every value is labelled. Palette passes the
  dataviz validator on white: CVD deltaE 13.9 deutan, normal-vision 22.3,
  contrast over 3:1. Rendered and inspected: three layout faults were found
  and fixed, a title overlapping its subtitle on all four charts, a legend
  sitting on top of an annotation, and value labels colliding with the pooled
  average line.
- **81. Misleading-metric guard.** The one metric that cannot be compared
  against the current model, the JPEG recompression curve, is labelled
  "measured on the previous model, pending re-measurement" on the detector,
  and the case study says the same in its limits rather than showing the
  chart.
- **83. Reproduce.** Exact commands in section 10, plus hardware (free Kaggle
  Tesla T4), measured runtime (255 seconds per epoch, 1.06 GPU-hours for
  three seeds of five epochs) and cost.
- **84. No local paths or usernames.** `grep -rn "C:\Users|/Users/johna|AppData"`
  over the page, the detector and the README returns nothing.
- **85. A way to try it.** A live demo on the same site, linked from the hero
  and the footer, plus a copy-paste command to serve it locally.

## NEEDED - FAIL (0), both fixed after L1 resolved

- **76. Side-by-side output example near the top.** Was blocked on L1,
  because every candidate image was a dataset face. L1 resolved as generated,
  so synthetic faces can be published, and section 01 now carries one: six
  StyleGAN3 faces with the probability the outgoing model gave and the
  probability the current one gives. Drawn by `docs/make_examples.py`, which
  reads the old model straight out of git history
  (`git show a60f0e0^:web/model/forge_model.onnx`) so it does not depend on a
  stray file. It also reproduces the published recall figures independently:
  0.515 for the old model and 0.909 for the new, matching the numbers already
  on the page.
- **82. Limitations now carry failing examples.** The same figure includes two
  faces the current model still gets wrong, outlined, at 0.10 and 0.37.

  One thing that needed checking before publishing it. Examples are taken in
  index order rather than chosen, and the first two failures happened to be
  the two darkest-skinned faces. A reader would read a pattern into that, so
  it was measured instead of left hanging: recall on StyleGAN3 by
  central-face-luminance quartile is 0.894, 0.871, 0.936, 0.936, with the
  second quartile the worst, and mean luminance 140.6 for caught against
  137.8 for missed. No trend. The pairing is a coincidence of ordering. The
  check and its weakness, luminance being a poor stand-in for skin tone, are
  both stated in the limits section rather than kept in a commit message.

## Fixed during this pass

- **86. The README opened on a stale screenshot** showing 92.7% and StyleGAN3
  at 51.5%, neither of which the current model produces, and it was an app
  screenshot rather than a results figure. Replaced with the generated
  per-family chart, which also removes one of the two dataset faces from the
  repository's front page.
- **78.** The six-attempt chart now says plainly that each bar is one run and
  that the six were not run at equal budget.

## Removed during this pass

`docs/build_case_study.py`, the script that assembled the page, was committed
and then removed. It could not run: it reads LiitLLM's built page, which
exists on this machine only as an unextracted `.rar`. A committed script that
cannot be run is the same fault as a comment describing code that is not
there. `docs/make_figures.py` stays, because it runs and was proven to.
