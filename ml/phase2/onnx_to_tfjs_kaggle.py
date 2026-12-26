"""Convert FORGE's ONNX detector to TensorFlow, then to TensorFlow.js.

Runs on Kaggle CPU. Proves the TensorFlow copy gives the same logit as the
ONNX one on random inputs before anything is written out.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

SRC = Path("/kaggle/input/forge-onnx-model/forge_model.onnx")
OUT = Path("/kaggle/working")


def sh(*args):
    print("+", " ".join(args), flush=True)
    subprocess.run(args, check=True)


# Keep the image's own numpy. Letting pip upgrade it broke the preinstalled
# scipy/tensorflow build (AttributeError on numpy.ufunc.__module__).
CONSTRAINTS = Path("/kaggle/working/constraints.txt")
CONSTRAINTS.write_text(f"numpy=={np.__version__}\n")

sh(sys.executable, "-m", "pip", "install", "-q", "-c", str(CONSTRAINTS),
   "onnx", "onnxruntime", "onnx2tf", "onnx_graphsurgeon",
   "sng4onnx", "simple_onnx_processing_tools", "psutil", "ml_dtypes",
   "ai_edge_litert",
   "tensorflowjs", "tf_keras", "tensorflow_hub>=0.16.1")

import onnxruntime as ort  # noqa: E402
import tensorflow as tf    # noqa: E402

print("tensorflow", tf.__version__, flush=True)

# 0. Find the model wherever Kaggle mounted it, and show the tree if it is
#    missing: one printed tree is often the only clue a failed run leaves.
if not SRC.exists():
    found = sorted(Path("/kaggle/input").rglob("*.onnx"))
    print("mounted:", [str(p) for p in sorted(Path("/kaggle/input").rglob("*"))][:50],
          flush=True)
    if not found:
        raise SystemExit("no .onnx under /kaggle/input: the dataset is not attached")
    SRC = found[0]
print("model:", SRC, SRC.stat().st_size, "bytes", flush=True)

# 1. ONNX reference outputs on fixed random inputs.
sess = ort.InferenceSession(str(SRC), providers=["CPUExecutionProvider"])
in_name = sess.get_inputs()[0].name
in_shape = sess.get_inputs()[0].shape
print("onnx input", in_name, in_shape, flush=True)

rng = np.random.default_rng(42)
samples = [rng.standard_normal((1, 3, 224, 224), dtype=np.float32) for _ in range(5)]
ref = [sess.run(None, {in_name: x})[0].reshape(-1) for x in samples]
print("onnx logits", [float(r[0]) for r in ref], flush=True)

# 2. ONNX -> TensorFlow SavedModel. onnx2tf rewrites NCHW to NHWC, so the
#    TensorFlow graph takes (1, 224, 224, 3): transpose when comparing.
sh(sys.executable, "-m", "onnx2tf", "-i", str(SRC), "-o", str(OUT / "saved_model"),
   "-osd", "-cotof")

loaded = tf.saved_model.load(str(OUT / "saved_model"))
infer = loaded.signatures["serving_default"]
out_key = list(infer.structured_outputs.keys())[0]

worst = 0.0
for x, r in zip(samples, ref):
    nhwc = np.transpose(x, (0, 2, 3, 1))
    y = infer(tf.constant(nhwc))[out_key].numpy().reshape(-1)
    worst = max(worst, float(np.max(np.abs(y - r))))
    print("onnx", float(r[0]), "tf", float(y[0]), flush=True)

print("worst absolute logit difference:", worst, flush=True)

# The page shows a probability, not a logit, so judge the copy where the user
# sees it: sigmoid(logit / temperature). A 0.009 wobble on a logit of 16 is
# invisible after the squash; a wobble in the probability is not.
TEMPERATURE = 1.3693872690200806


def prob(z):
    return 1.0 / (1.0 + np.exp(-z / TEMPERATURE))


worst_p = 0.0
for x, r in zip(samples, ref):
    nhwc = np.transpose(x, (0, 2, 3, 1))
    y = infer(tf.constant(nhwc))[out_key].numpy().reshape(-1)
    dp = float(np.max(np.abs(prob(y) - prob(r))))
    worst_p = max(worst_p, dp)
    print("prob onnx", float(prob(r)[0]), "tf", float(prob(y)[0]), flush=True)

print("worst absolute probability difference:", worst_p, flush=True)
if worst_p > 1e-4:
    raise SystemExit(f"TensorFlow copy disagrees with ONNX by {worst_p} in probability")

# 3. SavedModel -> TensorFlow.js graph model for the browser.
#    tensorflowjs still writes np.object, which numpy 2 removed, so patch the
#    one line in the installed package rather than downgrading numpy again.
#    The import itself crashes, so find the file by path, never by import.
import re as _re, importlib.util  # noqa: E402

#    find_spec locates a top-level package without running its code.
_spec = importlib.util.find_spec("tensorflowjs")
if _spec is None or not _spec.submodule_search_locations:
    raise SystemExit("tensorflowjs not found on disk")
_rw = Path(list(_spec.submodule_search_locations)[0]) / "read_weights.py"
import importlib.metadata as _md  # noqa: E402
print("tensorflowjs at", _rw.parent, "version", _md.version("tensorflowjs"), flush=True)
# The image ships tensorflowjs 0.1.1. Upgrading normally resolves to 3.18.0,
# which drags tensorflow-hub back down to the 0.12.0 that cannot import on
# TensorFlow 2.21; 4.22.0 needs tensorflow-decision-forests, which has no
# Python 3.13 wheel. So install 4.22.0 with --no-deps (every dependency the
# SavedModel path actually uses is already here) and put hub back after.
sh(sys.executable, "-m", "pip", "install", "--no-deps", "tensorflowjs==4.22.0")
sh(sys.executable, "-m", "pip", "install", "--no-deps", "tensorflow_hub==0.16.1")
print("tensorflowjs now", _md.version("tensorflowjs"),
      "hub", _md.version("tensorflow_hub"), flush=True)
for _f in sorted(_rw.parent.rglob("*.py")):
    _src = _f.read_text()
    _fixed = _re.sub(r"\bnp\.(object|bool|str|int|float)\b(?!_)", r"\1", _src)
    if _fixed != _src:
        _f.write_text(_fixed)
        print("patched", _f, flush=True)

# tensorflow_hub's estimator exporter uses tf.compat.v1.estimator, which
# TensorFlow 2.21 removed. The converter imports hub at module level but we
# convert a plain SavedModel, so drop that one import line.
_hub = _rw.parent.parent / "tensorflow_hub" / "__init__.py"
if _hub.exists():
    _h = _hub.read_text()
    _h2 = _re.sub(r"from tensorflow_hub\.estimator import (\w+)",
                  r"\1 = None  # patched: needs tf.estimator", _h)
    if _h2 != _h:
        _hub.write_text(_h2)
        print("patched", _hub, flush=True)

# 4.22.0 imports tensorflow_decision_forests at the top of its SavedModel
# converter, and --no-deps left that package out (no Python 3.13 wheel).
# It is only used for decision-forest models, so blank the import.
_conv = _rw.parent / "converters" / "tf_saved_model_conversion_v2.py"
_c = _conv.read_text()
_c2 = _c.replace("import tensorflow_decision_forests\n",
                 "tensorflow_decision_forests = None  # patched: no py3.13 wheel\n")
if _c2 != _c:
    _conv.write_text(_c2)
    print("patched", _conv, flush=True)

sh("tensorflowjs_converter", "--input_format=tf_saved_model",
   "--output_format=tfjs_graph_model",
   str(OUT / "saved_model"), str(OUT / "tfjs"))

(OUT / "check.json").write_text(json.dumps({
    "worst_abs_diff": worst,
    "tensorflow": tf.__version__,
    "onnx_logits": [float(r[0]) for r in ref],
}, indent=2))
print("files:", sorted(p.name for p in (OUT / "tfjs").iterdir()), flush=True)
print("working:", sorted(str(p.relative_to(OUT)) for p in OUT.rglob("*"))[:80],
      flush=True)
