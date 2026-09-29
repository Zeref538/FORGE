# Attempt 7 model: calibration and export

Checkpoint: `attempt7_baseline_seed2.pt` (seed 2, selected by highest overall validation accuracy).

| | value |
|---|---:|
| temperature | 1.3694 |
| uncertain band | +/-0.20 |
| ECE before calibration (test) | 0.0112 |
| ECE after calibration (test) | 0.0036 |
| test accuracy at 0.5 | 0.9567 |
| ONNX size | 16.0 MB |
| max abs(torch - onnx), 16 images | 0.000030 |
| parity | PASS |
