# Attempt 7, run 1: baseline across 3 seeds

    gpu=Tesla T4  epochs=5  batch=32  lr=0.0001
    train=25196  val=5398  test=5401
    selection rule: highest overall validation accuracy, fixed before the run

Each seed contributes the epoch its selection rule chose.

| family | mean | min | max | spread |
|---|---:|---:|---:|---:|
| _overall | 0.955 | 0.952 | 0.957 | 0.005 |
| ai-vs-real-images-dataset/aigen | 0.956 | 0.947 | 0.974 | 0.026 |
| deepfake-face-images/Fake | 0.989 | 0.981 | 0.995 | 0.013 |
| real | 0.932 | 0.912 | 0.953 | 0.041 |
| real-and-fake-ai-generated-art-images-dataset/aigen | 0.972 | 0.968 | 0.973 | 0.005 |
| real-vs-fake-faces-stylegan3/Fake faces | 0.877 | 0.789 | 0.933 | 0.144 |
| sfhq-t2i-synthetic-faces-from-text-2-image-models/sfhq-t2i-synthetic-faces-from-text-2-image-models | 0.995 | 0.992 | 0.997 | 0.005 |
| unbiased-tiny-genimage/ADM | 0.954 | 0.947 | 0.963 | 0.016 |
| unbiased-tiny-genimage/BigGAN | 1.000 | 1.000 | 1.000 | 0.000 |
| unbiased-tiny-genimage/Midjourney | 0.914 | 0.896 | 0.944 | 0.048 |
| unbiased-tiny-genimage/VQDM | 0.967 | 0.960 | 0.973 | 0.013 |
| unbiased-tiny-genimage/glide | 0.996 | 0.995 | 0.997 | 0.003 |
| unbiased-tiny-genimage/stable_diffusion_v_1_5 | 0.956 | 0.939 | 0.968 | 0.029 |
| unbiased-tiny-genimage/wukong | 0.963 | 0.957 | 0.971 | 0.013 |

**Timing: 255s per epoch on Tesla T4** (184 to 443).
Total for 3 seeds x 5 epochs: 1.06 GPU-hours.
