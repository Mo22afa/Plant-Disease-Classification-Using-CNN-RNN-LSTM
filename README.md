<div align="center">

# Plant Disease Classification

### Deep Learning · Computer Vision · Recurrent Neural Networks

<img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
<img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white" alt="TensorFlow">
<img src="https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white" alt="Keras">

<br>

<table>
<tr>
<td align="center"><h2>99.12%</h2>Best test accuracy</td>
<td align="center"><h2>97.35%</h2>Without CNN</td>
<td align="center"><h2>55,448</h2>Images</td>
<td align="center"><h2>39</h2>Classes</td>
</tr>
</table>

[**Explore the Notebook**](Git%2Ccnn%2Crnn.ipynb) &nbsp; · &nbsp; [**View Dataset**](https://www.kaggle.com/datasets/mostafaabdalwhab/plant-disease)

</div>

## Overview

Developed three neural network architectures to classify plant diseases from RGB images, exploring both convolutional feature extraction and recurrent sequence modeling.

The key contribution is a **custom eight-layer residual bidirectional RNN** that learns visual representations directly from image patches, without convolutional layers.

## Model Comparison

| Model | Test Accuracy | Macro F1 |
| :--- | ---: | ---: |
| CNN + SimpleRNN | 94.66% | 92.67% |
| **CNN + LSTM** | **99.12%** | **98.65%** |
| Residual BiRNN (Convolution-free) | 97.35% | 96.48% |

<div align="center">
<img src="assets/performance.svg" width="850" alt="Model performance comparison">
</div>

The convolution-free BiRNN improved test accuracy by **2.69 percentage points** over CNN + SimpleRNN. The CNN + LSTM improved it by **4.46 percentage points**.

## Architecture

```mermaid
flowchart TD
    I["RGB Image · 128 × 128 × 3"]
    I --> A["CNN + SimpleRNN"]
    I --> B["CNN + LSTM"]
    I --> C["Image Patches · 64 × 768"]
    C --> D["Learned Embedding · 64 × 256"]
    D --> E["8 Residual Bidirectional SimpleRNN Blocks"]
    E --> F["Global Average + Max Pooling"]
    A --> G["39-Class Classification"]
    B --> G
    F --> G
```

<div align="center">
<img src="assets/architecture.svg" width="850" alt="Custom residual bidirectional RNN architecture">
</div>

The custom architecture uses learned 16 × 16 image patch embeddings, bidirectional recurrence, residual connections, layer normalization and dropout.

## Implementation

| Stage | Approach |
| :--- | :--- |
| Data preparation | RGB resizing to 128 × 128, normalization to [0, 1] |
| Dataset | Healthy plants, diseased plants and background images |
| Stratified split | 44,358 training / 5,545 validation / 5,545 test |
| Model selection | Checkpoints selected by validation loss |
| Evaluation | Held-out test accuracy, macro precision, recall, F1 and loss |

<div align="center">
<img src="assets/workflow.svg" width="850" alt="End-to-end experimental workflow">
</div>

## Run the Notebook

1. Open the [notebook](Git%2Ccnn%2Crnn.ipynb) in Kaggle.
2. Attach the [plant disease dataset](https://www.kaggle.com/datasets/mostafaabdalwhab/plant-disease).
3. Enable a GPU accelerator, verify the dataset path and run all cells.

The notebook includes training curves, test reports and example predictions. Model checkpoints are saved in `/kaggle/working/`. Dataset images and checkpoints are not bundled.

## Detailed Evaluation

<details>
<summary><b>Full test metrics</b></summary>

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Loss |
|---|---:|---:|---:|---:|---:|
| CNN + SimpleRNN | 94.66% | 93.18% | 92.43% | 92.67% | 0.1824 |
| CNN + LSTM | 99.12% | 98.57% | 98.75% | 98.65% | 0.0315 |
| Residual BiRNN | 97.35% | 96.63% | 96.41% | 96.48% | 0.0985 |

</details>

<details>
<summary><b>Learning curves and checkpoint selection</b></summary>

<img src="assets/learning-curves.svg" width="850" alt="Training and validation learning curves">

| Model | Selected Epoch | Validation Accuracy | Validation Loss |
|---|---:|---:|---:|
| CNN + SimpleRNN | 37 | 95.28% | 0.1718 |
| CNN + LSTM | 24 | 99.13% | 0.0303 |
| Residual BiRNN | 39 | 97.66% | 0.0781 |

Curves use recorded epoch-end metrics. Missing BiRNN epochs 36–37 are not interpolated.

</details>

<details>
<summary><b>Limitations and future work</b></summary>

Results demonstrate feasibility on this dataset, not general superiority over CNNs. The experiments use one image-level split. Cross-split duplicate and near-duplicate checks, external field-image validation and individual architecture ablations have not been documented.

Future work includes duplicate-aware evaluation, real-world validation, residual connection, bidirectionality and depth ablations, parameter count, inference latency and computational cost comparisons, and pure LSTM, GRU and vision transformer benchmarks. Pure LSTM and GRU experiments are not included in this notebook.

</details>

---

<div align="center">

**Developed by [Mo22afa](https://github.com/Mo22afa)**

</div>
