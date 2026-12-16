# Plant Disease Classification | CNN, RNN & LSTM

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white)

An image classification project comparing convolutional and recurrent neural networks, including a custom deep bidirectional RNN that classifies images without convolutional layers.

[View notebook](Git%2Ccnn%2Crnn.ipynb) · [Dataset](https://www.kaggle.com/datasets/mostafaabdalwhab/plant-disease)

| Best test accuracy | Convolution-free accuracy | Dataset size | Classes |
| :---: | :---: | :---: | :---: |
| **99.12%** | **97.35%** | **55,448** | **39** |

## Technical highlights

- Designed and evaluated three deep learning architectures: CNN + SimpleRNN, CNN + LSTM, and an eight-layer residual BiRNN.
- Implemented convolution-free visual feature extraction using learned image patch embeddings, bidirectional recurrence, residual connections, layer normalization and dropout.
- Evaluated models on a held-out stratified test set using accuracy, macro precision, recall, F1 and loss.
- Selected checkpoints using validation loss and analyzed learning curves.

## Model performance

![Test accuracy and macro F1 comparison](assets/performance.svg)

| Architecture | Test accuracy | Macro F1 | Macro precision | Macro recall | Test loss |
|---|---:|---:|---:|---:|---:|
| CNN + SimpleRNN | 94.66% | 92.67% | 93.18% | 92.43% | 0.1824 |
| **CNN + LSTM** | **99.12%** | **98.65%** | **98.57%** | **98.75%** | **0.0315** |
| Residual BiRNN (no CNN) | 97.35% | 96.48% | 96.63% | 96.41% | 0.0985 |

The convolution-free model outperformed the CNN + SimpleRNN baseline by **2.69 percentage points**, while CNN + LSTM improved on the same baseline by **4.46 percentage points**.

## Custom architecture — Residual BiRNN

![Convolution-free model architecture](assets/architecture.svg)

```mermaid
flowchart LR
    A["128 × 128 RGB"] --> B["64 image patches"]
    B --> C["Dense embedding"]
    C --> D["8 residual BiRNN blocks"]
    D --> E["Global avg + max pooling"]
    E --> F["39-class softmax"]
```

Each 16 × 16 × 3 patch is projected into a 256-dimensional embedding. Eight residual bidirectional SimpleRNN blocks process the resulting sequence before global pooling and classification.

## Dataset & workflow

The dataset includes healthy plants, diseased plants and background images. RGB inputs are resized to 128 × 128 and normalized to [0, 1].

| Training | Validation | Test |
|---:|---:|---:|
| 44,358 | 5,545 | 5,545 |

![Experimental workflow](assets/workflow.svg)

<details>
<summary><b>Training curves and checkpoint metrics</b></summary>

![Training and validation curves](assets/learning-curves.svg)

| Model | Selected epoch | Validation accuracy | Validation loss |
|---|---:|---:|---:|
| CNN + SimpleRNN | 37 | 95.28% | 0.1718 |
| CNN + LSTM | 24 | 99.13% | 0.0303 |
| Residual BiRNN | 39 | 97.66% | 0.0781 |

Curves use recorded epoch-end metrics. Checkpoints are selected by validation loss; missing BiRNN epochs 36–37 are not interpolated.

</details>

## Run the project

1. Open [the notebook](Git%2Ccnn%2Crnn.ipynb) in Kaggle.
2. Attach the [dataset](https://www.kaggle.com/datasets/mostafaabdalwhab/plant-disease), enable GPU acceleration and verify the dataset path.
3. Run the notebook cells in order.

The notebook includes training curves, test reports and example predictions. Checkpoints are saved to `/kaggle/working/`. Dataset images and checkpoints are not bundled.

<details>
<summary><b>Limitations and next steps</b></summary>

The results establish feasibility on this dataset, not general superiority over CNNs. Evaluation uses a single image-level split; cross-split duplicates, near-duplicates and external field-image validation have not been documented. Individual architectural contributions have not been isolated.

Next steps: duplicate-aware evaluation, external validation, ablation studies, model size and inference latency comparisons, and pure LSTM, GRU and vision transformer benchmarks. Pure LSTM and GRU experiments are not included in the current notebook.

</details>

---

**Author:** [Mo22afa](https://github.com/Mo22afa)
