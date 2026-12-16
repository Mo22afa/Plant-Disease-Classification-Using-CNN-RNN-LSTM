<div align="center">

# Beyond Convolutions
### Plant Disease Classification with CNNs, LSTMs & Deep Bidirectional RNNs

![Research overview](assets/banner.svg)

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white)

**55,448 images · 39 classes · 3 architectures · 99.12% best test accuracy**

[Notebook](Git%2Ccnn%2Crnn.ipynb) · [Dataset](https://www.kaggle.com/datasets/mostafaabdalwhab/plant-disease) · [Results](#experimental-results) · [Architecture](#convolution-free-architecture)

</div>

## Research motivation

**Can recurrent neural networks learn discriminative visual representations without convolutional layers?**

This comparative study investigates three approaches to RGB plant disease classification using TensorFlow and Keras:

| Architecture | Research role |
|---|---|
| CNN + SimpleRNN | Hybrid recurrent baseline |
| CNN + LSTM | Gated recurrent hybrid |
| Residual 8-layer BiRNN | Convolution-free image patch classifier |

The central experiment replaces convolutional feature extraction with learned patch embeddings and deep bidirectional recurrence.

## Experimental results

![Held-out test accuracy and macro F1](assets/performance.svg)

| Model | Test accuracy | Macro precision | Macro recall | Macro F1 | Test loss |
|---|---:|---:|---:|---:|---:|
| CNN + SimpleRNN | 94.66% | 93.18% | 92.43% | 92.67% | 0.1824 |
| **CNN + LSTM** | **99.12%** | **98.57%** | **98.75%** | **98.65%** | **0.0315** |
| Residual 8-layer BiRNN (no CNN) | 97.35% | 96.63% | 96.41% | 96.48% | 0.0985 |

**Key observations**

- CNN + LSTM leads both test accuracy and macro F1, improving accuracy by **4.46 percentage points** over CNN + SimpleRNN.
- The convolution-free BiRNN achieves **97.35%** test accuracy, exceeding CNN + SimpleRNN by **2.69 percentage points**.
- These results support the feasibility of recurrent-only visual classification on this dataset, not general superiority over CNNs.

## Convolution-free architecture

![Residual bidirectional recurrent architecture](assets/architecture.svg)

Instead of a convolutional backbone, the model represents the image as a sequence of patches and processes them with eight residual bidirectional SimpleRNN blocks. Learned patch embeddings, layer normalization, dropout and residual connections support deep recurrent feature extraction.

```mermaid
flowchart TD
    A["RGB image · 128 × 128 × 3"] --> B["64 patches · 16 × 16 × 3"]
    B --> C["Learned dense embedding · 64 × 256"]
    C --> D["8 residual bidirectional SimpleRNN blocks"]
    D --> E["Global average + max pooling"]
    E --> F["Dense classifier · Softmax · 39 classes"]
```

## Dataset & experimental protocol

[Plant Disease Dataset — Kaggle](https://www.kaggle.com/datasets/mostafaabdalwhab/plant-disease)

The dataset contains diseased plants, healthy plants and background images. RGB inputs are resized to 128 × 128 and normalized to [0, 1].

| Stratified partition | Images |
|---|---:|
| Training | 44,358 |
| Validation | 5,545 |
| Test | 5,545 |
| **Total** | **55,448** |

![Experimental workflow](assets/workflow.svg)

## Training dynamics

![Training and validation learning curves](assets/learning-curves.svg)

| Model | Selected epoch | Validation accuracy | Validation loss |
|---|---:|---:|---:|
| CNN + SimpleRNN | 37 | 95.28% | 0.1718 |
| CNN + LSTM | 24 | 99.13% | 0.0303 |
| Residual BiRNN | 39 | 97.66% | 0.0781 |

Checkpoints are selected by validation loss. Curves use recorded epoch-end metrics; missing BiRNN epochs 36–37 are not interpolated.

## Reproducibility

1. Open [the experiment notebook](Git%2Ccnn%2Crnn.ipynb) in Kaggle.
2. Attach the linked dataset, enable a GPU accelerator and verify the dataset path.
3. Run the cells in order. Checkpoints are saved in `/kaggle/working/`.

The notebook contains training curves, test reports and example predictions. Dataset images and model checkpoints are not bundled.

## Limitations & future research

| Current limitation | Next experiment |
|---|---|
| Single image-level split; cross-split duplicates and near-duplicates not documented | Duplicate-aware splits |
| External field-image validation not documented | Real-world field-image evaluation |
| Architectural contributions not isolated | Ablations of residual connections, bidirectionality and depth |
| Computational trade-offs not established | Model size, inference latency and computational cost |
| Pure LSTM and GRU experiments not included | Pure LSTM, GRU and vision transformer benchmarks |

---

<div align="center">

**Author:** [Mo22afa](https://github.com/Mo22afa)

</div>
